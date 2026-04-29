import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable, Type
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
import numpy as np
from copy import deepcopy

from .interfaces import (
    ConstraintInterface,
    ConstraintResult,
    ConstraintMetadata,
    ConstraintParameter,
    ConstraintCategory,
    ConstraintType,
    ConstraintRegistry
)


class FieldType(Enum):
    SCALAR = "scalar"
    VECTOR = "vector"
    TENSOR = "tensor"


class BoundaryConditionType(Enum):
    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    ROBIN = "robin"
    PERIODIC = "periodic"


@dataclass
class BoundaryCondition:
    condition_type: BoundaryConditionType
    value: Any
    region: str = "all"
    coefficient: Optional[float] = None


@dataclass
class FieldSolution:
    field_values: np.ndarray
    coordinates: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_estimate: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_values": self.field_values.tolist(),
            "coordinates": self.coordinates.tolist(),
            "metadata": self.metadata,
            "error_estimate": self.error_estimate
        }


class FieldEquation(ConstraintInterface, ABC):
    """
    Abstract base class for physical field equations.
    
    Users can inherit from this class to implement custom PDE-based constraints.
    
    Example:
        class CustomHeatEquation(FieldEquation):
            def __init__(self):
                super().__init__()
                # Set up custom parameters and boundary conditions
    """
    
    def __init__(self):
        super().__init__()
        self._grid: Optional[np.ndarray] = None
        self._boundary_conditions: List[BoundaryCondition] = []
        self._source_terms: Optional[np.ndarray] = None
        self._initial_conditions: Optional[np.ndarray] = None
        
    @property
    @abstractmethod
    def field_type(self) -> FieldType:
        """Return the type of field (scalar, vector, tensor)"""
        pass
        
    @property
    @abstractmethod
    def is_time_dependent(self) -> bool:
        """Return whether the equation is time-dependent"""
        pass
        
    @abstractmethod
    def compute_residual(self, 
                        field_values: np.ndarray,
                        coordinates: np.ndarray,
                        time: Optional[float] = None) -> np.ndarray:
        """
        Compute the residual of the field equation.
        
        Args:
            field_values: Current field values
            coordinates: Spatial coordinates
            time: Optional time for time-dependent equations
            
        Returns:
            Residual array (should be zero for valid solutions)
        """
        pass
        
    @abstractmethod
    def assemble_matrix(self,
                       coordinates: np.ndarray,
                       time: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assemble the system matrix and right-hand side vector.
        
        Returns:
            Tuple of (stiffness_matrix, rhs_vector)
        """
        pass
        
    def set_grid(self, grid: np.ndarray) -> None:
        """Set the computational grid"""
        self._grid = grid.copy()
        self.logger.info(f"Grid set with shape: {grid.shape}")
        
    def get_grid(self) -> Optional[np.ndarray]:
        return self._grid.copy() if self._grid is not None else None
        
    def add_boundary_condition(self, condition: BoundaryCondition) -> None:
        """Add a boundary condition"""
        self._boundary_conditions.append(condition)
        self.logger.info(f"Added {condition.condition_type.value} boundary condition")
        
    def set_boundary_conditions(self, conditions: List[BoundaryCondition]) -> None:
        """Set all boundary conditions"""
        self._boundary_conditions = conditions.copy()
        
    def get_boundary_conditions(self) -> List[BoundaryCondition]:
        return self._boundary_conditions.copy()
        
    def set_source_terms(self, source: np.ndarray) -> None:
        """Set source terms for the equation"""
        self._source_terms = source.copy()
        
    def set_initial_conditions(self, initial: np.ndarray) -> None:
        """Set initial conditions for time-dependent equations"""
        self._initial_conditions = initial.copy()
        
    def solve(self, 
              method: str = "finite_difference",
              tolerance: float = 1e-6,
              max_iterations: int = 1000) -> FieldSolution:
        """
        Solve the field equation.
        
        Args:
            method: Solution method (finite_difference, finite_element, etc.)
            tolerance: Convergence tolerance
            max_iterations: Maximum number of iterations
            
        Returns:
            FieldSolution containing the computed field
        """
        if self._grid is None:
            raise ValueError("Grid must be set before solving")
            
        if method == "finite_difference":
            solution = self._solve_finite_difference(tolerance, max_iterations)
        else:
            raise ValueError(f"Unknown solution method: {method}")
            
        return solution
        
    def _solve_finite_difference(self, 
                                  tolerance: float,
                                  max_iterations: int) -> FieldSolution:
        """Default finite difference solver"""
        if self._grid is None:
            raise ValueError("Grid not set")
            
        field = np.zeros_like(self._grid)
        
        for bc in self._boundary_conditions:
            if bc.condition_type == BoundaryConditionType.DIRICHLET:
                if bc.region == "all":
                    field[0] = bc.value
                    field[-1] = bc.value
        
        for iteration in range(max_iterations):
            residual = self.compute_residual(field, self._grid)
            
            max_residual = np.max(np.abs(residual))
            
            if max_residual < tolerance:
                self.logger.info(f"Converged in {iteration+1} iterations")
                break
                
            field -= residual * 0.1
            
        else:
            self.logger.warning(f"Did not converge in {max_iterations} iterations")
            
        return FieldSolution(
            field_values=field,
            coordinates=self._grid,
            metadata={
                "iterations": iteration + 1,
                "final_residual": float(max_residual),
                "method": "finite_difference"
            }
        )
        
    def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
        """
        Evaluate the field equation as a constraint.
        
        This uses the residual of the equation as a violation measure.
        """
        if "field_values" in params:
            field = np.array(params["field_values"])
        elif "values" in params:
            field = np.array(params["values"])
        else:
            try:
                if self._grid is not None:
                    field = np.zeros_like(self._grid)
                else:
                    field = np.zeros(100)
            except:
                field = np.zeros(100)
                
        coordinates = params.get("coordinates", self._grid)
        if coordinates is None:
            coordinates = np.linspace(0, 1, len(field))
            
        time = params.get("time", 0.0)
        
        residual = self.compute_residual(field, coordinates, time)
        
        max_residual = np.max(np.abs(residual))
        mean_residual = np.mean(np.abs(residual))
        
        tolerance = params.get("tolerance", 1e-6)
        
        valid = max_residual < tolerance
        
        score = 1.0 / (1.0 + mean_residual) if mean_residual > 0 else 1.0
        
        violations = []
        if not valid:
            violations.append({
                "type": "field_equation_violation",
                "message": f"Maximum residual ({max_residual:.2e}) exceeds tolerance ({tolerance:.2e})",
                "max_residual": float(max_residual),
                "mean_residual": float(mean_residual)
            })
            
        return ConstraintResult(
            valid=valid,
            score=float(score),
            constraint_type=self.name,
            violations=violations,
            details={
                "max_residual": float(max_residual),
                "mean_residual": float(mean_residual),
                "tolerance": tolerance,
                "field_type": self.field_type.value,
                "is_time_dependent": self.is_time_dependent
            }
        )


class PoissonEquation(FieldEquation):
    """
    Poisson equation: ∇²u = f
    
    Used for:
    - Electrostatics
    - Gravitational potential
    - Steady-state heat conduction with source
    """
    
    def __init__(self):
        super().__init__()
        self._diffusion_coefficient = 1.0
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="poisson_equation",
            description="Poisson equation for scalar field problems (electrostatics, heat conduction)",
            version="1.0.0",
            category=ConstraintCategory.ELECTROMAGNETIC,
            constraint_type=ConstraintType.DIFFERENTIAL,
            parameters=[
                ConstraintParameter(
                    name="diffusion_coefficient",
                    param_type="float",
                    description="Diffusion coefficient (conductivity, permittivity)",
                    default_value=1.0,
                    min_value=1e-10
                ),
                ConstraintParameter(
                    name="tolerance",
                    param_type="float",
                    description="Convergence tolerance",
                    default_value=1e-6,
                    min_value=1e-12
                )
            ],
            tags=["elliptic", "poisson", "electrostatics", "heat"]
        )
        
    @property
    def field_type(self) -> FieldType:
        return FieldType.SCALAR
        
    @property
    def is_time_dependent(self) -> bool:
        return False
        
    def _setup(self) -> None:
        self._diffusion_coefficient = self._parameters.get("diffusion_coefficient", 1.0)
        
    def compute_residual(self, 
                        field_values: np.ndarray,
                        coordinates: np.ndarray,
                        time: Optional[float] = None) -> np.ndarray:
        n = len(field_values)
        residual = np.zeros(n)
        
        if n < 3:
            return residual
            
        h = coordinates[1] - coordinates[0] if len(coordinates) == n else 1.0
        
        source = self._source_terms if self._source_terms is not None else np.zeros(n)
        
        for i in range(1, n - 1):
            residual[i] = (
                self._diffusion_coefficient * 
                (field_values[i-1] - 2*field_values[i] + field_values[i+1]) / (h**2) +
                source[i]
            )
            
        return residual
        
    def assemble_matrix(self,
                       coordinates: np.ndarray,
                       time: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        n = len(coordinates)
        h = coordinates[1] - coordinates[0]
        
        matrix = np.zeros((n, n))
        rhs = np.zeros(n)
        
        source = self._source_terms if self._source_terms is not None else np.zeros(n)
        
        for i in range(1, n - 1):
            matrix[i, i-1] = self._diffusion_coefficient / (h**2)
            matrix[i, i] = -2 * self._diffusion_coefficient / (h**2)
            matrix[i, i+1] = self._diffusion_coefficient / (h**2)
            rhs[i] = -source[i]
            
        return matrix, rhs


class HeatEquation(FieldEquation):
    """
    Heat equation: ∂u/∂t = α∇²u + f
    
    Used for:
    - Time-dependent heat conduction
    - Diffusion processes
    """
    
    def __init__(self):
        super().__init__()
        self._thermal_diffusivity = 1.0
        self._time_step = 0.01
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="heat_equation",
            description="Heat equation for time-dependent thermal problems",
            version="1.0.0",
            category=ConstraintCategory.THERMAL,
            constraint_type=ConstraintType.DIFFERENTIAL,
            parameters=[
                ConstraintParameter(
                    name="thermal_diffusivity",
                    param_type="float",
                    description="Thermal diffusivity coefficient",
                    default_value=1.0,
                    min_value=1e-10
                ),
                ConstraintParameter(
                    name="time_step",
                    param_type="float",
                    description="Time step for integration",
                    default_value=0.01,
                    min_value=1e-6
                )
            ],
            tags=["parabolic", "heat", "diffusion", "transient"]
        )
        
    @property
    def field_type(self) -> FieldType:
        return FieldType.SCALAR
        
    @property
    def is_time_dependent(self) -> bool:
        return True
        
    def _setup(self) -> None:
        self._thermal_diffusivity = self._parameters.get("thermal_diffusivity", 1.0)
        self._time_step = self._parameters.get("time_step", 0.01)
        
    def compute_residual(self, 
                        field_values: np.ndarray,
                        coordinates: np.ndarray,
                        time: Optional[float] = None) -> np.ndarray:
        n = len(field_values)
        residual = np.zeros(n)
        
        if n < 3 or self._initial_conditions is None:
            return residual
            
        h = coordinates[1] - coordinates[0] if len(coordinates) == n else 1.0
        alpha = self._thermal_diffusivity
        dt = self._time_step
        
        for i in range(1, n - 1):
            spatial_term = (
                field_values[i-1] - 2*field_values[i] + field_values[i+1]
            ) / (h**2)
            
            residual[i] = (
                (field_values[i] - self._initial_conditions[i]) / dt -
                alpha * spatial_term
            )
            
        return residual


class WaveEquation(FieldEquation):
    """
    Wave equation: ∂²u/∂t² = c²∇²u
    
    Used for:
    - Acoustic waves
    - Electromagnetic waves
    - Mechanical vibrations
    """
    
    def __init__(self):
        super().__init__()
        self._wave_speed = 1.0
        self._time_step = 0.01
        self._previous_field: Optional[np.ndarray] = None
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="wave_equation",
            description="Wave equation for acoustic/electromagnetic wave propagation",
            version="1.0.0",
            category=ConstraintCategory.FLUID,
            constraint_type=ConstraintType.DIFFERENTIAL,
            parameters=[
                ConstraintParameter(
                    name="wave_speed",
                    param_type="float",
                    description="Wave propagation speed",
                    default_value=1.0,
                    min_value=1e-10
                )
            ],
            tags=["hyperbolic", "wave", "acoustic", "vibration"]
        )
        
    @property
    def field_type(self) -> FieldType:
        return FieldType.SCALAR
        
    @property
    def is_time_dependent(self) -> bool:
        return True
        
    def _setup(self) -> None:
        self._wave_speed = self._parameters.get("wave_speed", 1.0)
        
    def compute_residual(self, 
                        field_values: np.ndarray,
                        coordinates: np.ndarray,
                        time: Optional[float] = None) -> np.ndarray:
        n = len(field_values)
        residual = np.zeros(n)
        
        if n < 3:
            return residual
            
        h = coordinates[1] - coordinates[0] if len(coordinates) == n else 1.0
        c = self._wave_speed
        
        for i in range(1, n - 1):
            spatial_term = (
                field_values[i-1] - 2*field_values[i] + field_values[i+1]
            ) / (h**2)
            
            residual[i] = c**2 * spatial_term
            
        return residual


class MaxwellEquation(FieldEquation):
    """
    Maxwell's equations for electromagnetic fields.
    
    Used for:
    - Electromagnetic wave propagation
    - Electrostatics
    - Magnetostatics
    """
    
    def __init__(self):
        super().__init__()
        self._permittivity = 8.854e-12
        self._permeability = 4 * np.pi * 1e-7
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="maxwell_equation",
            description="Maxwell's equations for electromagnetic field problems",
            version="1.0.0",
            category=ConstraintCategory.ELECTROMAGNETIC,
            constraint_type=ConstraintType.DIFFERENTIAL,
            parameters=[
                ConstraintParameter(
                    name="permittivity",
                    param_type="float",
                    description="Electric permittivity (ε)",
                    default_value=8.854e-12,
                    min_value=0.0
                ),
                ConstraintParameter(
                    name="permeability",
                    param_type="float",
                    description="Magnetic permeability (μ)",
                    default_value=1.257e-6,
                    min_value=0.0
                )
            ],
            tags=["electromagnetic", "maxwell", "em"]
        )
        
    @property
    def field_type(self) -> FieldType:
        return FieldType.VECTOR
        
    @property
    def is_time_dependent(self) -> bool:
        return True
        
    def _setup(self) -> None:
        self._permittivity = self._parameters.get("permittivity", 8.854e-12)
        self._permeability = self._parameters.get("permeability", 1.257e-6)
        
    def compute_residual(self, 
                        field_values: np.ndarray,
                        coordinates: np.ndarray,
                        time: Optional[float] = None) -> np.ndarray:
        epsilon = self._permittivity
        mu = self._permeability
        c = 1.0 / np.sqrt(epsilon * mu)
        
        n = len(field_values)
        residual = np.zeros(n)
        
        if n < 3:
            return residual
            
        h = coordinates[1] - coordinates[0] if len(coordinates) == n else 1.0
        
        for i in range(1, n - 1):
            laplacian = (
                field_values[i-1] - 2*field_values[i] + field_values[i+1]
            ) / (h**2)
            
            residual[i] = c**2 * laplacian
            
        return residual


class NavierStokesEquation(FieldEquation):
    """
    Navier-Stokes equations for fluid flow.
    
    Used for:
    - CFD (Computational Fluid Dynamics)
    - Aerodynamics
    - Hydrodynamics
    """
    
    def __init__(self):
        super().__init__()
        self._density = 1.0
        self._viscosity = 0.001
        self._reynolds_number = 1000.0
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="navier_stokes_equation",
            description="Navier-Stokes equations for computational fluid dynamics",
            version="1.0.0",
            category=ConstraintCategory.FLUID,
            constraint_type=ConstraintType.DIFFERENTIAL,
            parameters=[
                ConstraintParameter(
                    name="density",
                    param_type="float",
                    description="Fluid density (ρ)",
                    default_value=1.0,
                    min_value=0.0,
                    unit="kg/m³"
                ),
                ConstraintParameter(
                    name="viscosity",
                    param_type="float",
                    description="Dynamic viscosity (μ)",
                    default_value=0.001,
                    min_value=0.0,
                    unit="Pa·s"
                ),
                ConstraintParameter(
                    name="reynolds_number",
                    param_type="float",
                    description="Reynolds number (Re)",
                    default_value=1000.0,
                    min_value=0.0
                )
            ],
            tags=["fluid", "cfd", "navier_stokes", "aerodynamics"]
        )
        
    @property
    def field_type(self) -> FieldType:
        return FieldType.VECTOR
        
    @property
    def is_time_dependent(self) -> bool:
        return True
        
    def _setup(self) -> None:
        self._density = self._parameters.get("density", 1.0)
        self._viscosity = self._parameters.get("viscosity", 0.001)
        self._reynolds_number = self._parameters.get("reynolds_number", 1000.0)
        
    def compute_residual(self, 
                        field_values: np.ndarray,
                        coordinates: np.ndarray,
                        time: Optional[float] = None) -> np.ndarray:
        rho = self._density
        mu = self._viscosity
        Re = self._reynolds_number
        
        n = len(field_values)
        residual = np.zeros(n)
        
        if n < 3:
            return residual
            
        h = coordinates[1] - coordinates[0] if len(coordinates) == n else 1.0
        
        for i in range(1, n - 1):
            u = field_values[i]
            u_prev = field_values[i-1]
            u_next = field_values[i+1]
            
            convective = u * (u_next - u_prev) / (2 * h)
            viscous = mu / rho * (u_prev - 2*u + u_next) / (h**2)
            
            residual[i] = convective - viscous
            
        return residual


class FieldEquationRegistry:
    """
    Registry for field equations.
    """
    
    _equations: Dict[str, Type[FieldEquation]] = {}
    
    @classmethod
    def register(cls, name: str, equation_class: Type[FieldEquation]) -> None:
        cls._equations[name] = equation_class
        
    @classmethod
    def get(cls, name: str) -> Type[FieldEquation]:
        if name not in cls._equations:
            raise ValueError(f"Unknown field equation: {name}")
        return cls._equations[name]
        
    @classmethod
    def list_all(cls) -> List[str]:
        return list(cls._equations.keys())


FieldEquationRegistry.register("poisson", PoissonEquation)
FieldEquationRegistry.register("heat", HeatEquation)
FieldEquationRegistry.register("wave", WaveEquation)
FieldEquationRegistry.register("maxwell", MaxwellEquation)
FieldEquationRegistry.register("navier_stokes", NavierStokesEquation)

ConstraintRegistry.register("poisson_equation", PoissonEquation)
ConstraintRegistry.register("heat_equation", HeatEquation)
ConstraintRegistry.register("wave_equation", WaveEquation)
ConstraintRegistry.register("maxwell_equation", MaxwellEquation)
ConstraintRegistry.register("navier_stokes_equation", NavierStokesEquation)
