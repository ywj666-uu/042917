import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np


class NetworkType(Enum):
    MLP = "mlp"
    RESNET = "resnet"
    SIREN = "siren"
    FOURIER = "fourier"
    MODIFIED_SIREN = "modified_siren"


class PDEType(Enum):
    POISSON = "poisson"
    HEAT = "heat"
    WAVE = "wave"
    MAXWELL = "maxwell"
    NAVIER_STOKES = "navier_stokes"
    LINEAR_ELASTICITY = "linear_elasticity"
    CUSTOM = "custom"


class BoundaryConditionType(Enum):
    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    ROBIN = "robin"
    PERIODIC = "periodic"


class OptimizationMode(Enum):
    PINN_ONLY = "pinn_only"
    NSGA3_ONLY = "nsga3_only"
    FUSED = "fused"


@dataclass
class PINNConfig:
    """
    Configuration for Physics-Informed Neural Network (PINN).
    
    PINN embeds physical field equations directly into the neural network's
    loss function as hard constraints, enabling data-efficient physics-constrained learning.
    """
    
    network_type: NetworkType = NetworkType.MLP
    hidden_layers: int = 8
    hidden_units: int = 256
    activation: str = "tanh"
    use_skip_connections: bool = False
    
    input_dim: int = 2
    output_dim: int = 1
    
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 10000
    batch_size: int = 1024
    
    pde_weight: float = 1.0
    boundary_weight: float = 100.0
    initial_weight: float = 100.0
    data_weight: float = 1.0
    
    use_gradient_clipping: bool = True
    gradient_clip_val: float = 1.0
    use_scheduler: bool = True
    scheduler_type: str = "cosine"
    warmup_epochs: int = 500
    
    use_adaptive_weights: bool = True
    adaptive_weight_method: str = "grad_norm"
    adaptive_weight_alpha: float = 0.9
    
    collocation_points: int = 10000
    boundary_points: int = 1000
    initial_points: int = 500
    data_points: int = 0
    
    use_gradient_enhancement: bool = False
    gradient_enhancement_weight: float = 0.1
    
    use_attention: bool = False
    attention_heads: int = 4
    attention_layers: int = 2
    
    use_fourier_features: bool = False
    fourier_scale: float = 10.0
    fourier_features: int = 128
    
    logging_interval: int = 100
    visualization_interval: int = 500
    checkpoint_interval: int = 1000
    early_stopping_patience: int = 500
    early_stopping_min_delta: float = 1e-6
    
    random_seed: int = 42
    verbose: bool = True
    use_gpu: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "network_type": self.network_type.value,
            "hidden_layers": self.hidden_layers,
            "hidden_units": self.hidden_units,
            "activation": self.activation,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "pde_weight": self.pde_weight,
            "boundary_weight": self.boundary_weight,
            "initial_weight": self.initial_weight,
            "data_weight": self.data_weight,
            "use_adaptive_weights": self.use_adaptive_weights,
            "collocation_points": self.collocation_points,
            "boundary_points": self.boundary_points,
            "initial_points": self.initial_points,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PINNConfig":
        result = cls()
        for key, value in data.items():
            if hasattr(result, key):
                if key == "network_type" and isinstance(value, str):
                    setattr(result, key, NetworkType(value))
                else:
                    setattr(result, key, value)
        return result


@dataclass
class BoundaryConditionConfig:
    """Configuration for boundary conditions in PINN."""
    
    condition_type: BoundaryConditionType
    region: str = "all"
    value: Optional[Any] = None
    value_function: Optional[callable] = None
    coefficient: float = 1.0
    
    def validate(self) -> bool:
        if self.value is None and self.value_function is None:
            return False
        return True


@dataclass
class InitialConditionConfig:
    """Configuration for initial conditions in time-dependent PINN."""
    
    value: Optional[Any] = None
    value_function: Optional[callable] = None
    time_value: float = 0.0
    
    def validate(self) -> bool:
        return self.value is not None or self.value_function is not None


@dataclass
class PDEConfig:
    """
    Configuration for a PDE problem in PINN.
    
    This defines the physics problem that the neural network must satisfy
    as a hard constraint.
    """
    
    pde_type: PDEType
    input_dim: int = 2
    output_dim: int = 1
    
    domain: Optional[Dict[str, Tuple[float, float]]] = None
    time_domain: Optional[Tuple[float, float]] = None
    
    parameters: Dict[str, float] = field(default_factory=dict)
    
    source_terms: Optional[Dict[str, Any]] = None
    
    boundary_conditions: List[BoundaryConditionConfig] = field(default_factory=list)
    initial_conditions: List[InitialConditionConfig] = field(default_factory=list)
    
    custom_residual: Optional[callable] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "pde_type": self.pde_type.value,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "domain": self.domain,
            "time_domain": self.time_domain,
            "parameters": self.parameters,
            "num_boundary_conditions": len(self.boundary_conditions),
            "num_initial_conditions": len(self.initial_conditions),
        }


@dataclass
class NSGA3Config:
    """
    Configuration for NSGA-III (Non-dominated Sorting Genetic Algorithm III).
    
    NSGA-III handles multi-objective optimization with reference-point based
    non-dominated sorting, designed for many-objective optimization problems.
    """
    
    population_size: int = 100
    num_generations: int = 100
    
    num_objectives: int = 2
    num_reference_points: int = 12
    
    crossover_prob: float = 0.9
    crossover_eta: float = 20.0
    mutation_prob: float = 0.1
    mutation_eta: float = 20.0
    
    selection_type: str = "tournament"
    tournament_size: int = 2
    elitism_ratio: float = 0.1
    
    variable_bounds: Optional[List[Tuple[float, float]]] = None
    variable_types: Optional[List[str]] = None
    
    use_gradient_guided: bool = True
    gradient_weight: float = 0.3
    gradient_clip_val: float = 1.0
    
    use_adaptive_mutation: bool = True
    mutation_adaptation_rate: float = 0.1
    
    logging_interval: int = 10
    visualization_interval: int = 50
    checkpoint_interval: int = 100
    
    pareto_front_size: int = 50
    
    random_seed: int = 42
    verbose: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "population_size": self.population_size,
            "num_generations": self.num_generations,
            "num_objectives": self.num_objectives,
            "num_reference_points": self.num_reference_points,
            "crossover_prob": self.crossover_prob,
            "mutation_prob": self.mutation_prob,
            "use_gradient_guided": self.use_gradient_guided,
            "gradient_weight": self.gradient_weight,
        }


@dataclass
class DesignObjective:
    """
    Configuration for a design objective (soft constraint) in multi-objective optimization.
    
    These are handled by NSGA-III as soft constraints that are minimized or maximized.
    """
    
    name: str
    direction: str = "minimize"
    weight: float = 1.0
    priority: int = 1
    
    upper_bound: Optional[float] = None
    lower_bound: Optional[float] = None
    target_value: Optional[float] = None
    
    evaluation_function: Optional[callable] = None
    
    def validate(self) -> bool:
        if self.direction not in ["minimize", "maximize"]:
            return False
        if self.weight <= 0:
            return False
        return True


@dataclass
class FusedConfig:
    """
    Configuration for PINN + NSGA-III fused optimization.
    
    This enables gradient-guided evolutionary algorithms where:
    - PINN provides gradient information from physical constraints
    - NSGA-III uses gradients to guide mutation and crossover
    - Results are bi-directionally optimized
    """
    
    optimization_mode: OptimizationMode = OptimizationMode.FUSED
    
    pinn_iterations_per_cycle: int = 100
    nsga3_generations_per_cycle: int = 10
    total_cycles: int = 20
    
    gradient_transfer_rate: float = 0.5
    population_seed_from_pinn: bool = True
    pinn_initialization_from_population: bool = True
    
    adaptive_weight_scheme: str = "performance_based"
    min_pinn_weight: float = 0.1
    min_nsga3_weight: float = 0.1
    
    use_pareto_guided_pinn: bool = True
    pareto_guide_weight: float = 0.2
    
    early_stopping_pareto_generations: int = 10
    early_stopping_pareto_threshold: float = 1e-4
    
    logging_interval: int = 1
    checkpoint_interval: int = 5
    
    random_seed: int = 42
    verbose: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimization_mode": self.optimization_mode.value,
            "pinn_iterations_per_cycle": self.pinn_iterations_per_cycle,
            "nsga3_generations_per_cycle": self.nsga3_generations_per_cycle,
            "total_cycles": self.total_cycles,
            "gradient_transfer_rate": self.gradient_transfer_rate,
            "population_seed_from_pinn": self.population_seed_from_pinn,
            "pinn_initialization_from_population": self.pinn_initialization_from_population,
        }


@dataclass
class MultiObjectiveProblem:
    """
    Complete configuration for a multi-objective optimization problem with physics constraints.
    
    This combines:
    1. Physics constraints (PDEs, BCs, ICs) - Hard constraints via PINN
    2. Design objectives (cost, efficiency, etc.) - Soft constraints via NSGA-III
    """
    
    name: str = "unnamed_problem"
    description: str = ""
    
    pde_config: Optional[PDEConfig] = None
    design_objectives: List[DesignObjective] = field(default_factory=list)
    
    variable_dim: int = 1
    variable_bounds: List[Tuple[float, float]] = field(default_factory=list)
    
    output_mapping: Optional[callable] = None
    
    def validate(self) -> Tuple[bool, List[str]]:
        errors = []
        
        if self.pde_config is None:
            errors.append("PDE config is required")
        elif not self.pde_config.boundary_conditions:
            errors.append("At least one boundary condition is required")
        
        if not self.design_objectives:
            errors.append("At least one design objective is required")
        
        for i, obj in enumerate(self.design_objectives):
            if not obj.validate():
                errors.append(f"Design objective {i} ({obj.name}) is invalid")
        
        if len(self.variable_bounds) != self.variable_dim:
            errors.append(f"Variable bounds count ({len(self.variable_bounds)}) does not match variable dimension ({self.variable_dim})")
        
        return len(errors) == 0, errors
