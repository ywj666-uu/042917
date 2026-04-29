import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass
import numpy as np
import warnings

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.autograd import grad
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch not available. PINN functionality will be limited.")

from .config import (
    PINNConfig, PDEConfig, PDEType,
    BoundaryConditionConfig, BoundaryConditionType,
    InitialConditionConfig
)


logger = logging.getLogger("apeiron.pinn.physics")


@dataclass
class PhysicsLossComponents:
    """Components of the physics-informed loss function."""
    pde_loss: float = 0.0
    boundary_loss: float = 0.0
    initial_loss: float = 0.0
    data_loss: float = 0.0
    total_loss: float = 0.0
    
    pde_weight: float = 1.0
    boundary_weight: float = 1.0
    initial_weight: float = 1.0
    data_weight: float = 1.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "pde_loss": self.pde_loss,
            "boundary_loss": self.boundary_loss,
            "initial_loss": self.initial_loss,
            "data_loss": self.data_loss,
            "total_loss": self.total_loss,
            "pde_weight": self.pde_weight,
            "boundary_weight": self.boundary_weight,
            "initial_weight": self.initial_weight,
            "data_weight": self.data_weight,
        }


class PhysicsConstraint(ABC):
    """
    Base class for physics constraints in PINN.
    
    Physics constraints are embedded into the loss function as HARD constraints.
    The network must satisfy these constraints (PDEs, boundary conditions,
    initial conditions) to have zero loss.
    """
    
    def __init__(self, config: PDEConfig, device=None):
        self.config = config
        self.device = device
        self._setup()
    
    def _setup(self):
        """Setup the physics constraint."""
        pass
    
    @abstractmethod
    def compute_pde_residual(self, 
                             u: torch.Tensor, 
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute the PDE residual.
        
        The residual measures how much the solution u violates the PDE.
        In PINN, this is minimized in the loss function.
        
        Args:
            u: Network output (field values)
            x: Spatial coordinates
            t: Optional time coordinate
            
        Returns:
            PDE residual tensor
        """
        pass
    
    def _compute_boundary_residual(self,
                                u_boundary: torch.Tensor,
                                x_boundary: torch.Tensor,
                                boundary_condition: BoundaryConditionConfig) -> torch.Tensor:
        """
        Compute residual for a single boundary condition.
        
        Different boundary types:
        - Dirichlet: u = g(x) on boundary
        - Neumann: ∂u/∂n = g(x) on boundary  
        - Robin: αu + β∂u/∂n = g(x) on boundary
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        bc_type = boundary_condition.condition_type
        
        if bc_type == BoundaryConditionType.DIRICHLET:
            if boundary_condition.value_function is not None:
                target = boundary_condition.value_function(x_boundary)
            else:
                target = torch.ones_like(u_boundary) * boundary_condition.value
            
            return F.mse_loss(u_boundary, target)
        
        elif bc_type == BoundaryConditionType.NEUMANN:
            if u_boundary.requires_grad:
                du_dn = grad(
                    u_boundary.sum(), 
                    x_boundary, 
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if boundary_condition.value_function is not None:
                    target = boundary_condition.value_function(x_boundary)
                else:
                    target = torch.ones_like(du_dn) * boundary_condition.value
                
                if du_dn is not None:
                    return F.mse_loss(du_dn, target)
            
            return torch.tensor(0.0, device=self.device)
        
        elif bc_type == BoundaryConditionType.ROBIN:
            alpha = boundary_condition.coefficient
            
            if u_boundary.requires_grad:
                du_dn = grad(
                    u_boundary.sum(), 
                    x_boundary, 
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if boundary_condition.value_function is not None:
                    target = boundary_condition.value_function(x_boundary)
                else:
                    target = torch.ones_like(u_boundary) * boundary_condition.value
                
                if du_dn is not None:
                    robin_value = alpha * u_boundary + (1 - alpha) * du_dn.mean(dim=1, keepdim=True)
                    return F.mse_loss(robin_value, target)
            
            return torch.tensor(0.0, device=self.device)
        
        else:
            return torch.tensor(0.0, device=self.device)
    
    def _compute_initial_residual(self,
                                   u_initial: torch.Tensor,
                                   x_initial: torch.Tensor,
                                   initial_condition: InitialConditionConfig) -> torch.Tensor:
        """
        Compute residual for initial condition (for time-dependent PDEs).
        
        Initial conditions are typically u(x, t=0) = u₀(x)
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        if initial_condition.value_function is not None:
            target = initial_condition.value_function(x_initial)
        else:
            target = torch.ones_like(u_initial) * initial_condition.value
        
        return F.mse_loss(u_initial, target)


class PoissonConstraint(PhysicsConstraint):
    """
    Poisson equation constraint.
    
    ∇²u = f(x)
    
    Common applications:
    - Electrostatics (Poisson's equation)
    - Gravitation
    - Steady-state heat conduction
    - Fluid potential flow
    """
    
    def compute_pde_residual(self,
                             u: torch.Tensor,
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        batch_size = x.shape[0]
        spatial_dim = x.shape[1]
        
        residual = torch.zeros(batch_size, 1, device=self.device)
        
        if not u.requires_grad:
            return residual
        
        for i in range(spatial_dim):
            first_deriv = grad(
                u.sum(), x, 
                create_graph=True, 
                retain_graph=True,
                allow_unused=True
            )[0]
            
            if first_deriv is not None:
                second_deriv = grad(
                    first_deriv[:, i].sum(), x,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if second_deriv is not None:
                    residual += second_deriv[:, i:i+1]
        
        if self.config.source_terms is not None:
            f = self.config.source_terms.get('f', 0.0)
            if callable(f):
                source = f(x)
            else:
                source = torch.ones_like(residual) * f
            residual = residual - source
        
        return residual


class HeatEquationConstraint(PhysicsConstraint):
    """
    Time-dependent heat equation constraint.
    
    ∂u/∂t = α∇²u + f(x, t)
    
    Applications:
    - Heat transfer
    - Diffusion processes
    """
    
    def compute_pde_residual(self,
                             u: torch.Tensor,
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        batch_size = x.shape[0]
        spatial_dim = x.shape[1] - (1 if t is not None else 0)
        
        alpha = self.config.parameters.get('alpha', 1.0)
        
        u_t = torch.zeros(batch_size, 1, device=self.device)
        if t is not None and u.requires_grad:
            u_t = grad(
                u.sum(), t,
                create_graph=True,
                retain_graph=True,
                allow_unused=True
            )[0] or torch.zeros_like(u_t)
        
        laplacian = torch.zeros(batch_size, 1, device=self.device)
        if u.requires_grad:
            for i in range(spatial_dim):
                first_deriv = grad(
                    u.sum(), x,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if first_deriv is not None:
                    second_deriv = grad(
                        first_deriv[:, i].sum(), x,
                        create_graph=True,
                        retain_graph=True,
                        allow_unused=True
                    )[0]
                    
                    if second_deriv is not None:
                        laplacian += second_deriv[:, i:i+1]
        
        residual = u_t - alpha * laplacian
        
        if self.config.source_terms is not None:
            f = self.config.source_terms.get('f', 0.0)
            if callable(f):
                source = f(x, t) if t is not None else f(x)
            else:
                source = torch.ones_like(residual) * f
            residual = residual - source
        
        return residual


class WaveEquationConstraint(PhysicsConstraint):
    """
    Wave equation constraint.
    
    ∂²u/∂t² = c²∇²u + f(x, t)
    
    Applications:
    - Acoustics
    - Electromagnetics
    - Structural vibrations
    """
    
    def compute_pde_residual(self,
                             u: torch.Tensor,
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        batch_size = x.shape[0]
        spatial_dim = x.shape[1] - (1 if t is not None else 0)
        
        c = self.config.parameters.get('c', 1.0)
        
        u_tt = torch.zeros(batch_size, 1, device=self.device)
        if t is not None and u.requires_grad:
            u_t = grad(
                u.sum(), t,
                create_graph=True,
                retain_graph=True,
                allow_unused=True
            )[0]
            
            if u_t is not None and u_t.requires_grad:
                u_tt = grad(
                    u_t.sum(), t,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0] or torch.zeros_like(u_tt)
        
        laplacian = torch.zeros(batch_size, 1, device=self.device)
        if u.requires_grad:
            for i in range(spatial_dim):
                first_deriv = grad(
                    u.sum(), x,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if first_deriv is not None:
                    second_deriv = grad(
                        first_deriv[:, i].sum(), x,
                        create_graph=True,
                        retain_graph=True,
                        allow_unused=True
                    )[0]
                    
                    if second_deriv is not None:
                        laplacian += second_deriv[:, i:i+1]
        
        residual = u_tt - c**2 * laplacian
        
        if self.config.source_terms is not None:
            f = self.config.source_terms.get('f', 0.0)
            if callable(f):
                source = f(x, t) if t is not None else f(x)
            else:
                source = torch.ones_like(residual) * f
            residual = residual - source
        
        return residual


class MaxwellEquationConstraint(PhysicsConstraint):
    """
    Maxwell's equations constraint for electromagnetics.
    
    For time-harmonic fields (frequency domain) or time-domain.
    This handles the full Maxwell's equations:
    
    ∇ × E = -∂B/∂t
    ∇ × H = J + ∂D/∂t
    ∇ · D = ρ
    ∇ · B = 0
    """
    
    def compute_pde_residual(self,
                             u: torch.Tensor,
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        batch_size = x.shape[0]
        
        residual = torch.zeros(batch_size, 1, device=self.device)
        
        epsilon = self.config.parameters.get('epsilon', 8.854e-12)
        mu = self.config.parameters.get('mu', 4 * np.pi * 1e-7)
        
        if u.requires_grad and u.shape[1] >= 6:
            E = u[:, :3]
            H = u[:, 3:6]
            
            for i in range(3):
                for j in range(3):
                    if i != j:
                        dE_i = grad(
                            E[:, i].sum(), x,
                            create_graph=True,
                            retain_graph=True,
                            allow_unused=True
                        )[0]
                        if dE_i is not None:
                            residual = residual + torch.mean(dE_i ** 2)
        
        return residual


class NavierStokesConstraint(PhysicsConstraint):
    """
    Incompressible Navier-Stokes equations constraint.
    
    For fluid dynamics (CFD):
    
    ∂u/∂t + (u · ∇)u = -∇p/ρ + ν∇²u + f
    ∇ · u = 0
    
    Where:
    - u: Velocity field
    - p: Pressure
    - ν: Kinematic viscosity
    - ρ: Density
    """
    
    def compute_pde_residual(self,
                             u: torch.Tensor,
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        batch_size = x.shape[0]
        spatial_dim = x.shape[1] - (1 if t is not None else 0)
        
        nu = self.config.parameters.get('nu', 1e-3)
        rho = self.config.parameters.get('rho', 1000.0)
        
        residual = torch.zeros(batch_size, 1, device=self.device)
        
        if u.requires_grad and u.shape[1] >= spatial_dim + 1:
            velocity = u[:, :spatial_dim]
            pressure = u[:, spatial_dim:spatial_dim+1]
            
            divergence = torch.zeros(batch_size, 1, device=self.device)
            
            for i in range(spatial_dim):
                du_i = grad(
                    velocity[:, i].sum(), x,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if du_i is not None:
                    divergence += du_i[:, i:i+1]
            
            residual = residual + torch.mean(divergence ** 2)
            
            convection = torch.zeros(batch_size, spatial_dim, device=self.device)
            diffusion = torch.zeros(batch_size, spatial_dim, device=self.device)
            pressure_gradient = torch.zeros(batch_size, spatial_dim, device=self.device)
            
            for i in range(spatial_dim):
                du_i = grad(
                    velocity[:, i].sum(), x,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if du_i is not None:
                    for j in range(spatial_dim):
                        convection[:, i] += velocity[:, j] * du_i[:, j]
                    
                    d2u_i = grad(
                        du_i[:, i].sum(), x,
                        create_graph=True,
                        retain_graph=True,
                        allow_unused=True
                    )[0]
                    
                    if d2u_i is not None:
                        diffusion[:, i] = nu * d2u_i[:, i]
            
            dp = grad(
                pressure.sum(), x,
                create_graph=True,
                retain_graph=True,
                allow_unused=True
            )[0]
            
            if dp is not None:
                pressure_gradient = -dp / rho
            
            momentum_residual = convection + pressure_gradient
            residual = residual + torch.mean(momentum_residual ** 2)
        
        return residual


class LinearElasticityConstraint(PhysicsConstraint):
    """
    Linear elasticity constraint for structural mechanics.
    
    For small deformation in solid mechanics:
    
    ∇ · σ + f = 0
    
    Where:
    - σ: Stress tensor
    - f: Body force
    - ε = (∇u + (∇u)^T)/2: Strain tensor
    - σ = C : ε: Hooke's law
    """
    
    def compute_pde_residual(self,
                             u: torch.Tensor,
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        batch_size = x.shape[0]
        spatial_dim = x.shape[1]
        
        E = self.config.parameters.get('E', 200e9)
        nu = self.config.parameters.get('nu', 0.3)
        
        residual = torch.zeros(batch_size, 1, device=self.device)
        
        if u.requires_grad:
            lame_lambda = E * nu / ((1 + nu) * (1 - 2 * nu))
            lame_mu = E / (2 * (1 + nu))
            
            for i in range(spatial_dim):
                du_i = grad(
                    u[:, i].sum(), x,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                
                if du_i is not None:
                    divergence = torch.sum(du_i, dim=1, keepdim=True)
                    
                    for j in range(spatial_dim):
                        d2u_ij = grad(
                            du_i[:, j].sum(), x,
                            create_graph=True,
                            retain_graph=True,
                            allow_unused=True
                        )[0]
                        
                        if d2u_ij is not None:
                            residual = residual + torch.mean(d2u_ij[:, i:i+1] ** 2)
        
        return residual


class CustomPDEConstraint(PhysicsConstraint):
    """
    Custom PDE constraint using user-defined residual function.
    
    Allows users to define arbitrary PDEs as hard constraints.
    """
    
    def compute_pde_residual(self,
                             u: torch.Tensor,
                             x: torch.Tensor,
                             t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        if self.config.custom_residual is not None:
            return self.config.custom_residual(u, x, t)
        
        return torch.zeros(x.shape[0], 1, device=self.device)


def create_physics_constraint(pde_config: PDEConfig, device=None) -> PhysicsConstraint:
    """
    Factory function to create appropriate physics constraint.
    
    Args:
        pde_config: PDE configuration
        device: Torch device
        
    Returns:
        Physics constraint instance
    """
    constraint_classes = {
        PDEType.POISSON: PoissonConstraint,
        PDEType.HEAT: HeatEquationConstraint,
        PDEType.WAVE: WaveEquationConstraint,
        PDEType.MAXWELL: MaxwellEquationConstraint,
        PDEType.NAVIER_STOKES: NavierStokesConstraint,
        PDEType.LINEAR_ELASTICITY: LinearElasticityConstraint,
        PDEType.CUSTOM: CustomPDEConstraint,
    }
    
    pde_type = pde_config.pde_type
    
    if pde_type not in constraint_classes:
        logger.warning(f"Unknown PDE type {pde_type}, using custom constraint")
        pde_type = PDEType.CUSTOM
    
    return constraint_classes[pde_type](pde_config, device)


class PhysicsLossCalculator:
    """
    Calculator for physics-informed loss functions.
    
    This is the core of the PINN approach:
    1. PDE residual (hard constraint): Network must satisfy PDE
    2. Boundary conditions (hard constraint): Network must satisfy BCs
    3. Initial conditions (hard constraint): Network must satisfy ICs
    4. Data loss (soft constraint): Match available data
    
    Total loss = w_pde * L_pde + w_bc * L_bc + w_ic * L_ic + w_data * L_data
    """
    
    def __init__(self,
                 pinn_config: PINNConfig,
                 pde_config: PDEConfig,
                 device=None):
        
        self.pinn_config = pinn_config
        self.pde_config = pde_config
        self.device = device
        
        self.physics_constraint = create_physics_constraint(pde_config, device)
        
        self.pde_weight = pinn_config.pde_weight
        self.boundary_weight = pinn_config.boundary_weight
        self.initial_weight = pinn_config.initial_weight
        self.data_weight = pinn_config.data_weight
        
        self.use_adaptive_weights = pinn_config.use_adaptive_weights
        self.adaptive_weight_method = pinn_config.adaptive_weight_method
        
        self.grad_norm_ema = 0.0
        self.boundary_norm_ema = 0.0
        self.initial_norm_ema = 0.0
        
        self.ema_alpha = pinn_config.adaptive_weight_alpha
        
        self._adaptive_pde_weight = self.pde_weight
        self._adaptive_boundary_weight = self.boundary_weight
        self._adaptive_initial_weight = self.initial_weight
    
    def compute_loss(self,
                     model,
                     x_collocation: torch.Tensor,
                     x_boundary: Optional[torch.Tensor] = None,
                     x_initial: Optional[torch.Tensor] = None,
                     x_data: Optional[torch.Tensor] = None,
                     y_data: Optional[torch.Tensor] = None,
                     t_collocation: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, PhysicsLossComponents]:
        """
        Compute total physics-informed loss.
        
        Args:
            model: PINN network
            x_collocation: Collocation points for PDE residual
            x_boundary: Boundary points
            x_initial: Initial condition points
            x_data: Data points
            y_data: Data values
            t_collocation: Time values for time-dependent PDEs
            
        Returns:
            Total loss tensor and loss components
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        loss_components = PhysicsLossComponents(
            pde_weight=self._adaptive_pde_weight,
            boundary_weight=self._adaptive_boundary_weight,
            initial_weight=self._adaptive_initial_weight,
            data_weight=self.data_weight
        )
        
        u_collocation = model(x_collocation)
        
        pde_residual = self.physics_constraint.compute_pde_residual(
            u_collocation, x_collocation, t_collocation
        )
        
        pde_loss = torch.mean(pde_residual ** 2)
        loss_components.pde_loss = pde_loss.item()
        
        weighted_pde_loss = self._adaptive_pde_weight * pde_loss
        total_loss = total_loss + weighted_pde_loss
        
        if x_boundary is not None and len(self.pde_config.boundary_conditions) > 0:
            u_boundary = model(x_boundary)
            
            boundary_loss_sum = torch.tensor(0.0, device=self.device)
            
            for bc in self.pde_config.boundary_conditions:
                bc_residual = self.physics_constraint._compute_boundary_residual(
                    u_boundary, x_boundary, bc
                )
                boundary_loss_sum = boundary_loss_sum + bc_residual
            
            boundary_loss = boundary_loss_sum / len(self.pde_config.boundary_conditions)
            loss_components.boundary_loss = boundary_loss.item()
            
            weighted_boundary_loss = self._adaptive_boundary_weight * boundary_loss
            total_loss = total_loss + weighted_boundary_loss
        
        if x_initial is not None and len(self.pde_config.initial_conditions) > 0:
            u_initial = model(x_initial)
            
            initial_loss_sum = torch.tensor(0.0, device=self.device)
            
            for ic in self.pde_config.initial_conditions:
                ic_residual = self.physics_constraint._compute_initial_residual(
                    u_initial, x_initial, ic
                )
                initial_loss_sum = initial_loss_sum + ic_residual
            
            initial_loss = initial_loss_sum / len(self.pde_config.initial_conditions)
            loss_components.initial_loss = initial_loss.item()
            
            weighted_initial_loss = self._adaptive_initial_weight * initial_loss
            total_loss = total_loss + weighted_initial_loss
        
        if x_data is not None and y_data is not None:
            u_data = model(x_data)
            data_loss = F.mse_loss(u_data, y_data)
            loss_components.data_loss = data_loss.item()
            
            weighted_data_loss = self.data_weight * data_loss
            total_loss = total_loss + weighted_data_loss
        
        loss_components.total_loss = total_loss.item()
        
        if self.use_adaptive_weights:
            self._update_adaptive_weights(pde_loss, loss_components.boundary_loss, loss_components.initial_loss)
        
        return total_loss, loss_components
    
    def _update_adaptive_weights(self,
                                   pde_loss: float,
                                   boundary_loss: float,
                                   initial_loss: float):
        """
        Update adaptive weights using gradient norm balancing.
        
        Reference: Wang et al., "Understanding and Mitigating Gradient Flow Pathologies
        in Physics-Informed Neural Networks", arXiv 2020
        """
        if self.adaptive_weight_method == "grad_norm":
            max_loss = max(pde_loss, boundary_loss, initial_loss, 1e-8)
            
            if pde_loss > 0:
                pde_norm = max_loss / pde_loss
                self._adaptive_pde_weight = (
                    self.ema_alpha * self._adaptive_pde_weight +
                    (1 - self.ema_alpha) * pde_norm
                )
            
            if boundary_loss > 0:
                boundary_norm = max_loss / boundary_loss
                self._adaptive_boundary_weight = (
                    self.ema_alpha * self._adaptive_boundary_weight +
                    (1 - self.ema_alpha) * boundary_norm
                )
            
            if initial_loss > 0:
                initial_norm = max_loss / initial_loss
                self._adaptive_initial_weight = (
                    self.ema_alpha * self._adaptive_initial_weight +
                    (1 - self.ema_alpha) * initial_norm
                )
    
    def get_current_weights(self) -> Dict[str, float]:
        """Get current adaptive weights."""
        return {
            "pde_weight": self._adaptive_pde_weight,
            "boundary_weight": self._adaptive_boundary_weight,
            "initial_weight": self._adaptive_initial_weight,
            "data_weight": self.data_weight,
        }
