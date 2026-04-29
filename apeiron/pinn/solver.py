import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass
import numpy as np
import os
import warnings

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.optim.lr_scheduler import (
        CosineAnnealingLR, StepLR, ReduceLROnPlateau, LinearLR
    )
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch not available. PINN functionality will be limited.")

from .config import (
    PINNConfig, PDEConfig, PDEType,
    BoundaryConditionConfig, BoundaryConditionType
)
from .networks import create_pinn_network, BasePINNNetwork
from .physics import PhysicsLossCalculator, PhysicsLossComponents


logger = logging.getLogger("apeiron.pinn.solver")


@dataclass
class PINNSolution:
    """Result from PINN solver."""
    solution: np.ndarray
    coordinates: np.ndarray
    loss_history: List[float]
    pde_loss_history: List[float]
    boundary_loss_history: List[float]
    initial_loss_history: List[float]
    data_loss_history: List[float]
    
    final_loss: float
    final_pde_loss: float
    final_boundary_loss: float
    final_initial_loss: float
    final_data_loss: float
    
    converged: bool
    training_epochs: int
    training_time: float
    
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "solution_shape": list(self.solution.shape),
            "coordinates_shape": list(self.coordinates.shape),
            "loss_history": self.loss_history,
            "pde_loss_history": self.pde_loss_history,
            "boundary_loss_history": self.boundary_loss_history,
            "initial_loss_history": self.initial_loss_history,
            "data_loss_history": self.data_loss_history,
            "final_loss": self.final_loss,
            "final_pde_loss": self.final_pde_loss,
            "final_boundary_loss": self.final_boundary_loss,
            "final_initial_loss": self.final_initial_loss,
            "final_data_loss": self.final_data_loss,
            "converged": self.converged,
            "training_epochs": self.training_epochs,
            "training_time": self.training_time,
            "metadata": self.metadata,
        }


@dataclass
class PINNDesignParameters:
    """Design parameters optimized by PINN."""
    values: np.ndarray
    bounds: List[Tuple[float, float]]
    
    constraint_violation: float
    objective_values: Dict[str, float]
    
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "values": self.values.tolist(),
            "bounds": self.bounds,
            "constraint_violation": self.constraint_violation,
            "objective_values": self.objective_values,
            "metadata": self.metadata,
        }


class CollocationPointGenerator:
    """Generator for collocation points in PINN training."""
    
    def __init__(self, 
                 domain: Optional[Dict[str, Tuple[float, float]]] = None,
                 time_domain: Optional[Tuple[float, float]] = None,
                 device=None):
        self.domain = domain
        self.time_domain = time_domain
        self.device = device
        
        self._default_domain = {
            'x': (0.0, 1.0),
            'y': (0.0, 1.0),
            'z': (0.0, 1.0),
        }
        
    def generate_collocation_points(self,
                                      n_points: int,
                                      spatial_dim: int = 2,
                                      include_time: bool = False) -> np.ndarray:
        """
        Generate random collocation points in the domain.
        
        Args:
            n_points: Number of points to generate
            spatial_dim: Spatial dimension (1, 2, or 3)
            include_time: Whether to include time dimension
            
        Returns:
            Collocation points array of shape [n_points, dim]
        """
        domain = self.domain if self.domain else self._default_domain
        
        points = np.random.uniform(0.0, 1.0, (n_points, spatial_dim + (1 if include_time else 0)))
        
        for i in range(spatial_dim):
            axis = ['x', 'y', 'z'][i]
            if axis in domain:
                low, high = domain[axis]
                points[:, i] = points[:, i] * (high - low) + low
        
        if include_time and self.time_domain:
            t_low, t_high = self.time_domain
            points[:, -1] = points[:, -1] * (t_high - t_low) + t_low
        
        return points.astype(np.float32)
    
    def generate_boundary_points(self,
                                  n_points: int,
                                  spatial_dim: int = 2) -> np.ndarray:
        """
        Generate points on the boundary of the domain.
        
        For PINN boundary conditions.
        """
        domain = self.domain if self.domain else self._default_domain
        
        boundary_points = []
        points_per_boundary = n_points // (2 * spatial_dim)
        
        for i in range(spatial_dim):
            axis = ['x', 'y', 'z'][i]
            low, high = domain.get(axis, (0.0, 1.0))
            
            points_low = np.random.uniform(0.0, 1.0, (points_per_boundary, spatial_dim))
            points_low[:, i] = low
            
            points_high = np.random.uniform(0.0, 1.0, (points_per_boundary, spatial_dim))
            points_high[:, i] = high
            
            boundary_points.extend([points_low, points_high])
        
        all_boundary_points = np.vstack(boundary_points)
        
        for i in range(spatial_dim):
            if i == 0:
                continue
            axis = ['x', 'y', 'z'][i]
            if axis in domain:
                low, high = domain[axis]
                all_boundary_points[:, i] = all_boundary_points[:, i] * (high - low) + low
        
        return all_boundary_points.astype(np.float32)
    
    def generate_initial_points(self,
                                 n_points: int,
                                 spatial_dim: int = 2,
                                 t_value: float = 0.0) -> np.ndarray:
        """
        Generate initial condition points (for time-dependent PDEs).
        
        Points at t = t_value with random spatial coordinates.
        """
        domain = self.domain if self.domain else self._default_domain
        
        points = np.random.uniform(0.0, 1.0, (n_points, spatial_dim + 1))
        points[:, -1] = t_value
        
        for i in range(spatial_dim):
            axis = ['x', 'y', 'z'][i]
            if axis in domain:
                low, high = domain[axis]
                points[:, i] = points[:, i] * (high - low) + low
        
        return points.astype(np.float32)


class PINNSolver:
    """
    Physics-Informed Neural Network Solver.
    
    This solver uses PINNs to solve PDEs with:
    - Physics constraints as HARD constraints (embedded in loss)
    - Automatic differentiation for PDE residuals
    - Adaptive weights for balanced training
    
    Key features:
    1. Supports multiple network architectures (MLP, ResNet, SIREN, Fourier, Attention)
    2. Supports multiple PDE types (Poisson, Heat, Wave, Maxwell, Navier-Stokes, Linear Elasticity)
    3. Adaptive learning rate scheduling
    4. Early stopping
    5. Gradient clipping
    """
    
    def __init__(self,
                 pinn_config: PINNConfig,
                 pde_config: PDEConfig,
                 logger_instance: Optional[logging.Logger] = None):
        
        self.pinn_config = pinn_config
        self.pde_config = pde_config
        self.logger = logger_instance or logger
        
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for PINNSolver")
        
        self._device = self._setup_device()
        
        self.model = create_pinn_network(pinn_config)
        self.model.to(self._device)
        
        self.loss_calculator = PhysicsLossCalculator(
            pinn_config, pde_config, self._device
        )
        
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        
        self.collocation_generator = CollocationPointGenerator(
            domain=pde_config.domain,
            time_domain=pde_config.time_domain,
            device=self._device
        )
        
        self.training_history = {
            "total_loss": [],
            "pde_loss": [],
            "boundary_loss": [],
            "initial_loss": [],
            "data_loss": [],
            "learning_rate": [],
        }
        
        self.best_loss = float('inf')
        self.best_model_state = None
        self.epochs_trained = 0
        
        self.logger.info(f"PINNSolver initialized on device: {self._device}")
        self.logger.info(f"Network type: {pinn_config.network_type.value}")
        self.logger.info(f"PDE type: {pde_config.pde_type.value}")
        self.logger.info(f"Trainable parameters: {self.model.count_parameters()}")
    
    def _setup_device(self):
        if self.pinn_config.use_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
            self.logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cpu")
            self.logger.info("Using CPU")
        return device
    
    def _setup_optimizer(self):
        optimizer_type = "adam"
        
        if optimizer_type.lower() == "adam":
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.pinn_config.learning_rate,
                weight_decay=self.pinn_config.weight_decay
            )
        elif optimizer_type.lower() == "lbfgs":
            optimizer = optim.LBFGS(
                self.model.parameters(),
                lr=self.pinn_config.learning_rate,
                history_size=100
            )
        else:
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.pinn_config.learning_rate
            )
        
        return optimizer
    
    def _setup_scheduler(self):
        if not self.pinn_config.use_scheduler:
            return None
        
        scheduler_type = self.pinn_config.scheduler_type
        
        if scheduler_type == "cosine":
            scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.pinn_config.epochs - self.pinn_config.warmup_epochs
            )
        elif scheduler_type == "step":
            scheduler = StepLR(
                self.optimizer,
                step_size=self.pinn_config.epochs // 10,
                gamma=0.5
            )
        elif scheduler_type == "plateau":
            scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=50
            )
        else:
            scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.pinn_config.epochs
            )
        
        return scheduler
    
    def _generate_training_batch(self):
        """Generate a batch of training points."""
        config = self.pinn_config
        pde_config = self.pde_config
        
        is_time_dependent = pde_config.time_domain is not None
        spatial_dim = pde_config.input_dim - (1 if is_time_dependent else 0)
        
        x_collocation = self.collocation_generator.generate_collocation_points(
            config.collocation_points,
            spatial_dim=spatial_dim,
            include_time=is_time_dependent
        )
        
        x_collocation_torch = torch.tensor(
            x_collocation, dtype=torch.float32, device=self._device, requires_grad=True
        )
        
        x_boundary_torch = None
        if config.boundary_points > 0 and pde_config.boundary_conditions:
            x_boundary = self.collocation_generator.generate_boundary_points(
                config.boundary_points,
                spatial_dim=spatial_dim
            )
            x_boundary_torch = torch.tensor(
                x_boundary, dtype=torch.float32, device=self._device, requires_grad=True
            )
        
        x_initial_torch = None
        if is_time_dependent and config.initial_points > 0 and pde_config.initial_conditions:
            t0 = pde_config.time_domain[0] if pde_config.time_domain else 0.0
            x_initial = self.collocation_generator.generate_initial_points(
                config.initial_points,
                spatial_dim=spatial_dim,
                t_value=t0
            )
            x_initial_torch = torch.tensor(
                x_initial, dtype=torch.float32, device=self._device, requires_grad=True
            )
        
        return x_collocation_torch, x_boundary_torch, x_initial_torch
    
    def train_step(self) -> PhysicsLossComponents:
        """Perform a single training step."""
        self.model.train()
        
        x_collocation, x_boundary, x_initial = self._generate_training_batch()
        
        self.optimizer.zero_grad()
        
        loss, loss_components = self.loss_calculator.compute_loss(
            model=self.model,
            x_collocation=x_collocation,
            x_boundary=x_boundary,
            x_initial=x_initial,
            x_data=None,
            y_data=None
        )
        
        loss.backward()
        
        if self.pinn_config.use_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.pinn_config.gradient_clip_val
            )
        
        self.optimizer.step()
        
        return loss_components
    
    def train(self,
              max_epochs: Optional[int] = None,
              callback: Optional[Callable] = None) -> PINNSolution:
        """
        Train the PINN.
        
        Args:
            max_epochs: Maximum number of epochs (overrides config)
            callback: Optional callback function called each epoch
            
        Returns:
            PINNSolution object
        """
        import time
        
        start_time = time.time()
        epochs = max_epochs if max_epochs else self.pinn_config.epochs
        
        patience_counter = 0
        best_loss = float('inf')
        
        self.logger.info(f"Starting training for {epochs} epochs...")
        self.logger.info(f"  - Collocation points: {self.pinn_config.collocation_points}")
        self.logger.info(f"  - Boundary points: {self.pinn_config.boundary_points}")
        self.logger.info(f"  - Initial points: {self.pinn_config.initial_points}")
        
        for epoch in range(epochs):
            loss_components = self.train_step()
            
            self.training_history["total_loss"].append(loss_components.total_loss)
            self.training_history["pde_loss"].append(loss_components.pde_loss)
            self.training_history["boundary_loss"].append(loss_components.boundary_loss)
            self.training_history["initial_loss"].append(loss_components.initial_loss)
            self.training_history["data_loss"].append(loss_components.data_loss)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.training_history["learning_rate"].append(current_lr)
            
            if loss_components.total_loss < best_loss:
                best_loss = loss_components.total_loss
                patience_counter = 0
                
                import copy
                self.best_model_state = copy.deepcopy(self.model.state_dict())
            else:
                patience_counter += 1
            
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(loss_components.total_loss)
                else:
                    if epoch >= self.pinn_config.warmup_epochs:
                        self.scheduler.step()
            
            if (epoch + 1) % self.pinn_config.logging_interval == 0:
                adaptive_weights = self.loss_calculator.get_current_weights()
                self.logger.info(
                    f"Epoch {epoch+1}/{epochs}: "
                    f"Loss={loss_components.total_loss:.2e}, "
                    f"PDE={loss_components.pde_loss:.2e}, "
                    f"BC={loss_components.boundary_loss:.2e}, "
                    f"IC={loss_components.initial_loss:.2e}, "
                    f"LR={current_lr:.2e}"
                )
            
            if (epoch + 1) % self.pinn_config.checkpoint_interval == 0:
                self._save_checkpoint(epoch)
            
            if patience_counter >= self.pinn_config.early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
            
            if callback is not None:
                callback(epoch, loss_components)
        
        self.epochs_trained = epoch + 1
        
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        training_time = time.time() - start_time
        solution = self._create_solution(training_time)
        
        self.logger.info(f"Training complete in {training_time:.2f} seconds")
        self.logger.info(f"Final loss: {solution.final_loss:.2e}")
        
        return solution
    
    def _create_solution(self, training_time: float) -> PINNSolution:
        """Create PINNSolution from trained model."""
        self.model.eval()
        
        domain = self.pde_config.domain if self.pde_config.domain else {}
        n_points = 10000
        spatial_dim = self.pde_config.input_dim
        is_time_dependent = self.pde_config.time_domain is not None
        
        x_test = self.collocation_generator.generate_collocation_points(
            n_points,
            spatial_dim=spatial_dim - (1 if is_time_dependent else 0),
            include_time=is_time_dependent
        )
        
        x_test_torch = torch.tensor(
            x_test, dtype=torch.float32, device=self._device
        )
        
        with torch.no_grad():
            u_pred = self.model(x_test_torch)
        
        final_loss = self.training_history["total_loss"][-1] if self.training_history["total_loss"] else 0.0
        final_pde_loss = self.training_history["pde_loss"][-1] if self.training_history["pde_loss"] else 0.0
        final_boundary_loss = self.training_history["boundary_loss"][-1] if self.training_history["boundary_loss"] else 0.0
        final_initial_loss = self.training_history["initial_loss"][-1] if self.training_history["initial_loss"] else 0.0
        final_data_loss = self.training_history["data_loss"][-1] if self.training_history["data_loss"] else 0.0
        
        converged = final_loss < self.pinn_config.early_stopping_min_delta * 10
        
        return PINNSolution(
            solution=u_pred.cpu().numpy(),
            coordinates=x_test,
            loss_history=self.training_history["total_loss"],
            pde_loss_history=self.training_history["pde_loss"],
            boundary_loss_history=self.training_history["boundary_loss"],
            initial_loss_history=self.training_history["initial_loss"],
            data_loss_history=self.training_history["data_loss"],
            final_loss=final_loss,
            final_pde_loss=final_pde_loss,
            final_boundary_loss=final_boundary_loss,
            final_initial_loss=final_initial_loss,
            final_data_loss=final_data_loss,
            converged=converged,
            training_epochs=self.epochs_trained,
            training_time=training_time,
            metadata={
                "pde_type": self.pde_config.pde_type.value,
                "network_type": self.pinn_config.network_type.value,
                "device": str(self._device),
                "parameters": self.model.count_parameters(),
            }
        )
    
    def _save_checkpoint(self, epoch: int):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'training_history': self.training_history,
            'best_loss': self.best_loss,
            'config': {
                'pinn_config': self.pinn_config.to_dict(),
                'pde_config': self.pde_config.to_dict(),
            }
        }
        
        checkpoint_dir = os.path.join(os.getcwd(), 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pt')
        
        try:
            torch.save(checkpoint, checkpoint_path)
            self.logger.debug(f"Checkpoint saved to {checkpoint_path}")
        except Exception as e:
            self.logger.warning(f"Failed to save checkpoint: {e}")
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Predict solution at given coordinates.
        
        Args:
            x: Coordinates array of shape [N, input_dim]
            
        Returns:
            Predicted solution array of shape [N, output_dim]
        """
        self.model.eval()
        
        x_torch = torch.tensor(x, dtype=torch.float32, device=self._device)
        
        with torch.no_grad():
            u_pred = self.model(x_torch)
        
        return u_pred.cpu().numpy()
    
    def compute_gradient(self, 
                         x: np.ndarray,
                         order: int = 1) -> np.ndarray:
        """
        Compute gradient of solution with respect to coordinates.
        
        Uses automatic differentiation.
        
        Args:
            x: Coordinates
            order: Derivative order (1 or 2)
            
        Returns:
            Gradient/Hessian array
        """
        self.model.eval()
        
        x_torch = torch.tensor(
            x, dtype=torch.float32, device=self._device, requires_grad=True
        )
        
        u_pred = self.model(x_torch)
        
        return self.model.compute_gradient(u_pred, x_torch, order).cpu().detach().numpy()
    
    def compute_pde_residual(self, x: np.ndarray) -> np.ndarray:
        """
        Compute PDE residual at given points.
        
        This measures how much the solution violates the PDE.
        
        Args:
            x: Coordinates
            
        Returns:
            PDE residual array
        """
        self.model.eval()
        
        x_torch = torch.tensor(
            x, dtype=torch.float32, device=self._device, requires_grad=True
        )
        
        u_pred = self.model(x_torch)
        
        residual = self.loss_calculator.physics_constraint.compute_pde_residual(
            u_pred, x_torch
        )
        
        return residual.cpu().detach().numpy()
    
    def get_model(self) -> nn.Module:
        """Get the underlying PyTorch model."""
        return self.model
    
    def get_training_history(self) -> Dict[str, List[float]]:
        """Get the training history."""
        return self.training_history.copy()
    
    def get_adaptive_weights(self) -> Dict[str, float]:
        """Get current adaptive loss weights."""
        return self.loss_calculator.get_current_weights()
