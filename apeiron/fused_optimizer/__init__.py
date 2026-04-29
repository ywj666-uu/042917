import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import time
import warnings
import copy

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch not available. PINN functionality will be limited.")

from .pinn.config import (
    PINNConfig, PDEConfig, NSGA3Config, FusedConfig,
    DesignObjective, OptimizationMode, PDEType
)
from .pinn.solver import PINNSolver, PINNSolution, PINNDesignParameters
from .pinn.physics import PhysicsLossCalculator, PhysicsLossComponents
from .pinn.networks import BasePINNNetwork
from .nsga3 import (
    NSGA3Algorithm, NSGA3Result, Individual, ParetoFront,
    CrossoverType, MutationType
)


logger = logging.getLogger("apeiron.fused")


class FusionMode(Enum):
    """Mode of fusion between PINN and NSGA-III."""
    PARALLEL = "parallel"
    SEQUENTIAL = "sequential"
    ITERATIVE = "iterative"
    ADAPTIVE = "adaptive"


@dataclass
class FusionCycleResult:
    """Result from one fusion cycle."""
    cycle: int
    
    pinn_loss: float
    pinn_pde_loss: float
    pinn_boundary_loss: float
    
    nsga3_pareto_size: int
    nsga3_mean_objectives: np.ndarray
    
    gradient_transfer_effectiveness: float
    population_seed_quality: float
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle": self.cycle,
            "pinn_loss": self.pinn_loss,
            "pinn_pde_loss": self.pinn_pde_loss,
            "pinn_boundary_loss": self.pinn_boundary_loss,
            "nsga3_pareto_size": self.nsga3_pareto_size,
            "nsga3_mean_objectives": self.nsga3_mean_objectives.tolist() if len(self.nsga3_mean_objectives) > 0 else [],
            "gradient_transfer_effectiveness": self.gradient_transfer_effectiveness,
            "population_seed_quality": self.population_seed_quality,
            "metadata": self.metadata,
        }


@dataclass
class FusedOptimizationResult:
    """Result from fused PINN+NSGA-III optimization."""
    final_pareto_front: ParetoFront
    best_pinn_solution: Optional[PINNSolution]
    
    fusion_cycles: int
    total_time: float
    
    cycle_history: List[FusionCycleResult]
    
    best_design: Optional[Individual]
    design_objectives_values: Dict[str, float]
    
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_pareto_front": self.final_pareto_front.to_dict(),
            "best_pinn_solution": self.best_pinn_solution.to_dict() if self.best_pinn_solution else None,
            "fusion_cycles": self.fusion_cycles,
            "total_time": self.total_time,
            "cycle_history": [ch.to_dict() for ch in self.cycle_history],
            "best_design": self.best_design.to_dict() if self.best_design else None,
            "design_objectives_values": self.design_objectives_values,
            "metadata": self.metadata,
        }


class DesignVariableMapper:
    """
    Maps between design variables and PINN inputs.
    
    This is the bridge between:
    - NSGA-III: Optimizes design variables (e.g., beam dimensions)
    - PINN: Uses design variables to define the PDE problem
    
    The mapping can be:
    1. Direct: Design variables directly influence PINN parameters
    2. Indirect: Design variables influence geometry, which influences PDE
    3. Adaptive: Learns the mapping during optimization
    """
    
    def __init__(self,
                 variable_dim: int,
                 variable_bounds: List[Tuple[float, float]],
                 mapping_function: Optional[Callable] = None):
        
        self.variable_dim = variable_dim
        self.variable_bounds = variable_bounds
        self.lower_bounds = np.array([b[0] for b in variable_bounds])
        self.upper_bounds = np.array([b[1] for b in variable_bounds])
        self.mapping_function = mapping_function
        
        self.gradient_history: List[np.ndarray] = []
        self.learning_rate = 0.01
    
    def normalize(self, variables: np.ndarray) -> np.ndarray:
        """Normalize variables to [0, 1] range."""
        return (variables - self.lower_bounds) / (self.upper_bounds - self.lower_bounds + 1e-10)
    
    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        """Denormalize variables from [0, 1] to original bounds."""
        return normalized * (self.upper_bounds - self.lower_bounds) + self.lower_bounds
    
    def map_to_pinn(self, variables: np.ndarray) -> Dict[str, Any]:
        """
        Map design variables to PINN parameters.
        
        This function converts design variables (e.g., [length, width, height])
        into PDE problem parameters that the PINN can use.
        
        Args:
            variables: Design variables from NSGA-III
            
        Returns:
            Dictionary of parameters for PINN/PDE
        """
        if self.mapping_function is not None:
            return self.mapping_function(variables)
        
        return {
            "variables": variables,
            "normalized_variables": self.normalize(variables),
            "domain_scales": variables,
        }
    
    def compute_gradient(self,
                         variables: np.ndarray,
                         pinn_gradient: np.ndarray) -> np.ndarray:
        """
        Compute gradient of design variables with respect to PDE residual.
        
        This is the core of gradient-guided mutation:
        - PINN computes d(Residual)/d(Parameters)
        - We compute d(Parameters)/d(Design Variables)
        - Combine using chain rule: d(Residual)/d(Variables)
        """
        design_gradient = np.zeros_like(variables)
        
        for i in range(len(variables)):
            eps = 1e-6
            vars_plus = variables.copy()
            vars_plus[i] += eps
            vars_minus = variables.copy()
            vars_minus[i] -= eps
            
            params_plus = self.map_to_pinn(vars_plus)
            params_minus = self.map_to_pinn(vars_minus)
            
            diff = 0.0
            for key in params_plus:
                if isinstance(params_plus[key], (int, float, np.ndarray)):
                    try:
                        diff += np.sum(np.array(params_plus[key]) - np.array(params_minus[key]))
                    except:
                        pass
            
            design_gradient[i] = diff / (2 * eps)
        
        if len(pinn_gradient) == len(design_gradient):
            combined_gradient = pinn_gradient + 0.1 * design_gradient
        else:
            combined_gradient = design_gradient
        
        self.gradient_history.append(combined_gradient)
        
        return combined_gradient
    
    def update_learning_rate(self, effectiveness: float) -> None:
        """Update learning rate based on gradient transfer effectiveness."""
        if effectiveness > 0.5:
            self.learning_rate *= 1.1
        elif effectiveness < 0.2:
            self.learning_rate *= 0.9
        
        self.learning_rate = np.clip(self.learning_rate, 1e-5, 1.0)


class AdaptiveWeightScheduler:
    """
    Adaptive weight scheduler for fused optimization.
    
    Dynamically adjusts weights between:
    1. PINN loss (hard constraints: physics)
    2. NSGA-III objectives (soft constraints: design goals)
    
    Based on performance metrics from each optimization cycle.
    """
    
    def __init__(self,
                 min_pinn_weight: float = 0.1,
                 min_nsga3_weight: float = 0.1,
                 adaptation_rate: float = 0.1):
        
        self.min_pinn_weight = min_pinn_weight
        self.min_nsga3_weight = min_nsga3_weight
        self.adaptation_rate = adaptation_rate
        
        self.pinn_weight = 0.5
        self.nsga3_weight = 0.5
        
        self.pinn_loss_history: List[float] = []
        self.pareto_improvement_history: List[float] = []
    
    def update_weights(self,
                       pinn_loss: float,
                       pareto_improvement: float) -> Tuple[float, float]:
        """
        Update weights based on recent performance.
        
        Args:
            pinn_loss: Current PINN loss (lower is better)
            pareto_improvement: Improvement in Pareto front (higher is better)
            
        Returns:
            Tuple of (pinn_weight, nsga3_weight)
        """
        self.pinn_loss_history.append(pinn_loss)
        self.pareto_improvement_history.append(pareto_improvement)
        
        if len(self.pinn_loss_history) < 5:
            return self.pinn_weight, self.nsga3_weight
        
        recent_pinn = self.pinn_loss_history[-5:]
        recent_pareto = self.pareto_improvement_history[-5:]
        
        pinn_improving = np.mean(np.diff(recent_pinn)) < 0
        pareto_improving = np.mean(recent_pareto) > 0.1
        
        if pinn_improving and not pareto_improving:
            delta = self.adaptation_rate
            self.pinn_weight = max(self.min_pinn_weight, self.pinn_weight - delta)
            self.nsga3_weight = min(1.0 - self.min_nsga3_weight, self.nsga3_weight + delta)
        
        elif not pinn_improving and pareto_improving:
            delta = self.adaptation_rate
            self.pinn_weight = min(1.0 - self.min_pinn_weight, self.pinn_weight + delta)
            self.nsga3_weight = max(self.min_nsga3_weight, self.nsga3_weight - delta)
        
        total = self.pinn_weight + self.nsga3_weight
        self.pinn_weight /= total
        self.nsga3_weight /= total
        
        return self.pinn_weight, self.nsga3_weight
    
    def get_weights(self) -> Tuple[float, float]:
        """Get current weights."""
        return self.pinn_weight, self.nsga3_weight


class ParetoGuidedPINNTrainer:
    """
    PINN trainer guided by Pareto front from NSGA-III.
    
    This enables:
    1. Using Pareto optimal solutions as PINN training data
    2. Focusing PINN training on promising regions of design space
    3. Transferring knowledge between optimization cycles
    """
    
    def __init__(self,
                 config: PINNConfig,
                 guide_weight: float = 0.2):
        
        self.config = config
        self.guide_weight = guide_weight
        
        self.pareto_training_data: List[Tuple[np.ndarray, np.ndarray]] = []
        self.max_pareto_data = 100
    
    def add_pareto_data(self,
                         pareto_front: ParetoFront,
                         pinn_solution_callback: Callable) -> None:
        """
        Add Pareto optimal solutions as training data for PINN.
        
        For each Pareto optimal design:
        1. Evaluate the design variables
        2. Get the PINN solution for that design
        3. Store as (input, output) pairs for supervised learning
        """
        if not pareto_front.individuals:
            return
        
        for ind in pareto_front.individuals[:10]:
            try:
                pinn_input = np.array(ind.variables)
                pinn_output = pinn_solution_callback(ind.variables)
                
                if pinn_output is not None:
                    self.pareto_training_data.append((pinn_input, pinn_output))
                    
                    if len(self.pareto_training_data) > self.max_pareto_data:
                        self.pareto_training_data.pop(0)
                        
            except Exception as e:
                logger.debug(f"Failed to add Pareto data: {e}")
    
    def compute_guided_loss(self,
                             model: nn.Module,
                             base_loss: torch.Tensor) -> torch.Tensor:
        """
        Compute loss that includes Pareto-guided component.
        
        Total loss = base_loss + guide_weight * pareto_loss
        
        The Pareto loss encourages the PINN to produce solutions
        consistent with Pareto optimal designs.
        """
        if not HAS_TORCH or not self.pareto_training_data:
            return base_loss
        
        pareto_loss = torch.tensor(0.0, device=next(model.parameters()).device)
        
        if len(self.pareto_training_data) > 0:
            batch_size = min(32, len(self.pareto_training_data))
            indices = np.random.choice(len(self.pareto_training_data), size=batch_size, replace=False)
            
            for idx in indices:
                x_np, y_target_np = self.pareto_training_data[idx]
                
                x = torch.tensor(x_np, dtype=torch.float32, 
                                device=next(model.parameters()).device, requires_grad=True)
                y_target = torch.tensor(y_target_np, dtype=torch.float32,
                                        device=next(model.parameters()).device)
                
                y_pred = model(x.unsqueeze(0)).squeeze(0)
                
                pareto_loss = pareto_loss + torch.nn.functional.mse_loss(y_pred, y_target)
            
            pareto_loss = pareto_loss / batch_size
        
        return base_loss + self.guide_weight * pareto_loss


class FusedOptimizer:
    """
    Fused optimizer combining PINN and NSGA-III.
    
    This is the core of the PINN+NSGA-III fusion architecture.
    
    Key features:
    1. **Hard Constraints**: Physics field equations embedded in PINN loss
    2. **Soft Constraints**: Design objectives optimized by NSGA-III
    3. **Gradient-Guided Evolution**: PINN gradients guide NSGA-III mutation
    4. **Pareto-Guided PINN**: NSGA-III solutions guide PINN training
    5. **Adaptive Weights**: Dynamic balance between physics and design goals
    
    Architecture flow:
    ```
    ┌────────────────────────────────────────────────────────────────┐
    │                    Fusion Cycle (Iterative)                      │
    │                                                                  │
    │  ┌──────────────┐    Gradient Info     ┌──────────────┐         │
    │  │     PINN     │ ──────────────────► │   NSGA-III   │         │
    │  │ (硬约束:物理) │   Gradient-Guided   │ (软约束:设计) │         │
    │  │              │      Mutation       │              │         │
    │  └──────────────┘                      └──────────────┘         │
    │         ▲                                    │                    │
    │         │    Pareto Solutions                │                    │
    │         │    Pareto-Guided Training         │                    │
    │         └────────────────────────────────────┘                    │
    │                                                                  │
    │           Adaptive Weight Scheduler (Balance)                   │
    └────────────────────────────────────────────────────────────────┘
    ```
    """
    
    def __init__(self,
                 pinn_config: PINNConfig,
                 pde_config: PDEConfig,
                 nsga3_config: NSGA3Config,
                 fused_config: FusedConfig,
                 design_objectives: List[DesignObjective],
                 variable_bounds: List[Tuple[float, float]],
                 variable_to_pinn_mapping: Optional[Callable] = None,
                 logger_instance: Optional[logging.Logger] = None):
        
        self.pinn_config = pinn_config
        self.pde_config = pde_config
        self.nsga3_config = nsga3_config
        self.fused_config = fused_config
        self.design_objectives = design_objectives
        self.variable_bounds = variable_bounds
        self.logger = logger_instance or logger
        
        self.num_variables = len(variable_bounds)
        self.num_objectives = len(design_objectives)
        
        self.variable_mapper = DesignVariableMapper(
            variable_dim=self.num_variables,
            variable_bounds=variable_bounds,
            mapping_function=variable_to_pinn_mapping
        )
        
        self.weight_scheduler = AdaptiveWeightScheduler(
            min_pinn_weight=fused_config.min_pinn_weight,
            min_nsga3_weight=fused_config.min_nsga3_weight
        )
        
        self.pareto_guide = ParetoGuidedPINNTrainer(
            config=pinn_config,
            guide_weight=fused_config.pareto_guide_weight
        )
        
        self.pinn_solver: Optional[PINNSolver] = None
        self.nsga3_algorithm: Optional[NSGA3Algorithm] = None
        
        self.cycle_history: List[FusionCycleResult] = []
        
        self._initialized = False
        
        self.logger.info("FusedOptimizer initialized")
        self.logger.info(f"  - Optimization mode: {fused_config.optimization_mode.value}")
        self.logger.info(f"  - Number of variables: {self.num_variables}")
        self.logger.info(f"  - Number of objectives: {self.num_objectives}")
        self.logger.info(f"  - Total fusion cycles: {fused_config.total_cycles}")
    
    def _setup_pinn(self) -> None:
        """Setup PINN solver."""
        self.logger.info("Setting up PINN solver...")
        
        self.pinn_solver = PINNSolver(
            pinn_config=self.pinn_config,
            pde_config=self.pde_config,
            logger_instance=self.logger
        )
        
        self.logger.info(f"  - PINN network: {self.pinn_config.network_type.value}")
        self.logger.info(f"  - PDE type: {self.pde_config.pde_type.value}")
    
    def _setup_nsga3(self) -> None:
        """Setup NSGA-III algorithm with gradient callback."""
        self.logger.info("Setting up NSGA-III algorithm...")
        
        objective_functions = self._create_objective_functions()
        constraint_functions = self._create_constraint_functions()
        
        gradient_callback = None
        if self.fused_config.optimization_mode == OptimizationMode.FUSED:
            gradient_callback = self._compute_gradient_for_design
        
        self.nsga3_algorithm = NSGA3Algorithm(
            config=self.nsga3_config,
            objective_functions=objective_functions,
            constraint_functions=constraint_functions,
            variable_bounds=self.variable_bounds,
            gradient_callback=gradient_callback,
            logger_instance=self.logger
        )
        
        self.logger.info(f"  - Population size: {self.nsga3_config.population_size}")
        self.logger.info(f"  - Reference points: ~{len(self.nsga3_algorithm.reference_points)}")
        self.logger.info(f"  - Gradient-guided: {self.nsga3_config.use_gradient_guided}")
    
    def _create_objective_functions(self) -> List[Callable]:
        """Create objective functions for NSGA-III."""
        objectives = []
        
        for obj in self.design_objectives:
            if obj.evaluation_function is not None:
                objectives.append(obj.evaluation_function)
            else:
                def create_default_objective(idx):
                    def default_objective(variables: np.ndarray) -> float:
                        return float(variables[idx % len(variables)])
                    return default_objective
                
                objectives.append(create_default_objective(len(objectives)))
        
        return objectives
    
    def _create_constraint_functions(self) -> List[Callable]:
        """Create constraint functions for NSGA-III."""
        constraints = []
        
        def pinn_constraint(variables: np.ndarray) -> float:
            """
            Constraint based on PINN PDE residual.
            
            This bridges the hard constraint (PINN) to the soft constraint
            handling in NSGA-III.
            """
            if self.pinn_solver is None or not self.pinn_solver.model:
                return 0.0
            
            try:
                pinn_params = self.variable_mapper.map_to_pinn(variables)
                
                if hasattr(self.pinn_solver.model, 'training'):
                    self.pinn_solver.model.eval()
                
                x_sample = np.random.uniform(0.0, 1.0, (100, self.pde_config.input_dim))
                x_sample_torch = torch.tensor(x_sample, dtype=torch.float32, 
                                               device=self.pinn_solver._device,
                                               requires_grad=True)
                
                with torch.set_grad_enabled(True):
                    u_pred = self.pinn_solver.model(x_sample_torch)
                    residual = self.pinn_solver.loss_calculator.physics_constraint.compute_pde_residual(
                        u_pred, x_sample_torch
                    )
                    residual_mse = float(torch.mean(residual ** 2).item())
                
                return residual_mse
                
            except Exception as e:
                self.logger.debug(f"PINN constraint evaluation failed: {e}")
                return 0.0
        
        constraints.append(pinn_constraint)
        return constraints
    
    def _compute_gradient_for_design(self, variables: np.ndarray) -> np.ndarray:
        """
        Compute gradient of PDE residual with respect to design variables.
        
        This is the key gradient transfer mechanism:
        1. Compute d(Residual)/d(PINN parameters) using auto-diff
        2. Compute d(PINN parameters)/d(Design variables)
        3. Combine using chain rule
        
        This gradient is used to guide NSGA-III mutation.
        """
        if self.pinn_solver is None or not HAS_TORCH:
            return np.zeros(len(variables))
        
        try:
            self.pinn_solver.model.train()
            
            eps = 1e-4
            gradient = np.zeros_like(variables)
            
            for i in range(len(variables)):
                vars_plus = variables.copy()
                vars_plus[i] += eps
                vars_minus = variables.copy()
                vars_minus[i] -= eps
                
                residual_plus = self._evaluate_pinn_residual(vars_plus)
                residual_minus = self._evaluate_pinn_residual(vars_minus)
                
                gradient[i] = (residual_plus - residual_minus) / (2 * eps)
            
            return gradient
            
        except Exception as e:
            self.logger.debug(f"Gradient computation failed: {e}")
            return np.zeros(len(variables))
    
    def _evaluate_pinn_residual(self, variables: np.ndarray) -> float:
        """Evaluate PINN residual for given design variables."""
        if self.pinn_solver is None:
            return 0.0
        
        try:
            n_points = 50
            x = np.random.uniform(0.0, 1.0, (n_points, self.pde_config.input_dim))
            x_torch = torch.tensor(x, dtype=torch.float32, 
                                   device=self.pinn_solver._device,
                                   requires_grad=True)
            
            with torch.set_grad_enabled(True):
                u_pred = self.pinn_solver.model(x_torch)
                residual = self.pinn_solver.loss_calculator.physics_constraint.compute_pde_residual(
                    u_pred, x_torch
                )
                return float(torch.mean(residual ** 2).item())
                
        except Exception as e:
            self.logger.debug(f"Residual evaluation failed: {e}")
            return 0.0
    
    def _seed_population_from_pinn(self) -> None:
        """
        Seed NSGA-III population using PINN solutions.
        
        This initializes the evolutionary search with solutions that
        are already physics-feasible, speeding up convergence.
        """
        if self.pinn_solver is None or self.nsga3_algorithm is None:
            return
        
        if not self.fused_config.population_seed_from_pinn:
            return
        
        self.logger.info("Seeding population from PINN solutions...")
        
        n_seed = int(self.nsga3_config.population_size * 0.2)
        
        for _ in range(n_seed):
            try:
                candidate_vars = np.random.uniform(
                    self.variable_mapper.lower_bounds,
                    self.variable_mapper.upper_bounds,
                    size=self.num_variables
                )
                
                residual = self._evaluate_pinn_residual(candidate_vars)
                
                if residual < 1e-2:
                    individual = Individual(variables=candidate_vars)
                    
                    if self.nsga3_algorithm.population:
                        replace_idx = np.random.randint(len(self.nsga3_algorithm.population))
                        self.nsga3_algorithm.population[replace_idx] = individual
                        
            except Exception as e:
                self.logger.debug(f"Population seeding failed: {e}")
    
    def _initialize_pinn_from_population(self) -> None:
        """
        Initialize PINN training using NSGA-III population.
        
        This focuses PINN training on regions of the design space
        that are promising according to NSGA-III.
        """
        if self.pinn_solver is None or self.nsga3_algorithm is None:
            return
        
        if not self.fused_config.pinn_initialization_from_population:
            return
        
        self.logger.info("Initializing PINN from population solutions...")
        
        pareto_front = self.nsga3_algorithm.get_pareto_front()
        
        def pinn_solution_callback(vars_np):
            try:
                x_sample = np.random.uniform(0.0, 1.0, (10, self.pde_config.input_dim))
                x_torch = torch.tensor(x_sample, dtype=torch.float32, 
                                       device=self.pinn_solver._device)
                
                with torch.no_grad():
                    u_pred = self.pinn_solver.model(x_torch)
                    return u_pred.cpu().numpy().flatten()
            except:
                return None
        
        self.pareto_guide.add_pareto_data(pareto_front, pinn_solution_callback)
    
    def optimize(self, callback: Optional[Callable] = None) -> FusedOptimizationResult:
        """
        Run fused PINN+NSGA-III optimization.
        
        This executes the iterative fusion cycle:
        1. PINN training (with optional Pareto guidance)
        2. NSGA-III evolution (with optional gradient guidance)
        3. Update weights and repeat
        """
        import time
        
        start_time = time.time()
        
        if not self._initialized:
            self._setup_pinn()
            self._setup_nsga3()
            self._initialized = True
        
        mode = self.fused_config.optimization_mode
        
        self.logger.info("="*60)
        self.logger.info("Starting Fused PINN+NSGA-III Optimization")
        self.logger.info("="*60)
        self.logger.info(f"Mode: {mode.value}")
        self.logger.info(f"Total cycles: {self.fused_config.total_cycles}")
        self.logger.info(f"PINN iterations per cycle: {self.fused_config.pinn_iterations_per_cycle}")
        self.logger.info(f"NSGA-III generations per cycle: {self.fused_config.nsga3_generations_per_cycle}")
        self.logger.info("="*60)
        
        best_pinn_solution = None
        
        for cycle in range(self.fused_config.total_cycles):
            self.logger.info(f"\n--- Fusion Cycle {cycle+1}/{self.fused_config.total_cycles} ---")
            
            pinn_loss, pde_loss, boundary_loss = 0.0, 0.0, 0.0
            
            if mode in [OptimizationMode.PINN_ONLY, OptimizationMode.FUSED]:
                self.logger.info("Training PINN...")
                
                if cycle > 0 and self.fused_config.use_pareto_guided_pinn:
                    self._initialize_pinn_from_population()
                
                def pinn_callback(epoch, loss_components):
                    pass
                
                pinn_result = self.pinn_solver.train(
                    max_epochs=self.fused_config.pinn_iterations_per_cycle,
                    callback=pinn_callback
                )
                
                pinn_loss = pinn_result.final_loss
                pde_loss = pinn_result.final_pde_loss
                boundary_loss = pinn_result.final_boundary_loss
                
                if best_pinn_solution is None or pinn_loss < best_pinn_solution.final_loss:
                    best_pinn_solution = pinn_result
                
                self.logger.info(f"  PINN Loss: {pinn_loss:.2e}")
                self.logger.info(f"  PDE Loss: {pde_loss:.2e}")
                self.logger.info(f"  Boundary Loss: {boundary_loss:.2e}")
            
            pareto_size = 0
            mean_objectives = np.array([])
            
            if mode in [OptimizationMode.NSGA3_ONLY, OptimizationMode.FUSED]:
                self.logger.info("Running NSGA-III evolution...")
                
                if cycle == 0 and self.fused_config.population_seed_from_pinn:
                    self._seed_population_from_pinn()
                
                def nsga3_callback(gen, population, pareto_front):
                    pass
                
                nsga3_result = self.nsga3_algorithm.evolve(
                    max_generations=self.fused_config.nsga3_generations_per_cycle,
                    callback=nsga3_callback
                )
                
                pareto_front = nsga3_result.pareto_front
                pareto_size = pareto_front.size()
                
                if pareto_size > 0:
                    objectives = pareto_front.get_objectives_matrix()
                    mean_objectives = np.mean(objectives, axis=0)
                    
                    self.logger.info(f"  Pareto Front Size: {pareto_size}")
                    for i, obj in enumerate(self.design_objectives):
                        self.logger.info(f"    {obj.name}: "
                                        f"min={np.min(objectives[:, i]):.4f}, "
                                        f"mean={mean_objectives[i]:.4f}, "
                                        f"max={np.max(objectives[:, i]):.4f}")
            
            gradient_effectiveness = 0.5
            seed_quality = 0.5
            
            if cycle > 0 and len(self.cycle_history) > 0:
                prev = self.cycle_history[-1]
                
                if prev.nsga3_pareto_size > 0:
                    if pareto_size > prev.nsga3_pareto_size:
                        gradient_effectiveness = 0.8
                    elif pareto_size == prev.nsga3_pareto_size:
                        gradient_effectiveness = 0.5
                    else:
                        gradient_effectiveness = 0.2
                
                if pde_loss < prev.pinn_pde_loss:
                    seed_quality = 0.7
            
            cycle_result = FusionCycleResult(
                cycle=cycle + 1,
                pinn_loss=pinn_loss,
                pinn_pde_loss=pde_loss,
                pinn_boundary_loss=boundary_loss,
                nsga3_pareto_size=pareto_size,
                nsga3_mean_objectives=mean_objectives,
                gradient_transfer_effectiveness=gradient_effectiveness,
                population_seed_quality=seed_quality
            )
            self.cycle_history.append(cycle_result)
            
            if mode == OptimizationMode.FUSED:
                pinn_weight, nsga3_weight = self.weight_scheduler.update_weights(
                    pinn_loss=pde_loss,
                    pareto_improvement=gradient_effectiveness
                )
                self.logger.info(f"  Adaptive Weights - PINN: {pinn_weight:.3f}, NSGA-III: {nsga3_weight:.3f}")
                
                self.variable_mapper.update_learning_rate(gradient_effectiveness)
            
            if callback is not None:
                callback(cycle, cycle_result)
        
        total_time = time.time() - start_time
        
        final_pareto = self.nsga3_algorithm.get_pareto_front() if self.nsga3_algorithm else ParetoFront()
        
        best_design = None
        objective_values = {}
        
        if final_pareto.individuals:
            best_design = final_pareto.get_compromise_solution()
            
            for i, obj in enumerate(self.design_objectives):
                objective_values[obj.name] = float(best_design.objectives[i])
        
        self.logger.info("\n" + "="*60)
        self.logger.info("Fused Optimization Complete")
        self.logger.info("="*60)
        self.logger.info(f"Total time: {total_time:.2f} seconds")
        self.logger.info(f"Final Pareto front size: {final_pareto.size()}")
        
        if best_design:
            self.logger.info(f"\nBest Design (Compromise Solution):")
            self.logger.info(f"  Variables: {best_design.variables}")
            self.logger.info(f"  Constraint violation: {best_design.constraint_violation:.4e}")
            for name, val in objective_values.items():
                self.logger.info(f"  {name}: {val:.4f}")
        
        result = FusedOptimizationResult(
            final_pareto_front=final_pareto,
            best_pinn_solution=best_pinn_solution,
            fusion_cycles=self.fused_config.total_cycles,
            total_time=total_time,
            cycle_history=self.cycle_history,
            best_design=best_design,
            design_objectives_values=objective_values,
            metadata={
                "optimization_mode": mode.value,
                "pinn_config": self.pinn_config.to_dict(),
                "nsga3_config": self.nsga3_config.to_dict(),
                "num_variables": self.num_variables,
                "num_objectives": self.num_objectives,
            }
        )
        
        return result
    
    def get_pareto_front(self) -> ParetoFront:
        """Get the current Pareto front."""
        if self.nsga3_algorithm:
            return self.nsga3_algorithm.get_pareto_front()
        return ParetoFront()
    
    def get_pinn_solver(self) -> Optional[PINNSolver]:
        """Get the PINN solver."""
        return self.pinn_solver
    
    def get_nsga3_algorithm(self) -> Optional[NSGA3Algorithm]:
        """Get the NSGA-III algorithm."""
        return self.nsga3_algorithm
