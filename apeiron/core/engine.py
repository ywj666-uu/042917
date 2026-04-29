import logging
from typing import Any, Dict, Optional, TypeVar, Generic, List, Callable, Union, Tuple
from dataclasses import dataclass, field
import inspect
import time
import numpy as np
import warnings

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .config import Configuration
from ..feature_distillation.distiller import FeatureDistiller
from ..topology.generator import TopologyGenerator
from ..quantum_optimizer.optimizer import QuantumOptimizer
from ..latent_space.explorer import LatentSpaceExplorer
from ..code_generation.generator import CodeGenerator
from ..physics_constraints.constraints import PhysicsConstraintEngine
from ..rl_optimizer.engine import RLOptimizationEngine, ActiveSolver, RLSolution, TrainingStats
from ..rl_optimizer.config import RLOptimizerConfig
from ..pluggable_constraints.interfaces import (
    ConstraintInterface,
    ConstraintResult,
    ConstraintMetadata,
    ConstraintRegistry,
    ConstraintCategory,
    register_constraint
)
from ..pluggable_constraints.field_equations import FieldEquation, FieldEquationRegistry
from ..pluggable_constraints.simulation_data import SimulationDataInterface, SimulationDataRegistry
from ..utils.helpers import setup_logger, Timer

try:
    from ..pinn.config import (
        PINNConfig, PDEConfig, DesignObjective, OptimizationMode, PDEType,
        BoundaryConditionType, BoundaryConditionConfig
    )
    from ..pinn.solver import PINNSolver, PINNSolution
    from ..nsga3 import NSGA3Algorithm, NSGA3Result, ParetoFront, Individual
    from ..fused_optimizer import FusedOptimizer, FusedOptimizationResult, FusionCycleResult
    HAS_PINN_NSGA3 = True
except ImportError as e:
    HAS_PINN_NSGA3 = False
    warnings.warn(f"PINN/NSGA-III modules not fully available: {e}")

try:
    from ..digital_twin import (
        DigitalTwinManager,
        DigitalTwinConfig,
        TwinState,
        SensorReading,
        DataQuality,
        SensorType,
        MQTTDataAdapter,
        WebSocketDataAdapter,
        CSVFileAdapter,
        MockSensorAdapter,
    )
    HAS_DIGITAL_TWIN = True
except ImportError as e:
    HAS_DIGITAL_TWIN = False
    warnings.warn(f"Digital Twin module not fully available: {e}")

try:
    from ..causal_reasoning import (
        CausalReasoningEngine,
        CausalReasoningConfig,
        CausalIntervention,
        InterventionType,
        OptimizationState,
        GeneratedConstraint,
        RewrittenObjective,
        CausalGraph,
        DesignPhase,
    )
    HAS_CAUSAL_REASONING = True
except ImportError as e:
    HAS_CAUSAL_REASONING = False
    warnings.warn(f"Causal Reasoning module not fully available: {e}")

try:
    from ..quantum_layer import (
        QuantumAccelerator,
        QuantumAccelerationConfig,
        QuantumBackend,
        QuantumAlgorithmType,
        OffloadStrategy,
        QuantumResult,
        QuantumTask,
    )
    HAS_QUANTUM_LAYER = True
except ImportError as e:
    HAS_QUANTUM_LAYER = False
    warnings.warn(f"Quantum Layer module not fully available: {e}")


T = TypeVar('T')


@dataclass
class ExecutionResult:
    success: bool
    generated_code: Optional[str] = None
    latent_representation: Optional[Any] = None
    network_architecture: Optional[Any] = None
    optimization_history: Optional[List[Dict[str, Any]]] = None
    physics_validation: Optional[Dict[str, Any]] = None
    rl_solution: Optional[RLSolution] = None
    training_stats: Optional[TrainingStats] = None
    
    pinn_solution: Optional[Any] = None
    nsga3_result: Optional[Any] = None
    fused_result: Optional[Any] = None
    pareto_front: Optional[Any] = None
    best_design: Optional[Any] = None
    
    digital_twin_state: Optional[Any] = None
    causal_interventions: Optional[List[Any]] = None
    quantum_results: Optional[List[Any]] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None


class ApeironEngine:
    def __init__(self, config: Optional[Configuration] = None, logger: Optional[logging.Logger] = None):
        self.config = config if config else Configuration()
        self.logger = logger if logger else setup_logger(self.config.log_level)
        
        self._validate_config()
        self._initialize_components()
        
        self.logger.info(f"Apeiron Engine v{self._get_version()} initialized")
        self.logger.info(f"Configuration: {self.config.to_dict()}")
    
    def _get_version(self) -> str:
        try:
            from .. import __version__
            return __version__
        except ImportError:
            return "unknown"
    
    def _validate_config(self) -> None:
        try:
            self.config.validate()
        except ValueError as e:
            self.logger.error(f"Configuration validation failed: {e}")
            raise
    
    def _initialize_components(self) -> None:
        self.feature_distiller = FeatureDistiller(self.config.feature_distillation, self.logger)
        self.topology_generator = TopologyGenerator(self.config.topology, self.logger)
        self.quantum_optimizer = QuantumOptimizer(self.config.quantum_optimizer, self.logger)
        self.latent_space_explorer = LatentSpaceExplorer(self.config.latent_space, self.logger)
        self.code_generator = CodeGenerator(self.config.code_generation, self.logger)
        self.physics_engine = PhysicsConstraintEngine(self.config.physics, self.logger)
        
        self.rl_engine = RLOptimizationEngine(
            config=self.config.rl_optimizer,
            logger=self.logger
        )
        self.active_solver = ActiveSolver(
            config=self.config.rl_optimizer,
            logger=self.logger
        )
        
        self.pinn_solver: Optional[Any] = None
        self.nsga3_algorithm: Optional[Any] = None
        self.fused_optimizer: Optional[Any] = None
        
        self._pinn_problem_config: Optional[Dict[str, Any]] = None
        
        self.digital_twin_manager: Optional[Any] = None
        self.causal_reasoning_engine: Optional[Any] = None
        self.quantum_accelerator: Optional[Any] = None
        
        if HAS_PINN_NSGA3:
            self.logger.info("PINN+NSGA-III modules available")
        else:
            self.logger.warning("PINN+NSGA-III modules not fully available")
        
        if HAS_DIGITAL_TWIN:
            self.digital_twin_manager = DigitalTwinManager(
                config=self.config.digital_twin,
                logger=self.logger
            )
            self.logger.info("Digital Twin module available")
        else:
            self.logger.warning("Digital Twin module not fully available")
        
        if HAS_CAUSAL_REASONING:
            self.causal_reasoning_engine = CausalReasoningEngine(
                config=self.config.causal_reasoning,
                logger=self.logger
            )
            self.logger.info("Causal Reasoning module available")
        else:
            self.logger.warning("Causal Reasoning module not fully available")
        
        if HAS_QUANTUM_LAYER:
            self.quantum_accelerator = QuantumAccelerator(
                config=self.config.quantum_acceleration,
                logger=self.logger
            )
            self.logger.info("Quantum Acceleration module available")
        else:
            self.logger.warning("Quantum Acceleration module not fully available")
        
        self.logger.info("All components initialized successfully")
    
    def process(self, input_data: Any, 
                task_type: str = "code_generation",
                constraints: Optional[List[Callable]] = None,
                custom_optimizer: Optional[Callable] = None) -> ExecutionResult:
        """
        Main processing pipeline for Apeiron system.
        
        Args:
            input_data: Input data to process (can be text, images, tensors, etc.)
            task_type: Type of task to perform
            constraints: Optional list of constraint functions
            custom_optimizer: Optional custom optimization function
        
        Returns:
            ExecutionResult containing all intermediate and final results
        """
        start_time = time.time()
        metadata = {
            "task_type": task_type,
            "start_time": start_time,
            "input_type": type(input_data).__name__
        }
        
        try:
            self.logger.info(f"Starting processing pipeline for task: {task_type}")
            
            latent_features = self._extract_features(input_data)
            metadata["feature_extraction_time"] = time.time() - start_time
            self.logger.info(f"Feature extraction completed in {metadata['feature_extraction_time']:.4f}s")
            
            adaptive_architecture = self._generate_topology(latent_features, task_type)
            metadata["topology_generation_time"] = time.time() - start_time - metadata["feature_extraction_time"]
            self.logger.info(f"Topology generation completed in {metadata['topology_generation_time']:.4f}s")
            
            optimized_params = self._optimize_parameters(
                latent_features, 
                adaptive_architecture, 
                custom_optimizer
            )
            metadata["optimization_time"] = time.time() - start_time - metadata["feature_extraction_time"] - metadata["topology_generation_time"]
            self.logger.info(f"Quantum optimization completed in {metadata['optimization_time']:.4f}s")
            
            explored_latent = self._explore_latent_space(
                latent_features, 
                optimized_params,
                task_type
            )
            metadata["latent_exploration_time"] = time.time() - start_time - sum([
                metadata["feature_extraction_time"],
                metadata["topology_generation_time"],
                metadata["optimization_time"]
            ])
            self.logger.info(f"Latent space exploration completed in {metadata['latent_exploration_time']:.4f}s")
            
            generated_output = self._generate_output(
                explored_latent,
                task_type,
                constraints
            )
            metadata["generation_time"] = time.time() - start_time - sum([
                metadata["feature_extraction_time"],
                metadata["topology_generation_time"],
                metadata["optimization_time"],
                metadata["latent_exploration_time"]
            ])
            
            physics_validation = None
            if task_type in ["structural_design", "drug_design", "physics_constrained"]:
                physics_validation = self._validate_physics(generated_output, constraints)
                metadata["physics_validation_time"] = time.time() - start_time
                self.logger.info(f"Physics validation completed")
            
            metadata["total_time"] = time.time() - start_time
            self.logger.info(f"Processing completed in {metadata['total_time']:.4f}s")
            
            return ExecutionResult(
                success=True,
                generated_code=generated_output if task_type == "code_generation" else None,
                latent_representation=explored_latent,
                network_architecture=adaptive_architecture,
                optimization_history=optimized_params.get("history", []),
                physics_validation=physics_validation,
                metadata=metadata
            )
            
        except Exception as e:
            self.logger.error(f"Processing failed: {e}", exc_info=True)
            metadata["total_time"] = time.time() - start_time
            return ExecutionResult(
                success=False,
                error_message=str(e),
                metadata=metadata
            )
    
    def _extract_features(self, input_data: Any) -> Any:
        self.logger.debug("Starting feature distillation...")
        return self.feature_distiller.distill(input_data)
    
    def _generate_topology(self, latent_features: Any, task_type: str) -> Any:
        self.logger.debug("Starting dynamic topology generation...")
        return self.topology_generator.generate(latent_features, task_type)
    
    def _optimize_parameters(self, latent_features: Any, 
                            architecture: Any, 
                            custom_optimizer: Optional[Callable]) -> Dict[str, Any]:
        self.logger.debug("Starting quantum-inspired optimization...")
        return self.quantum_optimizer.optimize(latent_features, architecture, custom_optimizer)
    
    def _explore_latent_space(self, latent_features: Any, 
                              optimized_params: Dict[str, Any],
                              task_type: str) -> Any:
        self.logger.debug("Starting latent space exploration...")
        return self.latent_space_explorer.explore(latent_features, optimized_params, task_type)
    
    def _generate_output(self, explored_latent: Any, 
                        task_type: str,
                        constraints: Optional[List[Callable]]) -> Any:
        self.logger.debug(f"Generating output for task: {task_type}...")
        return self.code_generator.generate(explored_latent, task_type, constraints)
    
    def _validate_physics(self, output: Any, 
                         constraints: Optional[List[Callable]]) -> Dict[str, Any]:
        self.logger.debug("Validating physics constraints...")
        return self.physics_engine.validate(output, constraints)
    
    def adaptive_refine(self, result: ExecutionResult, 
                       feedback: Dict[str, Any],
                       iterations: int = 3) -> ExecutionResult:
        """
        Adaptively refine results based on feedback.
        
        Args:
            result: Previous execution result
            feedback: Feedback dictionary with improvement suggestions
            iterations: Number of refinement iterations
        
        Returns:
            Refined ExecutionResult
        """
        self.logger.info(f"Starting adaptive refinement with {iterations} iterations")
        
        current_result = result
        for i in range(iterations):
            self.logger.info(f"Refinement iteration {i+1}/{iterations}")
            
            if current_result.latent_representation is not None:
                refined_latent = self.latent_space_explorer.refine(
                    current_result.latent_representation,
                    feedback
                )
                
                refined_output = self.code_generator.generate(
                    refined_latent,
                    current_result.metadata.get("task_type", "code_generation")
                )
                
                if current_result.physics_validation is not None:
                    refined_physics = self.physics_engine.validate(refined_output)
                    current_result.physics_validation = refined_physics
                
                current_result.generated_code = refined_output
                current_result.latent_representation = refined_latent
                current_result.metadata[f"refinement_iteration_{i+1}"] = {
                    "timestamp": time.time()
                }
                
                if current_result.physics_validation and current_result.physics_validation.get("valid", False):
                    self.logger.info(f"Physics constraints satisfied at iteration {i+1}")
                    break
        
        current_result.metadata["refinement_iterations"] = iterations
        self.logger.info("Adaptive refinement completed")
        return current_result
    
    def get_component_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all system components."""
        return {
            "feature_distiller": {
                "status": "ready",
                "config": self.config.feature_distillation.to_dict() if hasattr(self.config.feature_distillation, 'to_dict') else self.config.feature_distillation
            },
            "topology_generator": {
                "status": "ready",
                "config": self.config.topology.to_dict() if hasattr(self.config.topology, 'to_dict') else self.config.topology
            },
            "quantum_optimizer": {
                "status": "ready",
                "config": self.config.quantum_optimizer.to_dict() if hasattr(self.config.quantum_optimizer, 'to_dict') else self.config.quantum_optimizer
            },
            "latent_space_explorer": {
                "status": "ready",
                "config": self.config.latent_space.to_dict() if hasattr(self.config.latent_space, 'to_dict') else self.config.latent_space
            },
            "code_generator": {
                "status": "ready",
                "config": self.config.code_generation.to_dict() if hasattr(self.config.code_generation, 'to_dict') else self.config.code_generation
            },
            "physics_engine": {
                "status": "ready",
                "config": self.config.physics.to_dict() if hasattr(self.config.physics, 'to_dict') else self.config.physics
            },
            "rl_engine": {
                "status": "ready",
                "config": self.config.rl_optimizer.to_dict()
            },
            "active_solver": {
                "status": "ready",
                "available_constraints": self.list_available_constraints()
            }
        }
    
    def list_available_constraints(self) -> List[str]:
        """List all available constraints in the registry."""
        return ConstraintRegistry.list_all()
    
    def list_available_field_equations(self) -> List[str]:
        """List all available field equations."""
        return FieldEquationRegistry.list_all() if hasattr(FieldEquationRegistry, 'list_all') else []
    
    def list_available_simulation_interfaces(self) -> List[str]:
        """List all available simulation data interfaces."""
        return SimulationDataRegistry.list_all() if hasattr(SimulationDataRegistry, 'list_all') else []
    
    def get_constraint_info(self, name: str) -> Optional[ConstraintMetadata]:
        """Get metadata for a specific constraint."""
        try:
            constraint = ConstraintRegistry.get(name)
            return constraint.metadata
        except ValueError:
            return None
    
    def add_constraint_to_solver(self, 
                                  constraint: Union[str, ConstraintInterface],
                                  params: Optional[Dict[str, Any]] = None) -> None:
        """
        Add a constraint to the active solver.
        
        Args:
            constraint: Either a constraint name (string) or ConstraintInterface instance
            params: Optional parameters for initialization
        """
        self.active_solver.add_constraint(constraint, params)
        self.logger.info(f"Added constraint to active solver: {constraint if isinstance(constraint, str) else constraint.name}")
    
    def add_field_equation_to_solver(self,
                                      equation_name: str,
                                      params: Optional[Dict[str, Any]] = None) -> None:
        """
        Add a field equation constraint to the active solver.
        
        Args:
            equation_name: Name of the field equation
            params: Optional parameters
        """
        self.active_solver.add_field_equation(equation_name, params)
        self.logger.info(f"Added field equation to active solver: {equation_name}")
    
    def add_simulation_data_to_solver(self,
                                         data_interface: Union[str, ConstraintInterface],
                                         filepath: Optional[str] = None,
                                         params: Optional[Dict[str, Any]] = None) -> None:
        """
        Add simulation data constraint to the active solver.
        
        Args:
            data_interface: Either an interface name or ConstraintInterface instance
            filepath: Optional path to data file
            params: Optional parameters
        """
        self.active_solver.add_simulation_data(data_interface, filepath, params)
        self.logger.info(f"Added simulation data to active solver: {data_interface if isinstance(data_interface, str) else data_interface.name}")
    
    def setup_active_solver(self,
                           initial_state_generator: Optional[Callable[[], np.ndarray]] = None,
                           state_to_params: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
                           params_to_state: Optional[Callable[[Dict[str, Any]], np.ndarray]] = None) -> None:
        """Set up the active solver before solving."""
        self.active_solver.setup(
            initial_state_generator=initial_state_generator,
            state_to_params=state_to_params,
            params_to_state=params_to_state
        )
        self.logger.info("Active solver setup complete")
    
    def solve_constraints(self,
                            max_episodes: int = 1000,
                            max_attempts: int = 3,
                            auto_setup: bool = True) -> Optional[RLSolution]:
        """
        Actively search for valid parameter combinations that satisfy all constraints.
        
        This transforms the system from "passive validation" to "active solving".
        
        Args:
            max_episodes: Maximum episodes per training attempt
            max_attempts: Number of training attempts
            auto_setup: Whether to automatically set up if not already done
            
        Returns:
            Best valid solution found, or None
        """
        self.logger.info(f"Starting active constraint solving (from passive -> active)")
        
        solution = self.active_solver.solve(
            max_episodes=max_episodes,
            max_attempts=max_attempts,
            auto_setup=auto_setup
        )
        
        if solution:
            self.logger.info(f"Active solving completed. Best solution score: {solution.total_score:.4f}")
        else:
            self.logger.warning("No valid solution found after active solving")
            
        return solution
    
    def process_with_active_solving(self,
                                    input_data: Any,
                                    task_type: str = "structural_design",
                                    constraint_names: Optional[List[str]] = None,
                                    max_episodes: int = 500,
                                    max_attempts: int = 3) -> ExecutionResult:
        """
        Process input data with active constraint solving enabled.
        
        This combines the standard processing pipeline with active RL-based
        constraint satisfaction for physics-constrained tasks.
        
        Args:
            input_data: Input data to process
            task_type: Type of task (e.g., structural_design, drug_design)
            constraint_names: List of constraint names to use
            max_episodes: Maximum episodes for RL training
            max_attempts: Number of training attempts
            
        Returns:
            ExecutionResult containing all intermediate and final results
        """
        start_time = time.time()
        metadata = {
            "task_type": task_type,
            "start_time": start_time,
            "input_type": type(input_data).__name__,
            "mode": "active_solving"
        }
        
        try:
            self.logger.info(f"Starting active solving pipeline for task: {task_type}")
            
            latent_features = self._extract_features(input_data)
            metadata["feature_extraction_time"] = time.time() - start_time
            
            adaptive_architecture = self._generate_topology(latent_features, task_type)
            metadata["topology_generation_time"] = time.time() - start_time - metadata["feature_extraction_time"]
            
            if constraint_names:
                for name in constraint_names:
                    self.add_constraint_to_solver(name)
            
            state_to_params = lambda state: {
                "values": state,
                "observation": state,
                "latent_features": latent_features
            }
            
            self.setup_active_solver(state_to_params=state_to_params)
            
            solution = self.solve_constraints(
                max_episodes=max_episodes,
                max_attempts=max_attempts
            )
            
            metadata["active_solving_time"] = time.time() - start_time - sum([
                metadata.get("feature_extraction_time", 0),
                metadata.get("topology_generation_time", 0)
            ])
            
            generated_output = None
            if solution:
                explored_latent = self._explore_latent_space(
                    latent_features,
                    {"best_params": solution.parameters},
                    task_type
                )
                generated_output = self._generate_output(explored_latent, task_type, None)
            
            physics_validation = None
            if generated_output and task_type in ["structural_design", "drug_design", "physics_constrained"]:
                physics_validation = self._validate_physics(generated_output, None)
            
            metadata["total_time"] = time.time() - start_time
            
            return ExecutionResult(
                success=solution is not None,
                generated_code=generated_output if task_type == "code_generation" else None,
                latent_representation=latent_features,
                network_architecture=adaptive_architecture,
                optimization_history=self.rl_engine.training_history if hasattr(self.rl_engine, 'training_history') else [],
                physics_validation=physics_validation,
                rl_solution=solution,
                training_stats=self.rl_engine.get_training_stats() if hasattr(self.rl_engine, 'get_training_stats') else None,
                metadata=metadata
            )
            
        except Exception as e:
            self.logger.error(f"Active solving pipeline failed: {e}", exc_info=True)
            metadata["total_time"] = time.time() - start_time
            return ExecutionResult(
                success=False,
                error_message=str(e),
                metadata=metadata
            )
    
    def evaluate_parameters(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a set of parameters against all constraints in the active solver.
        
        Args:
            parameters: Parameters to evaluate
            
        Returns:
            Evaluation results with validity and scores
        """
        return self.active_solver.evaluate(parameters)
    
    def get_best_solution(self) -> Optional[RLSolution]:
        """Get the best solution found by the active solver."""
        return self.active_solver.get_best_solution()
    
    def get_training_statistics(self) -> Dict[str, Any]:
        """Get detailed training statistics from the RL engine."""
        return self.active_solver.get_training_stats()
    
    def setup_pinn_problem(self,
                           pde_type: str = "poisson",
                           input_dim: int = 2,
                           output_dim: int = 1,
                           domain: Optional[Dict[str, Tuple[float, float]]] = None,
                           boundary_conditions: Optional[List[Dict[str, Any]]] = None,
                           parameters: Optional[Dict[str, float]] = None,
                           source_terms: Optional[Dict[str, Any]] = None) -> bool:
        """
        Setup a PINN problem with physics constraints as HARD constraints.
        
        This defines the PDE problem that the neural network must satisfy
        as hard constraints embedded in the loss function.
        
        Args:
            pde_type: Type of PDE (poisson, heat, wave, maxwell, navier_stokes, linear_elasticity)
            input_dim: Input dimension (spatial + time)
            output_dim: Output dimension (field variables)
            domain: Domain bounds for each dimension
            boundary_conditions: List of boundary conditions
            parameters: PDE parameters (e.g., diffusion coefficient, wave speed)
            source_terms: Source terms in the PDE
            
        Returns:
            True if setup successful
        """
        if not HAS_PINN_NSGA3:
            self.logger.error("PINN modules not available")
            return False
        
        try:
            pde_type_enum = PDEType(pde_type.lower())
            
            self._pinn_problem_config = {
                "pde_type": pde_type_enum,
                "input_dim": input_dim,
                "output_dim": output_dim,
                "domain": domain or {'x': (0.0, 1.0), 'y': (0.0, 1.0)},
                "boundary_conditions": boundary_conditions or [],
                "parameters": parameters or {},
                "source_terms": source_terms or {},
            }
            
            self.logger.info(f"PINN problem configured:")
            self.logger.info(f"  - PDE type: {pde_type}")
            self.logger.info(f"  - Input dimension: {input_dim}")
            self.logger.info(f"  - Output dimension: {output_dim}")
            self.logger.info(f"  - Domain: {self._pinn_problem_config['domain']}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup PINN problem: {e}")
            return False
    
    def setup_design_objectives(self,
                                 objectives: List[Dict[str, Any]],
                                 variable_bounds: List[Tuple[float, float]],
                                 variable_dim: Optional[int] = None) -> bool:
        """
        Setup design objectives as SOFT constraints for multi-objective optimization.
        
        These objectives are optimized by NSGA-III while PINN ensures
        the physics constraints are satisfied.
        
        Args:
            objectives: List of objective specifications with:
                - name: Objective name
                - direction: 'minimize' or 'maximize'
                - weight: Weight for this objective
                - evaluation_function: Function to evaluate the objective
            variable_bounds: Bounds for each design variable [(min, max), ...]
            variable_dim: Number of design variables (inferred from variable_bounds if None)
            
        Returns:
            True if setup successful
        """
        if not HAS_PINN_NSGA3:
            self.logger.error("NSGA-III modules not available")
            return False
        
        try:
            var_dim = variable_dim if variable_dim else len(variable_bounds)
            
            self._design_config = {
                "objectives": objectives,
                "variable_bounds": variable_bounds,
                "variable_dim": var_dim,
            }
            
            self.logger.info(f"Design objectives configured:")
            self.logger.info(f"  - Number of variables: {var_dim}")
            self.logger.info(f"  - Number of objectives: {len(objectives)}")
            
            for obj in objectives:
                self.logger.info(f"    - {obj.get('name', 'unnamed')}: {obj.get('direction', 'minimize')}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup design objectives: {e}")
            return False
    
    def solve_with_pinn(self,
                        epochs: int = 1000,
                        callback: Optional[Callable] = None) -> Optional[Any]:
        """
        Solve the problem using only PINN.
        
        This trains the physics-informed neural network to satisfy
        the PDE constraints (hard constraints) embedded in the loss function.
        
        Args:
            epochs: Number of training epochs
            callback: Optional callback function
            
        Returns:
            PINNSolution or None
        """
        if not HAS_PINN_NSGA3:
            self.logger.error("PINN modules not available")
            return None
        
        if not self._pinn_problem_config:
            self.logger.error("PINN problem not configured. Call setup_pinn_problem() first.")
            return None
        
        try:
            self.logger.info("Starting PINN-only optimization...")
            
            pinn_config = self.config.pinn_config if hasattr(self.config, 'pinn_config') and self.config.pinn_config else PINNConfig()
            pinn_config.epochs = epochs
            
            bc_configs = []
            for bc_dict in self._pinn_problem_config.get("boundary_conditions", []):
                bc_type = BoundaryConditionType(bc_dict.get('type', 'dirichlet').lower())
                bc_configs.append(
                    BoundaryConditionConfig(
                        condition_type=bc_type,
                        value=bc_dict.get('value'),
                        value_function=bc_dict.get('value_function'),
                        region=bc_dict.get('region', 'all'),
                    )
                )
            
            pde_config = PDEConfig(
                pde_type=self._pinn_problem_config["pde_type"],
                input_dim=self._pinn_problem_config["input_dim"],
                output_dim=self._pinn_problem_config["output_dim"],
                domain=self._pinn_problem_config["domain"],
                parameters=self._pinn_problem_config.get("parameters", {}),
                source_terms=self._pinn_problem_config.get("source_terms"),
                boundary_conditions=bc_configs,
            )
            
            self.pinn_solver = PINNSolver(
                pinn_config=pinn_config,
                pde_config=pde_config,
                logger_instance=self.logger
            )
            
            result = self.pinn_solver.train(max_epochs=epochs, callback=callback)
            
            self.logger.info(f"PINN training complete. Final loss: {result.final_loss:.2e}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"PINN solving failed: {e}", exc_info=True)
            return None
    
    def solve_with_nsga3(self,
                          generations: int = 100,
                          population_size: int = 100,
                          callback: Optional[Callable] = None) -> Optional[Any]:
        """
        Solve the problem using only NSGA-III.
        
        This performs multi-objective optimization on the design objectives
        (soft constraints) without PINN guidance.
        
        Args:
            generations: Number of generations
            population_size: Population size
            callback: Optional callback function
            
        Returns:
            NSGA3Result or None
        """
        if not HAS_PINN_NSGA3:
            self.logger.error("NSGA-III modules not available")
            return None
        
        if not hasattr(self, '_design_config') or not self._design_config:
            self.logger.error("Design objectives not configured. Call setup_design_objectives() first.")
            return None
        
        try:
            self.logger.info("Starting NSGA-III-only optimization...")
            
            nsga3_config = self.config.nsga3_config if hasattr(self.config, 'nsga3_config') and self.config.nsga3_config else NSGA3Config()
            nsga3_config.num_generations = generations
            nsga3_config.population_size = population_size
            nsga3_config.num_objectives = len(self._design_config["objectives"])
            nsga3_config.variable_bounds = self._design_config["variable_bounds"]
            
            objective_functions = []
            for obj in self._design_config["objectives"]:
                eval_func = obj.get('evaluation_function')
                if eval_func:
                    objective_functions.append(eval_func)
                else:
                    idx = len(objective_functions)
                    def create_default(idx):
                        def default_obj(vars):
                            return float(vars[idx % len(vars)])
                        return default_obj
                    objective_functions.append(create_default(idx))
            
            self.nsga3_algorithm = NSGA3Algorithm(
                config=nsga3_config,
                objective_functions=objective_functions,
                constraint_functions=[],
                variable_bounds=self._design_config["variable_bounds"],
                gradient_callback=None,
                logger_instance=self.logger
            )
            
            result = self.nsga3_algorithm.evolve(max_generations=generations, callback=callback)
            
            self.logger.info(f"NSGA-III optimization complete.")
            self.logger.info(f"  - Pareto front size: {result.pareto_front.size()}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"NSGA-III solving failed: {e}", exc_info=True)
            return None
    
    def solve_with_fused_optimization(self,
                                      cycles: int = 10,
                                      pinn_iterations_per_cycle: int = 100,
                                      nsga3_generations_per_cycle: int = 10,
                                      callback: Optional[Callable] = None) -> Optional[ExecutionResult]:
        """
        Solve the problem using fused PINN+NSGA-III optimization.
        
        This is the core "one-click" intelligent engineering design method.
        
        Key innovations:
        1. **Hard Constraints**: Physics field equations embedded in PINN loss
        2. **Soft Constraints**: Design objectives optimized by NSGA-III
        3. **Gradient-Guided Evolution**: PINN gradients guide NSGA-III mutation
        4. **Pareto-Guided PINN**: NSGA-III solutions guide PINN training
        
        Architecture:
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
        └────────────────────────────────────────────────────────────────┘
        ```
        
        Args:
            cycles: Number of fusion cycles
            pinn_iterations_per_cycle: PINN iterations per cycle
            nsga3_generations_per_cycle: NSGA-III generations per cycle
            callback: Optional callback function
            
        Returns:
            ExecutionResult with full optimization results
        """
        start_time = time.time()
        metadata = {
            "mode": "fused_pinn_nsga3",
            "start_time": start_time,
            "cycles": cycles,
        }
        
        if not HAS_PINN_NSGA3:
            error_msg = "PINN/NSGA-III modules not available"
            self.logger.error(error_msg)
            return ExecutionResult(
                success=False,
                error_message=error_msg,
                metadata=metadata
            )
        
        if not self._pinn_problem_config:
            error_msg = "PINN problem not configured. Call setup_pinn_problem() first."
            self.logger.error(error_msg)
            return ExecutionResult(
                success=False,
                error_message=error_msg,
                metadata=metadata
            )
        
        if not hasattr(self, '_design_config') or not self._design_config:
            error_msg = "Design objectives not configured. Call setup_design_objectives() first."
            self.logger.error(error_msg)
            return ExecutionResult(
                success=False,
                error_message=error_msg,
                metadata=metadata
            )
        
        try:
            self.logger.info("="*60)
            self.logger.info("Starting FUSED PINN+NSGA-III Optimization")
            self.logger.info("="*60)
            self.logger.info(f"  - Total cycles: {cycles}")
            self.logger.info(f"  - PINN iterations per cycle: {pinn_iterations_per_cycle}")
            self.logger.info(f"  - NSGA-III generations per cycle: {nsga3_generations_per_cycle}")
            self.logger.info("="*60)
            
            pinn_config = self.config.pinn_config if hasattr(self.config, 'pinn_config') and self.config.pinn_config else PINNConfig()
            nsga3_config = self.config.nsga3_config if hasattr(self.config, 'nsga3_config') and self.config.nsga3_config else NSGA3Config()
            fused_config = self.config.fused_config if hasattr(self.config, 'fused_config') and self.config.fused_config else FusedConfig()
            
            fused_config.total_cycles = cycles
            fused_config.pinn_iterations_per_cycle = pinn_iterations_per_cycle
            fused_config.nsga3_generations_per_cycle = nsga3_generations_per_cycle
            
            bc_configs = []
            for bc_dict in self._pinn_problem_config.get("boundary_conditions", []):
                bc_type = BoundaryConditionType(bc_dict.get('type', 'dirichlet').lower())
                bc_configs.append(
                    BoundaryConditionConfig(
                        condition_type=bc_type,
                        value=bc_dict.get('value'),
                        value_function=bc_dict.get('value_function'),
                        region=bc_dict.get('region', 'all'),
                    )
                )
            
            pde_config = PDEConfig(
                pde_type=self._pinn_problem_config["pde_type"],
                input_dim=self._pinn_problem_config["input_dim"],
                output_dim=self._pinn_problem_config["output_dim"],
                domain=self._pinn_problem_config["domain"],
                parameters=self._pinn_problem_config.get("parameters", {}),
                source_terms=self._pinn_problem_config.get("source_terms"),
                boundary_conditions=bc_configs,
            )
            
            design_objectives = []
            for obj_dict in self._design_config["objectives"]:
                dobj = DesignObjective(
                    name=obj_dict.get('name', 'unnamed'),
                    direction=obj_dict.get('direction', 'minimize'),
                    weight=obj_dict.get('weight', 1.0),
                    evaluation_function=obj_dict.get('evaluation_function'),
                )
                design_objectives.append(dobj)
            
            variable_bounds = self._design_config["variable_bounds"]
            
            variable_mapping = self._design_config.get('variable_to_pinn_mapping')
            
            self.fused_optimizer = FusedOptimizer(
                pinn_config=pinn_config,
                pde_config=pde_config,
                nsga3_config=nsga3_config,
                fused_config=fused_config,
                design_objectives=design_objectives,
                variable_bounds=variable_bounds,
                variable_to_pinn_mapping=variable_mapping,
                logger_instance=self.logger
            )
            
            def cycle_callback(cycle_idx, cycle_result):
                if callback:
                    callback(cycle_idx, cycle_result)
            
            result = self.fused_optimizer.optimize(callback=cycle_callback)
            
            metadata["total_time"] = time.time() - start_time
            metadata["final_pareto_size"] = result.final_pareto_front.size()
            metadata["best_objectives"] = result.design_objectives_values
            
            self.logger.info("="*60)
            self.logger.info("FUSED Optimization Complete")
            self.logger.info("="*60)
            self.logger.info(f"  - Total time: {metadata['total_time']:.2f} seconds")
            self.logger.info(f"  - Final Pareto front size: {metadata['final_pareto_size']}")
            
            if result.best_design:
                self.logger.info(f"\n  Best Design (Compromise Solution):")
                self.logger.info(f"    - Variables: {result.best_design.variables}")
                self.logger.info(f"    - Constraint violation: {result.best_design.constraint_violation:.4e}")
                for name, val in result.design_objectives_values.items():
                    self.logger.info(f"    - {name}: {val:.4f}")
            
            return ExecutionResult(
                success=True,
                fused_result=result,
                pareto_front=result.final_pareto_front,
                best_design=result.best_design,
                pinn_solution=result.best_pinn_solution,
                metadata=metadata
            )
            
        except Exception as e:
            metadata["total_time"] = time.time() - start_time
            error_msg = f"Fused optimization failed: {e}"
            self.logger.error(error_msg, exc_info=True)
            return ExecutionResult(
                success=False,
                error_message=error_msg,
                metadata=metadata
            )
    
    def get_pareto_front(self) -> Optional[Any]:
        """Get the current Pareto front from NSGA-III optimization."""
        if self.fused_optimizer:
            return self.fused_optimizer.get_pareto_front()
        elif self.nsga3_algorithm:
            return self.nsga3_algorithm.get_pareto_front()
        return None
    
    def get_best_design(self, weights: Optional[List[float]] = None) -> Optional[Any]:
        """
        Get the best design from the Pareto front.
        
        Args:
            weights: Optional weights for each objective for compromise solution
            
        Returns:
            Best design or None
        """
        pareto = self.get_pareto_front()
        if pareto is None or not pareto.individuals:
            return None
        
        try:
            weights_np = np.array(weights) if weights else None
            return pareto.get_compromise_solution(weights_np)
        except Exception as e:
            self.logger.error(f"Failed to get best design: {e}")
            return None
    
    def get_component_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all system components."""
        status = {
            "feature_distiller": {
                "status": "ready",
                "config": self.config.feature_distillation.to_dict() if hasattr(self.config.feature_distillation, 'to_dict') else self.config.feature_distillation
            },
            "topology_generator": {
                "status": "ready",
                "config": self.config.topology.to_dict() if hasattr(self.config.topology, 'to_dict') else self.config.topology
            },
            "quantum_optimizer": {
                "status": "ready",
                "config": self.config.quantum_optimizer.to_dict() if hasattr(self.config.quantum_optimizer, 'to_dict') else self.config.quantum_optimizer
            },
            "latent_space_explorer": {
                "status": "ready",
                "config": self.config.latent_space.to_dict() if hasattr(self.config.latent_space, 'to_dict') else self.config.latent_space
            },
            "code_generator": {
                "status": "ready",
                "config": self.config.code_generation.to_dict() if hasattr(self.config.code_generation, 'to_dict') else self.config.code_generation
            },
            "physics_engine": {
                "status": "ready",
                "config": self.config.physics.to_dict() if hasattr(self.config.physics, 'to_dict') else self.config.physics
            },
            "rl_engine": {
                "status": "ready",
                "config": self.config.rl_optimizer.to_dict()
            },
            "active_solver": {
                "status": "ready",
                "available_constraints": self.list_available_constraints()
            },
            "pinn_nsga3": {
                "status": "available" if HAS_PINN_NSGA3 else "unavailable",
                "problem_configured": self._pinn_problem_config is not None,
                "objectives_configured": hasattr(self, '_design_config') and self._design_config is not None,
            },
            "digital_twin": {
                "status": "available" if HAS_DIGITAL_TWIN else "unavailable",
                "connected": self.digital_twin_manager.is_connected() if self.digital_twin_manager else False,
                "manager_initialized": self.digital_twin_manager is not None,
            },
            "causal_reasoning": {
                "status": "available" if HAS_CAUSAL_REASONING else "unavailable",
                "llm_available": (
                    self.causal_reasoning_engine.is_llm_available() 
                    if self.causal_reasoning_engine else False
                ),
            },
            "quantum_acceleration": {
                "status": "available" if HAS_QUANTUM_LAYER else "unavailable",
                "enabled": (
                    self.quantum_accelerator.is_enabled() 
                    if self.quantum_accelerator else False
                ),
                "backend": self.config.quantum_acceleration.backend,
            }
        }
        
        if self.fused_optimizer:
            status["fused_optimizer"] = {
                "status": "active",
                "pinn_initialized": self.fused_optimizer.pinn_solver is not None,
                "nsga3_initialized": self.fused_optimizer.nsga3_algorithm is not None,
            }
        
        return status
    
    # =========================================================================
    # 数字孪生实时映射接口方法
    # =========================================================================
    
    def setup_digital_twin(self,
                          sensor_configs: Optional[List[Dict[str, Any]]] = None,
                          auto_connect: bool = True) -> bool:
        """
        配置数字孪生实时映射接口。
        
        配置与物理世界传感器(IoT)的实时数据流对接。
        
        Args:
            sensor_configs: 传感器配置列表，每个配置包含:
                - adapter_type: "mqtt", "websocket", "csv", "mock"
                - sensor_id: 传感器ID
                - sensor_type: 传感器类型 (temperature, pressure, vibration等)
                - 其他适配器特定的配置
            auto_connect: 是否自动连接
            
        Returns:
            True if setup successful
        """
        if not HAS_DIGITAL_TWIN or not self.digital_twin_manager:
            self.logger.error("Digital Twin module not available")
            return False
        
        try:
            if sensor_configs:
                for config in sensor_configs:
                    adapter_type = config.get("adapter_type", "mock").lower()
                    sensor_id = config.get("sensor_id", f"sensor_{time.time()}")
                    
                    if adapter_type == "mqtt":
                        if not HAS_MQTT:
                            self.logger.warning("paho-mqtt not installed, using mock adapter")
                            adapter = MockSensorAdapter(
                                adapter_id=sensor_id,
                                sensor_type=SensorType(config.get("sensor_type", "temperature").lower()),
                                logger=self.logger
                            )
                        else:
                            adapter = MQTTDataAdapter(
                                adapter_id=sensor_id,
                                broker=config.get("broker", "localhost"),
                                port=config.get("port", 1883),
                                topic=config.get("topic", "apeiron/sensors/#"),
                                username=config.get("username"),
                                password=config.get("password"),
                                sensor_type=SensorType(config.get("sensor_type", "temperature").lower()),
                                logger=self.logger
                            )
                    
                    elif adapter_type == "websocket":
                        adapter = WebSocketDataAdapter(
                            adapter_id=sensor_id,
                            url=config.get("url", "ws://localhost:8080"),
                            sensor_type=SensorType(config.get("sensor_type", "temperature").lower()),
                            logger=self.logger
                        )
                    
                    elif adapter_type == "csv":
                        adapter = CSVFileAdapter(
                            adapter_id=sensor_id,
                            file_path=config.get("file_path", "sensor_data.csv"),
                            sensor_type=SensorType(config.get("sensor_type", "temperature").lower()),
                            loop_forever=config.get("loop_forever", True),
                            logger=self.logger
                        )
                    
                    else:
                        adapter = MockSensorAdapter(
                            adapter_id=sensor_id,
                            sensor_type=SensorType(config.get("sensor_type", "temperature").lower()),
                            base_value=config.get("base_value", 25.0),
                            noise_std=config.get("noise_std", 0.5),
                            logger=self.logger
                        )
                    
                    self.digital_twin_manager.register_adapter(adapter, sensor_id)
                    self.logger.info(f"Registered sensor adapter: {sensor_id} (type: {adapter_type})")
            
            if auto_connect:
                connected = self.digital_twin_manager.connect_all()
                if connected:
                    self.logger.info("Digital Twin connected to all sensors")
                else:
                    self.logger.warning("Some sensors failed to connect")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup Digital Twin: {e}", exc_info=True)
            return False
    
    def get_digital_twin_state(self) -> Optional[Any]:
        """获取数字孪生当前状态。"""
        if not self.digital_twin_manager:
            return None
        return self.digital_twin_manager.get_current_state()
    
    def get_model_parameters_from_sensors(self) -> Dict[str, float]:
        """
        根据传感器数据获取修正后的模型参数。
        
        这是"虚实共生"的核心功能：根据现实设备的实际运行数据
        动态修正内部的物理模型参数。
        """
        if not self.digital_twin_manager:
            return {}
        return self.digital_twin_manager.get_model_parameters()
    
    def get_component_health(self, component_id: Optional[str] = None) -> Union[float, Dict[str, float]]:
        """
        获取组件健康状态（基于磨损预测）。
        
        Args:
            component_id: 组件ID，None时返回所有组件
            
        Returns:
            健康评分 (0-1) 或组件ID到健康评分的字典
        """
        if not self.digital_twin_manager:
            return 1.0 if component_id else {}
        return self.digital_twin_manager.get_component_health(component_id)
    
    def add_digital_twin_callback(self, callback: Callable[[Any], None]):
        """
        添加数字孪生状态更新回调。
        
        当传感器数据更新时，回调函数会被调用。
        """
        if self.digital_twin_manager:
            self.digital_twin_manager.add_update_callback(callback)
    
    def disconnect_digital_twin(self) -> bool:
        """断开数字孪生与所有传感器的连接。"""
        if not self.digital_twin_manager:
            return False
        return self.digital_twin_manager.disconnect_all()
    
    # =========================================================================
    # 因果推理约束生成器方法
    # =========================================================================
    
    def setup_causal_reasoning(self,
                               design_variables: Optional[List[Dict[str, Any]]] = None,
                               objectives: Optional[List[Dict[str, Any]]] = None,
                               constraints: Optional[List[Dict[str, Any]]] = None) -> bool:
        """
        配置因果推理约束生成器。
        
        初始化因果图，用于后续的因果推理和约束生成。
        
        Args:
            design_variables: 设计变量列表，每个变量包含:
                - name: 变量名
                - description: 描述
                - domain: 取值范围
            objectives: 目标函数列表
            constraints: 约束条件列表
            
        Returns:
            True if setup successful
        """
        if not HAS_CAUSAL_REASONING or not self.causal_reasoning_engine:
            self.logger.error("Causal Reasoning module not available")
            return False
        
        try:
            if design_variables or objectives or constraints:
                self.causal_reasoning_engine.initialize_causal_graph(
                    design_variables=design_variables or [],
                    objectives=objectives or [],
                    constraints=constraints or [],
                )
                self.logger.info("Causal graph initialized")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup Causal Reasoning: {e}", exc_info=True)
            return False
    
    def diagnose_and_intervene(self,
                               iteration: int,
                               objective_values: List[float],
                               constraint_violations: Dict[str, float],
                               pareto_front_size: int = 0,
                               convergence_rate: float = 0.0,
                               diversity_score: float = 0.0,
                               gradient_magnitude: float = 0.0,
                               variable_values: Optional[np.ndarray] = None) -> List[Any]:
        """
        诊断优化状态并生成干预措施。
        
        当设计陷入局部最优或物理约束无法满足时，
        系统自动"思考"并生成新的辅助约束条件或改写部分目标函数。
        
        Args:
            iteration: 当前迭代次数
            objective_values: 目标函数值列表
            constraint_violations: 约束违反字典
            pareto_front_size: 帕累托前沿大小
            convergence_rate: 收敛速率
            diversity_score: 多样性评分
            gradient_magnitude: 梯度大小
            variable_values: 当前变量值
            
        Returns:
            干预措施列表
        """
        if not HAS_CAUSAL_REASONING or not self.causal_reasoning_engine:
            self.logger.warning("Causal Reasoning module not available")
            return []
        
        try:
            state = OptimizationState(
                iteration=iteration,
                objective_values=objective_values,
                constraint_violations=constraint_violations,
                pareto_front_size=pareto_front_size,
                convergence_rate=convergence_rate,
                diversity_score=diversity_score,
                gradient_magnitude=gradient_magnitude,
                variable_values=variable_values,
            )
            
            self.causal_reasoning_engine.update_state(state)
            
            interventions = self.causal_reasoning_engine.diagnose_and_intervene(state)
            
            if interventions:
                self.logger.info(f"Generated {len(interventions)} causal intervention(s)")
                for i, intv in enumerate(interventions):
                    self.logger.info(f"  [{i+1}] {intv.intervention_type.value}: {intv.description[:50]}...")
            
            return interventions
            
        except Exception as e:
            self.logger.error(f"Causal reasoning failed: {e}", exc_info=True)
            return []
    
    def get_design_phase(self) -> Optional[str]:
        """获取当前设计阶段。"""
        if not self.causal_reasoning_engine:
            return None
        phase = self.causal_reasoning_engine.get_design_phase()
        return phase.value if phase else None
    
    def get_causal_graph(self) -> Optional[Any]:
        """获取因果图。"""
        if not self.causal_reasoning_engine:
            return None
        return self.causal_reasoning_engine.get_causal_graph()
    
    def get_causal_statistics(self) -> Dict[str, Any]:
        """获取因果推理统计信息。"""
        if not self.causal_reasoning_engine:
            return {}
        return self.causal_reasoning_engine.get_statistics()
    
    # =========================================================================
    # 量子-经典混合计算加速层方法
    # =========================================================================
    
    def enable_quantum_acceleration(self, enabled: bool = True):
        """启用或禁用量子加速。"""
        if self.quantum_accelerator:
            self.quantum_accelerator.set_enabled(enabled)
            self.logger.info(f"Quantum acceleration {'enabled' if enabled else 'disabled'}")
    
    def is_quantum_available(self) -> bool:
        """检查量子计算后端是否可用。"""
        if not self.quantum_accelerator:
            return False
        return self.quantum_accelerator.is_quantum_available()
    
    def solve_with_quantum(self,
                           objective_function: Callable[[np.ndarray], float],
                           problem_size: int,
                           algorithm_type: str = "qaoa",
                           iterations: int = 100,
                           num_layers: int = 3) -> Optional[Any]:
        """
        使用量子计算求解组合优化问题。
        
        利用量子退火或QAOA算法加速高维帕累托前沿搜索。
        
        Args:
            objective_function: 目标函数
            problem_size: 问题规模（变量数量）
            algorithm_type: 算法类型: "qaoa", "vqe", "annealing"
            iterations: 迭代次数
            num_layers: 量子电路层数
            
        Returns:
            量子计算结果
        """
        if not HAS_QUANTUM_LAYER or not self.quantum_accelerator:
            self.logger.error("Quantum Layer module not available")
            return None
        
        try:
            if not self.quantum_accelerator.is_enabled():
                self.logger.warning("Quantum acceleration is disabled")
            
            algo_type_map = {
                "qaoa": QuantumAlgorithmType.QAOA,
                "vqe": QuantumAlgorithmType.VQE,
                "annealing": QuantumAlgorithmType.QUANTUM_ANNEALING,
            }
            algo_type = algo_type_map.get(algorithm_type.lower(), QuantumAlgorithmType.QAOA)
            
            self.logger.info(
                f"Solving problem with quantum {algorithm_type} (size={problem_size})"
            )
            
            result = self.quantum_accelerator.solve_combinatorial_optimization(
                objective_function=objective_function,
                problem_size=problem_size,
                algorithm_type=algo_type,
                iterations=iterations,
                num_layers=num_layers,
            )
            
            if result.success:
                self.logger.info(
                    f"Quantum optimization completed: optimal_value={result.optimal_value:.4e}, "
                    f"time={result.execution_time_seconds:.3f}s"
                )
            else:
                self.logger.warning(f"Quantum optimization failed: {result.error_message}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Quantum optimization failed: {e}", exc_info=True)
            return None
    
    def quantum_guided_mutation(self,
                                 parent: np.ndarray,
                                 mutation_rate: float = 0.1) -> np.ndarray:
        """
        量子引导变异。
        
        利用量子计算的随机性和叠加态特性来引导变异方向。
        """
        if not self.quantum_accelerator or not self.quantum_accelerator.is_enabled():
            offspring = parent + np.random.normal(0, mutation_rate, len(parent))
            return np.clip(offspring, 0, 1)
        
        return self.quantum_accelerator.quantum_guided_mutation(parent, mutation_rate)
    
    def quantum_guided_selection(self,
                                  population: List[np.ndarray],
                                  fitnesses: List[float],
                                  num_select: int = 1) -> List[int]:
        """
        量子引导选择。
        
        利用量子振幅放大来增加优秀个体的选择概率。
        """
        if not self.quantum_accelerator or not self.quantum_accelerator.is_enabled():
            fitness_array = np.array(fitnesses)
            min_fitness = np.min(fitness_array)
            if min_fitness < 0:
                fitness_array = fitness_array - min_fitness + 1e-6
            probabilities = fitness_array / np.sum(fitness_array)
            selected = np.random.choice(
                len(population),
                size=num_select,
                p=probabilities,
                replace=False if num_select <= len(population) else True,
            )
            return list(selected)
        
        return self.quantum_accelerator.quantum_guided_selection(
            population, fitnesses, num_select
        )
    
    def get_quantum_statistics(self) -> Dict[str, Any]:
        """获取量子加速统计信息。"""
        if not self.quantum_accelerator:
            return {}
        return self.quantum_accelerator.get_statistics()
