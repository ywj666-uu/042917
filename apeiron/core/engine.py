import logging
from typing import Any, Dict, Optional, TypeVar, Generic, List, Callable, Union, Tuple
from dataclasses import dataclass, field
import inspect
import time
import numpy as np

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
