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
        TaskRouter,
    )
    HAS_QUANTUM_LAYER = True
except ImportError as e:
    HAS_QUANTUM_LAYER = False
    warnings.warn(f"Quantum Layer module not fully available: {e}")

try:
    from ..surrogate_model import (
        SurrogateModelManager,
        SurrogateModelConfig,
        SurrogatePrediction,
        ProblemFeatures,
        QuantumHardwareState,
        HardwareStatus,
        HardwareMonitor,
        HistoricalPerformance,
    )
    HAS_SURROGATE_MODEL = True
except ImportError as e:
    HAS_SURROGATE_MODEL = False
    warnings.warn(f"Surrogate Model module not fully available: {e}")

try:
    from ..hqas import (
        HQAS,
        HQASConfig,
        HQASMutationOperator,
        QuantumVariationGenerator,
        QuantumCircuitBuilder,
        CircuitType,
        VariationType,
    )
    HAS_HQAS = True
except ImportError as e:
    HAS_HQAS = False
    warnings.warn(f"HQAS module not fully available: {e}")

try:
    from ..eee_data import (
        EEEDataManager,
        EEEDataConfig,
        EEEState,
        ElectricityPriceData,
        CarbonEmissionData,
        ComplianceData,
        MockEEEDataProvider,
        ComplianceLevel,
        EnergySource,
    )
    HAS_EEE_DATA = True
except ImportError as e:
    HAS_EEE_DATA = False
    warnings.warn(f"EEE Data module not fully available: {e}")

try:
    from ..rl_orchestration import (
        RLOrchestrationEnv,
        RLOrchestrationAgent,
        OrchestrationAction,
        OrchestrationWeights,
        OrchestrationResult,
        ComputeBackend,
        HAS_STABLE_BASELINES,
    )
    HAS_RL_ORCHESTRATION = True
except ImportError as e:
    HAS_RL_ORCHESTRATION = False
    warnings.warn(f"RL Orchestration module not fully available: {e}")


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
        
        self.surrogate_model_manager: Optional[Any] = None
        self.hqas_optimizer: Optional[Any] = None
        self._surrogate_initialized = False
        
        self.eee_data_manager: Optional[Any] = None
        self.rl_orchestration_env: Optional[Any] = None
        self.rl_orchestration_agent: Optional[Any] = None
        self._orchestration_weights: Optional[Any] = None
        self._eee_initialized = False
        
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
        
        if HAS_SURROGATE_MODEL:
            self.surrogate_model_manager = SurrogateModelManager(
                use_torch=self.config.surrogate_model.use_torch,
                hw_feature_dim=self.config.surrogate_model.hw_feature_dim,
                problem_feature_dim=self.config.surrogate_model.problem_feature_dim,
                logger=self.logger
            )
            self.surrogate_model_manager.set_thresholds(
                offload_threshold=self.config.surrogate_model.offload_threshold,
                confidence_threshold=self.config.surrogate_model.confidence_threshold,
            )
            self.logger.info("Surrogate Model module available")
        else:
            self.logger.warning("Surrogate Model module not fully available")
        
        if HAS_HQAS and self.config.hqas.use_hqas_instead_of_qaoa:
            circuit_type_map = {
                "hardware_efficient": CircuitType.HARDWARE_EFFICIENT,
                "entanglement_specific": CircuitType.ENTANGLEMENT_SPECIFIC,
                "phase_estimation": CircuitType.PHASE_ESTIMATION,
                "custom": CircuitType.CUSTOM,
            }
            circuit_type = circuit_type_map.get(
                self.config.hqas.circuit_type,
                CircuitType.ENTANGLEMENT_SPECIFIC
            )
            
            self.hqas_optimizer = HQAS(
                num_qubits=self.config.hqas.num_qubits,
                num_layers=self.config.hqas.num_layers,
                circuit_type=circuit_type,
                mutation_rate=self.config.hqas.mutation_rate,
                crossover_rate=self.config.hqas.crossover_rate,
                population_size=self.config.hqas.population_size,
                num_elites=self.config.hqas.num_elites,
                use_quantum_mutation=self.config.hqas.use_quantum_mutation,
                use_quantum_selection=self.config.hqas.use_quantum_selection,
                logger=self.logger
            )
            self.logger.info(f"HQAS module available (using {circuit_type.value} circuits)")
        else:
            self.logger.info("HQAS module not enabled or not available")
        
        if HAS_EEE_DATA and self.config.eee_data.enable_monitoring:
            provider_type_map = {
                "mock": "mock",
                "api": "api",
            }
            provider_type = provider_type_map.get(
                self.config.eee_data.provider_type,
                "mock"
            )
            
            self.eee_data_manager = EEEDataManager(
                region=self.config.eee_data.region,
                update_interval_ms=self.config.eee_data.update_interval_ms,
                logger=self.logger,
            )
            
            self._orchestration_weights = OrchestrationWeights(
                economic_weight=self.config.rl_orchestration.economic_weight,
                environmental_weight=self.config.rl_orchestration.environmental_weight,
                compliance_weight=self.config.rl_orchestration.compliance_weight,
                efficiency_weight=self.config.rl_orchestration.efficiency_weight,
                learning_rate=self.config.rl_orchestration.weight_learning_rate,
                momentum=self.config.rl_orchestration.weight_momentum,
            )
            
            self.logger.info(f"EEE Data module available (region: {self.config.eee_data.region})")
        else:
            self.logger.info("EEE Data module not enabled or not available")
        
        if HAS_RL_ORCHESTRATION and self.config.rl_orchestration.enabled:
            if self.eee_data_manager:
                self.rl_orchestration_env = RLOrchestrationEnv(
                    eee_data_manager=self.eee_data_manager,
                    region=self.config.eee_data.region,
                    weights=self._orchestration_weights,
                    max_steps_per_episode=self.config.rl_orchestration.max_steps_per_episode,
                    logger=self.logger,
                )
                
                self.rl_orchestration_agent = RLOrchestrationAgent(
                    env=self.rl_orchestration_env,
                    algorithm=self.config.rl_orchestration.algorithm,
                    learning_rate=self.config.rl_orchestration.learning_rate,
                    batch_size=self.config.rl_orchestration.batch_size,
                    n_epochs=self.config.rl_orchestration.n_epochs,
                    gamma=self.config.rl_orchestration.gamma,
                    gae_lambda=self.config.rl_orchestration.gae_lambda,
                    clip_range=self.config.rl_orchestration.clip_range,
                    verbose=self.config.rl_orchestration.verbose,
                    logger=self.logger,
                )
                
                self.logger.info(f"RL Orchestration module available (algorithm: {self.config.rl_orchestration.algorithm})")
            else:
                self.logger.warning("RL Orchestration requires EEE Data module")
        else:
            self.logger.info("RL Orchestration module not enabled or not available")
        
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
    
    # =========================================================================
    # 代理模型 (Surrogate Model) 方法
    # =========================================================================
    
    def initialize_surrogate_model(self,
                                   register_hardware_monitors: bool = True) -> bool:
        """
        初始化代理模型系统。
        
        代理模型用于：
        1. 实时监控量子硬件状态（退相干时间、门保真度、通信延迟）
        2. 预测量子预期加速比
        3. 辅助TaskRouter进行动态任务路由决策
        
        核心创新：
        - 不再仅依赖问题规模进行路由决策
        - 仅当预测量子优势大于通信开销时才触发量子协处理器
        
        Args:
            register_hardware_monitors: 是否注册硬件监控器
            
        Returns:
            True if initialization successful
        """
        if not HAS_SURROGATE_MODEL or not self.surrogate_model_manager:
            self.logger.error("Surrogate Model module not available")
            return False
        
        try:
            if register_hardware_monitors:
                self.surrogate_model_manager.register_hardware_monitor(
                    hardware_id="quantum_simulator_001",
                    backend_name="simulator",
                    start_monitoring=self.config.surrogate_model.enable_hardware_monitoring,
                )
                self.logger.info("Registered default hardware monitor: quantum_simulator_001")
            
            self._surrogate_initialized = True
            self.logger.info("Surrogate Model system initialized successfully")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Surrogate Model: {e}", exc_info=True)
            return False
    
    def register_quantum_hardware(self,
                                  hardware_id: str,
                                  backend_name: str = "simulator",
                                  start_monitoring: bool = True) -> Optional[Any]:
        """
        注册新的量子硬件监控器。
        
        监控器会实时收集：
        - 退相干时间 (T1, T2)
        - 门保真度 (1Q, 2Q)
        - 经典-量子通信延迟
        - 队列等待时间
        
        Args:
            hardware_id: 硬件唯一标识
            backend_name: 后端名称
            start_monitoring: 是否启动监控线程
            
        Returns:
            HardwareMonitor 实例或 None
        """
        if not HAS_SURROGATE_MODEL or not self.surrogate_model_manager:
            self.logger.error("Surrogate Model module not available")
            return None
        
        try:
            monitor = self.surrogate_model_manager.register_hardware_monitor(
                hardware_id=hardware_id,
                backend_name=backend_name,
                start_monitoring=start_monitoring,
            )
            self.logger.info(f"Registered hardware monitor: {hardware_id} (backend: {backend_name})")
            return monitor
        except Exception as e:
            self.logger.error(f"Failed to register hardware monitor: {e}")
            return None
    
    def predict_quantum_speedup(self,
                                 num_variables: int,
                                 num_objectives: int = 1,
                                 num_constraints: int = 0,
                                 problem_type: str = "combinatorial",
                                 problem_complexity: float = 0.5,
                                 expected_classical_runtime_ms: Optional[float] = None,
                                 hardware_id: Optional[str] = None) -> Optional[Any]:
        """
        使用代理模型预测量子加速比。
        
        这是动态路由决策的核心：
        - 预测：量子加速比、通信开销、净加速比
        - 决策：仅当净加速比 > 阈值时才卸载到量子
        
        Args:
            num_variables: 问题变量数量
            num_objectives: 目标函数数量
            num_constraints: 约束数量
            problem_type: 问题类型
            problem_complexity: 问题复杂度估计 (0-1)
            expected_classical_runtime_ms: 预期经典运行时间
            hardware_id: 指定硬件ID，None时自动选择最佳硬件
            
        Returns:
            SurrogatePrediction 实例或 None
        """
        if not HAS_SURROGATE_MODEL or not self.surrogate_model_manager:
            self.logger.warning("Surrogate Model not available, returning None")
            return None
        
        try:
            if expected_classical_runtime_ms is None:
                expected_classical_runtime_ms = float(num_variables * 100)
            
            expected_quantum_runtime_ms = float(num_variables * 10)
            
            problem_features = ProblemFeatures(
                problem_type=problem_type,
                num_variables=num_variables,
                num_objectives=num_objectives,
                num_constraints=num_constraints,
                problem_complexity=problem_complexity,
                connectivity_density=0.5,
                expected_classical_runtime_ms=expected_classical_runtime_ms,
                expected_quantum_runtime_ms=expected_quantum_runtime_ms,
            )
            
            prediction = self.surrogate_model_manager.predict(
                problem_features=problem_features,
                hardware_id=hardware_id,
            )
            
            self.logger.debug(
                f"Surrogate prediction: speedup={prediction.predicted_speedup:.2f}x, "
                f"overhead={prediction.predicted_communication_overhead_ms:.2f}ms, "
                f"net_speedup={prediction.net_speedup:.2f}x, "
                f"should_offload={prediction.should_offload}"
            )
            
            return prediction
            
        except Exception as e:
            self.logger.error(f"Speedup prediction failed: {e}", exc_info=True)
            return None
    
    def should_offload_to_quantum(self,
                                   num_variables: int,
                                   num_objectives: int = 1,
                                   num_constraints: int = 0) -> Tuple[bool, Optional[Any]]:
        """
        判断是否应该卸载到量子协处理器。
        
        这是动态路由决策的核心方法：
        - 使用代理模型预测量子加速比
        - 计算净加速比 = 量子加速比 - 通信开销
        - 仅当净加速比 > 阈值时才触发量子
        
        与原方法的区别：
        - 原方法：仅依赖问题规模 (num_variables > threshold)
        - 新方法：基于代理模型预测的"量子预期加速比"
        
        Args:
            num_variables: 变量数量
            num_objectives: 目标数量
            num_constraints: 约束数量
            
        Returns:
            (should_offload, prediction) 元组
        """
        if not HAS_SURROGATE_MODEL or not self.surrogate_model_manager:
            threshold = self.config.quantum_acceleration.dimension_threshold
            should_offload = num_variables >= threshold
            self.logger.warning(
                f"Surrogate Model not available, using threshold-based decision: "
                f"num_variables={num_variables} >= threshold={threshold} → {should_offload}"
            )
            return should_offload, None
        
        prediction = self.predict_quantum_speedup(
            num_variables=num_variables,
            num_objectives=num_objectives,
            num_constraints=num_constraints,
        )
        
        if prediction is None:
            threshold = self.config.quantum_acceleration.dimension_threshold
            return num_variables >= threshold, None
        
        return prediction.should_offload, prediction
    
    def record_quantum_performance(self,
                                    actual_speedup: float,
                                    actual_overhead_ms: float,
                                    actual_quantum_runtime_ms: float,
                                    actual_classical_runtime_ms: float,
                                    problem_features: Optional[Any] = None,
                                    hardware_state: Optional[Any] = None):
        """
        记录量子实际性能，用于更新代理模型。
        
        这实现了代理模型的在线学习：
        - 每次量子执行后记录实际性能
        - 使用这些数据更新代理模型的预测能力
        - 实现真正的"学习型"动态路由
        
        Args:
            actual_speedup: 实际观测到的加速比
            actual_overhead_ms: 实际通信开销 (ms)
            actual_quantum_runtime_ms: 实际量子运行时间 (ms)
            actual_classical_runtime_ms: 实际经典运行时间 (ms)
            problem_features: 问题特征
            hardware_state: 硬件状态
        """
        if not HAS_SURROGATE_MODEL or not self.surrogate_model_manager:
            return
        
        try:
            perf = HistoricalPerformance(
                problem_features=problem_features,
                hardware_state=hardware_state,
                actual_speedup=actual_speedup,
                actual_communication_overhead_ms=actual_overhead_ms,
                actual_quantum_runtime_ms=actual_quantum_runtime_ms,
                actual_classical_runtime_ms=actual_classical_runtime_ms,
                success=True,
            )
            
            self.surrogate_model_manager.record_performance(perf)
            
            self.logger.debug(
                f"Recorded quantum performance: speedup={actual_speedup:.2f}x, "
                f"quantum_time={actual_quantum_runtime_ms}ms"
            )
            
        except Exception as e:
            self.logger.error(f"Failed to record quantum performance: {e}")
    
    def get_surrogate_statistics(self) -> Dict[str, Any]:
        """获取代理模型统计信息。"""
        if not self.surrogate_model_manager:
            return {}
        return self.surrogate_model_manager.get_statistics()
    
    # =========================================================================
    # 混合变分量子求解器 (HQAS) 方法
    # =========================================================================
    
    def solve_with_hqas(self,
                        fitness_function: Callable[[np.ndarray], float],
                        num_variables: int,
                        num_generations: int = 100,
                        bounds: Optional[List[Tuple[float, float]]] = None,
                        use_surrogate_for_routing: bool = True) -> Optional[Dict[str, Any]]:
        """
        使用混合变分量子求解器（HQAS）求解优化问题。
        
        核心创新：
        1. 放弃通用的QAOA/VQE，采用"微量子、宏经典"策略
        2. 使用变分量子电路生成种群的非高斯变异分布
        3. 直接在经典进化算法框架内嵌入量子纠缠算子
        4. 规避复杂的量子-经典数据转换
        
        与QAOA/VQE的区别：
        - QAOA/VQE：将完整问题编码到量子态，扩展性差
        - HQAS：仅使用少量量子位生成变异分布，经典算法处理主体
        
        量子纠缠算子的优势：
        - 量子态的概率分布天然是非高斯的、多峰的
        - 有助于跳出局部最优
        - 量子纠缠可以建模变量间的复杂相关性
        
        Args:
            fitness_function: 适应度函数（最小化）
            num_variables: 变量数量
            num_generations: 进化代数
            bounds: 变量边界 [(min, max), ...]
            use_surrogate_for_routing: 是否使用代理模型进行动态路由决策
            
        Returns:
            HQAS优化结果字典
        """
        if not HAS_HQAS:
            self.logger.error("HQAS module not available")
            return None
        
        try:
            if use_surrogate_for_routing:
                should_offload, prediction = self.should_offload_to_quantum(
                    num_variables=num_variables,
                )
                
                if not should_offload:
                    self.logger.info(
                        f"Surrogate model recommends classical optimization. "
                        f"Net speedup={prediction.net_speedup:.2f}x if prediction else 'N/A' < "
                        f"threshold={self.config.surrogate_model.offload_threshold}x"
                    )
                    return self._solve_with_classical_ea(
                        fitness_function, num_variables, num_generations, bounds
                    )
                else:
                    self.logger.info(
                        f"Surrogate model recommends quantum acceleration. "
                        f"Net speedup={prediction.net_speedup:.2f}x > "
                        f"threshold={self.config.surrogate_model.offload_threshold}x"
                    )
            
            self.logger.info(
                f"Starting HQAS optimization with {self.config.hqas.num_qubits} qubits, "
                f"{self.config.hqas.num_layers} layers"
            )
            
            if self.hqas_optimizer is None:
                circuit_type_map = {
                    "hardware_efficient": CircuitType.HARDWARE_EFFICIENT,
                    "entanglement_specific": CircuitType.ENTANGLEMENT_SPECIFIC,
                    "phase_estimation": CircuitType.PHASE_ESTIMATION,
                    "custom": CircuitType.CUSTOM,
                }
                circuit_type = circuit_type_map.get(
                    self.config.hqas.circuit_type,
                    CircuitType.ENTANGLEMENT_SPECIFIC
                )
                
                self.hqas_optimizer = HQAS(
                    num_qubits=self.config.hqas.num_qubits,
                    num_layers=self.config.hqas.num_layers,
                    circuit_type=circuit_type,
                    mutation_rate=self.config.hqas.mutation_rate,
                    crossover_rate=self.config.hqas.crossover_rate,
                    population_size=self.config.hqas.population_size,
                    num_elites=self.config.hqas.num_elites,
                    use_quantum_mutation=self.config.hqas.use_quantum_mutation,
                    use_quantum_selection=self.config.hqas.use_quantum_selection,
                    logger=self.logger
                )
            
            self.hqas_optimizer.initialize_population(
                num_variables=num_variables,
                bounds=bounds,
            )
            
            result = self.hqas_optimizer.evolve(
                num_generations=num_generations,
                fitness_function=fitness_function,
            )
            
            best_ind, best_fitness = self.hqas_optimizer.get_best_individual()
            
            self.logger.info(
                f"HQAS optimization complete: best_fitness={best_fitness:.6f}"
            )
            
            hqas_stats = self.hqas_optimizer.get_statistics()
            
            return {
                "solver": "HQAS",
                "best_individual": best_ind,
                "best_fitness": best_fitness,
                "generation": result.get("generation", num_generations),
                "best_fitness_history": result.get("best_fitness_history", []),
                "avg_fitness_history": result.get("avg_fitness_history", []),
                "hqas_statistics": hqas_stats,
                "num_qubits": self.config.hqas.num_qubits,
                "num_layers": self.config.hqas.num_layers,
                "circuit_type": self.config.hqas.circuit_type,
            }
            
        except Exception as e:
            self.logger.error(f"HQAS optimization failed: {e}", exc_info=True)
            return None
    
    def _solve_with_classical_ea(self,
                                  fitness_function: Callable[[np.ndarray], float],
                                  num_variables: int,
                                  num_generations: int,
                                  bounds: Optional[List[Tuple[float, float]]] = None) -> Dict[str, Any]:
        """经典进化算法作为备选方案。"""
        self.logger.info("Using classical evolutionary algorithm (backup)")
        
        if bounds is None:
            bounds = [(0.0, 1.0)] * num_variables
        
        population_size = 100
        population = []
        for _ in range(population_size):
            ind = np.array([
                np.random.uniform(low, high)
                for low, high in bounds
            ])
            population.append(ind)
        
        best_fitness_history = []
        avg_fitness_history = []
        
        best_individual = None
        best_fitness = float('inf')
        
        for gen in range(num_generations):
            fitnesses = [fitness_function(ind) for ind in population]
            
            current_best = min(fitnesses)
            current_avg = np.mean(fitnesses)
            best_fitness_history.append(current_best)
            avg_fitness_history.append(current_avg)
            
            if current_best < best_fitness:
                best_fitness = current_best
                best_individual = population[np.argmin(fitnesses)].copy()
            
            sorted_indices = np.argsort(fitnesses)
            elites = [population[i].copy() for i in sorted_indices[:5]]
            
            new_population = elites.copy()
            
            while len(new_population) < population_size:
                parent1_idx = np.random.choice(sorted_indices[:20])
                parent2_idx = np.random.choice(sorted_indices[:20])
                
                parent1 = population[parent1_idx]
                parent2 = population[parent2_idx]
                
                crossover_point = np.random.randint(1, num_variables)
                child = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
                
                mutation_mask = np.random.random(num_variables) < 0.1
                child[mutation_mask] += np.random.normal(0, 0.1, np.sum(mutation_mask))
                child = np.clip(child, 0, 1)
                
                new_population.append(child)
            
            population = new_population
        
        return {
            "solver": "Classical_EA",
            "best_individual": best_individual,
            "best_fitness": best_fitness,
            "generation": num_generations,
            "best_fitness_history": best_fitness_history,
            "avg_fitness_history": avg_fitness_history,
            "population_size": population_size,
        }
    
    def hqas_quantum_mutation(self,
                               parent: np.ndarray,
                               use_quantum_entanglement: bool = True) -> np.ndarray:
        """
        使用HQAS量子变异算子进行变异。
        
        核心创新：
        - 使用变分量子电路生成非高斯变异分布
        - 量子纠缠建模变量间的相关性
        - 直接嵌入经典进化算法框架
        
        与经典变异的区别：
        - 经典高斯变异：单峰、对称、变量独立
        - 量子变异：多峰、非对称、变量间有量子关联
        
        Args:
            parent: 父代个体
            use_quantum_entanglement: 是否使用量子纠缠
            
        Returns:
            变异后的子代个体
        """
        if not HAS_HQAS or not self.hqas_optimizer:
            offspring = parent + np.random.normal(0, 0.1, len(parent))
            return np.clip(offspring, 0, 1)
        
        try:
            if self.hqas_optimizer._mutation_operator:
                offspring = self.hqas_optimizer._mutation_operator.mutate(
                    parent,
                    use_quantum=use_quantum_entanglement,
                )
                return offspring
            else:
                offspring = parent + np.random.normal(0, 0.1, len(parent))
                return np.clip(offspring, 0, 1)
                
        except Exception as e:
            self.logger.error(f"HQAS quantum mutation failed: {e}")
            offspring = parent + np.random.normal(0, 0.1, len(parent))
            return np.clip(offspring, 0, 1)
    
    def get_hqas_statistics(self) -> Dict[str, Any]:
        """获取HQAS统计信息。"""
        if not self.hqas_optimizer:
            return {}
        return self.hqas_optimizer.get_statistics()
    
    # =========================================================================
    # EEE数据 (经济-环境-效能) 方法
    # =========================================================================
    
    def get_current_eee_state(self) -> Optional[Any]:
        """
        获取当前的经济-环境-效能状态。
        
        这是"全生命周期成本最优"决策的基础数据：
        - 经济维度：实时电价、峰谷时段
        - 环境维度：碳排放因子、可再生能源占比
        - 合规维度：数据敏感度、合规要求
        """
        if not self.eee_data_manager:
            return None
        
        return self.eee_data_manager.get_current_state()
    
    def get_electricity_price(self) -> Optional[Dict[str, Any]]:
        """
        获取当前电价信息（长春当地实时电价）。
        
        经济维度的核心数据：
        - 当前电价 (yuan/kWh)
        - 是否为峰时电价
        - 未来1小时/24小时电价预测
        """
        state = self.get_current_eee_state()
        if state is None or state.electricity is None:
            return None
        
        elec = state.electricity
        return {
            'price_per_kwh': elec.price_per_kwh,
            'price_std': elec.price_per_kwh_std,
            'is_peak_hour': elec.is_peak_hour,
            'peak_multiplier': elec.peak_price_multiplier,
            'forecast_1h': elec.forecast_1h,
            'forecast_24h': elec.forecast_24h,
            'region': elec.grid_region,
        }
    
    def get_carbon_emission_info(self) -> Optional[Dict[str, Any]]:
        """
        获取碳排放信息。
        
        环境维度的核心数据：
        - 碳排放强度 (g CO2/kWh)
        - 能源结构
        - 可再生能源占比
        - 碳税成本
        """
        state = self.get_current_eee_state()
        if state is None or state.carbon is None:
            return None
        
        carbon = state.carbon
        
        energy_mix_dict = {}
        for source, ratio in carbon.energy_source_mix.items():
            energy_mix_dict[source.value] = ratio
        
        return {
            'carbon_intensity_g_per_kwh': carbon.carbon_intensity_g_per_kwh,
            'energy_source_mix': energy_mix_dict,
            'renewable_energy_ratio': carbon.renewable_energy_ratio,
            'carbon_tax_per_ton': carbon.carbon_tax_per_ton,
            'region': carbon.region,
        }
    
    def get_compliance_info(self) -> Optional[Dict[str, Any]]:
        """
        获取合规性信息。
        
        合规维度的核心数据：
        - 数据敏感度等级
        - 合规要求等级
        - 数据传输限制
        - 合规成本因子
        """
        state = self.get_current_eee_state()
        if state is None or state.compliance is None:
            return None
        
        comp = state.compliance
        return {
            'data_sensitivity_level': comp.data_sensitivity_level.value,
            'compliance_requirement_level': comp.compliance_requirement_level.value,
            'cross_border_transfer_allowed': comp.cross_border_transfer_allowed,
            'data_residency_required': comp.data_residency_required,
            'privacy_impact_score': comp.privacy_impact_score,
            'regulatory_constraints': comp.regulatory_constraints,
            'compliance_cost_factor': comp.estimated_compliance_cost_factor,
        }
    
    def calculate_estimated_cost(
        self,
        runtime_seconds: float,
        power_watts: float = 200.0,
        data_transfer_gb: float = 0.1,
    ) -> Optional[Dict[str, float]]:
        """
        计算任务的估计全生命周期成本。
        
        这是"算得划不划算"决策的核心计算：
        
        总成本 = 经济成本 + 环境成本 + 合规成本
        
        经济成本 = 电价 × 能耗
        环境成本 = 碳排放强度 × 碳税 × 能耗
        合规成本 = (基础成本 × 合规成本因子) - 基础成本
        
        Args:
            runtime_seconds: 任务运行时间（秒）
            power_watts: 功率（瓦）
            data_transfer_gb: 数据传输量（GB）
            
        Returns:
            成本分解字典，包括：
            - total_cost: 总成本
            - electricity_cost: 电费
            - carbon_cost: 碳排放成本
            - compliance_cost: 合规成本
            - energy_consumption_kwh: 能耗（kWh）
        """
        if not self.eee_data_manager:
            return None
        
        return self.eee_data_manager.calculate_cost_estimate(
            runtime_seconds=runtime_seconds,
            power_watts=power_watts,
            data_transfer_gb=data_transfer_gb,
        )
    
    def get_eee_statistics(self) -> Dict[str, Any]:
        """获取EEE数据模块统计信息。"""
        if not self.eee_data_manager:
            return {}
        
        return self.eee_data_manager.get_statistics()
    
    # =========================================================================
    # RL编排 (强化学习算力编排) 方法
    # =========================================================================
    
    def train_orchestration_agent(
        self,
        total_timesteps: int = 10000,
        progress_bar: bool = False,
    ) -> Dict[str, Any]:
        """
        训练强化学习编排代理。
        
        这是"全生命周期成本最优"的核心学习过程：
        
        状态空间 (State Space):
        - 经济特征：电价、峰谷、预测
        - 环境特征：碳排放强度、绿电占比、碳税
        - 合规特征：数据敏感度、合规成本
        - 效能特征：硬件状态、加速比预测
        - 问题特征：问题规模、复杂度
        
        动作空间 (Action Space):
        - 0: 仅经典CPU执行
        - 1: 仅量子协处理器执行
        - 2: 经典+量子混合执行
        - 3: 延迟执行（等待电价下降）
        
        奖励函数 (Reward Function):
        - 负向奖励：经济成本、环境成本、合规成本
        - 正向奖励：效能（速度）、成功完成、SLA满足
        
        动态权重调整：
        - 根据实时数据动态调整各维度权重
        - 电价高 → 经济权重增加
        - 碳排放高 → 环境权重增加
        - 数据敏感 → 合规权重增加
        
        Args:
            total_timesteps: 总训练步数
            progress_bar: 是否显示进度条
            
        Returns:
            训练结果字典
        """
        if not HAS_RL_ORCHESTRATION or not self.rl_orchestration_agent:
            self.logger.warning(
                "RL Orchestration not available. "
                "Install stable-baselines3 for full RL capability."
            )
            return {
                'status': 'not_available',
                'reason': 'stable_baselines3 not installed or RL module not initialized',
            }
        
        try:
            result = self.rl_orchestration_agent.train(
                total_timesteps=total_timesteps,
                progress_bar=progress_bar,
            )
            
            self.logger.info(f"Orchestration agent training completed: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to train orchestration agent: {e}", exc_info=True)
            return {
                'status': 'error',
                'error': str(e),
            }
    
    def orchestrate_task(
        self,
        num_variables: int,
        num_objectives: int = 1,
        num_constraints: int = 0,
        problem_complexity: float = 0.5,
        expected_runtime_classical_ms: Optional[float] = None,
        expected_runtime_quantum_ms: Optional[float] = None,
        use_rl: bool = True,
    ) -> Dict[str, Any]:
        """
        对任务进行智能算力编排决策。
        
        这是从"加速比预测"到"全生命周期成本最优"的战略升级的核心方法：
        
        原方法（仅加速比预测）：
            if num_variables > threshold:
                量子执行
            else:
                经典执行
        
        新方法（全生命周期成本最优）：
            1. 收集EEE状态：
               - 经济：当前电价（是峰时吗？）
               - 环境：碳排放强度（高碳排放时段？）
               - 合规：数据敏感度（是否需要数据驻留？）
            
            2. RL代理预测最优动作：
               - 状态 = [电价, 碳排放, 合规性, 硬件状态, 问题特征]
               - 动作 = RL代理.predict(状态)
            
            3. 决策逻辑：
               - 动作0 (经典): 电价高但量子也不划算
               - 动作1 (量子): 量子净收益 > 经典净收益
               - 动作2 (混合): 部分卸载到量子
               - 动作3 (延迟): 当前电价太高，等待谷时
            
            4. 成本-收益分析：
               经典成本 = 经典时间 × 功耗 × 电价 + 碳税 + 合规成本
               量子成本 = 量子时间 × 功耗 × 电价 + 碳税 + 合规成本 + 通信开销
               净收益 = 经典成本 - 量子成本（如果量子更快）
        
        Args:
            num_variables: 变量数量
            num_objectives: 目标数量
            num_constraints: 约束数量
            problem_complexity: 问题复杂度 (0-1)
            expected_runtime_classical_ms: 预期经典运行时间
            expected_runtime_quantum_ms: 预期量子运行时间
            use_rl: 是否使用RL代理（False使用启发式）
            
        Returns:
            编排决策字典，包含：
            - selected_backend: 选择的后端
            - action: 动作编号
            - action_source: 决策来源 ('rl_model', 'heuristic')
            - cost_estimate: 成本估计
            - eee_state: 决策时的EEE状态
            - weights: 决策使用的权重
        """
        eee_state = self.get_current_eee_state()
        
        if expected_runtime_classical_ms is None:
            expected_runtime_classical_ms = float(num_variables * 100)
        if expected_runtime_quantum_ms is None:
            expected_runtime_quantum_ms = float(num_variables * 10)
        
        task_info = {
            'num_variables': num_variables,
            'num_objectives': num_objectives,
            'num_constraints': num_constraints,
            'problem_complexity': problem_complexity,
            'expected_runtime_classical_ms': expected_runtime_classical_ms,
            'expected_runtime_quantum_ms': expected_runtime_quantum_ms,
        }
        
        if use_rl and HAS_RL_ORCHESTRATION and self.rl_orchestration_agent:
            if self.rl_orchestration_env:
                self.rl_orchestration_env._task_queue = [task_info]
                
                observation, _ = self.rl_orchestration_env.reset()
                
                action, info = self.rl_orchestration_agent.predict(
                    observation,
                    deterministic=True,
                )
                
                orchestration_action = OrchestrationAction.from_discrete(action)
                
                self.logger.info(
                    f"RL Orchestration decision: action={action} ({orchestration_action.backend.value}), "
                    f"source={info.get('source', 'unknown')}"
                )
                
                return self._build_orchestration_result(
                    orchestration_action=orchestration_action,
                    action_source=info.get('source', 'rl_model'),
                    task_info=task_info,
                    eee_state=eee_state,
                )
        
        self.logger.info("Using heuristic orchestration (RL not available or disabled)")
        
        orchestration_action = self._heuristic_orchestration(
            num_variables=num_variables,
            eee_state=eee_state,
        )
        
        return self._build_orchestration_result(
            orchestration_action=orchestration_action,
            action_source='heuristic',
            task_info=task_info,
            eee_state=eee_state,
        )
    
    def _heuristic_orchestration(
        self,
        num_variables: int,
        eee_state: Optional[Any],
    ) -> OrchestrationAction:
        """
        启发式编排决策（作为RL的后备方案）。
        
        决策逻辑：
        1. 如果电价 > 阈值且非紧急任务 → 延迟执行
        2. 如果碳排放强度高 → 优先使用绿电时段或经典（如果量子功耗高）
        3. 如果数据敏感度高 → 优先使用经典（数据驻留要求）
        4. 如果问题规模大 → 考虑量子（如果净收益为正）
        """
        if eee_state is None:
            if num_variables > 20:
                return OrchestrationAction(backend=ComputeBackend.QUANTUM_ONLY)
            else:
                return OrchestrationAction(backend=ComputeBackend.CLASSICAL_ONLY)
        
        should_delay = False
        
        if eee_state.electricity:
            elec = eee_state.electricity
            if elec.is_peak_hour and elec.price_per_kwh > 0.7:
                should_delay = True
        
        if eee_state.carbon:
            carbon = eee_state.carbon
            if carbon.carbon_intensity_g_per_kwh > 600:
                if carbon.renewable_energy_ratio < 0.2:
                    should_delay = True
        
        quantum_beneficial = num_variables > 30
        
        if eee_state.compliance:
            comp = eee_state.compliance
            sensitivity = comp.data_sensitivity_level
            if sensitivity in [ComplianceLevel.HIGH, ComplianceLevel.CRITICAL]:
                quantum_beneficial = False
        
        if should_delay and num_variables < 50:
            return OrchestrationAction(backend=ComputeBackend.DELAY_EXECUTION)
        
        if quantum_beneficial:
            if num_variables > 100:
                return OrchestrationAction(backend=ComputeBackend.HYBRID)
            else:
                return OrchestrationAction(backend=ComputeBackend.QUANTUM_ONLY)
        else:
            return OrchestrationAction(backend=ComputeBackend.CLASSICAL_ONLY)
    
    def _build_orchestration_result(
        self,
        orchestration_action: OrchestrationAction,
        action_source: str,
        task_info: Dict[str, Any],
        eee_state: Optional[Any],
    ) -> Dict[str, Any]:
        """构建编排决策结果。"""
        num_vars = task_info.get('num_variables', 0)
        
        runtime_map = {
            ComputeBackend.CLASSICAL_ONLY: num_vars * 0.1,
            ComputeBackend.QUANTUM_ONLY: num_vars * 0.05,
            ComputeBackend.HYBRID: num_vars * 0.03,
            ComputeBackend.DELAY_EXECUTION: num_vars * 0.01,
        }
        
        runtime_seconds = runtime_map.get(orchestration_action.backend, num_vars * 0.1)
        
        power_map = {
            ComputeBackend.CLASSICAL_ONLY: 100.0,
            ComputeBackend.QUANTUM_ONLY: 500.0,
            ComputeBackend.HYBRID: 300.0,
            ComputeBackend.DELAY_EXECUTION: 50.0,
        }
        
        power_watts = power_map.get(orchestration_action.backend, 100.0)
        
        cost_estimate = self.calculate_estimated_cost(
            runtime_seconds=runtime_seconds,
            power_watts=power_watts,
        )
        
        weights = None
        if self._orchestration_weights:
            weights = self._orchestration_weights.to_dict()
        
        return {
            'selected_backend': orchestration_action.backend.value,
            'action': orchestration_action.to_discrete(),
            'action_source': action_source,
            'backend_details': {
                'CLASSICAL_ONLY': '仅经典CPU执行 - 数据驻留、低功耗',
                'QUANTUM_ONLY': '仅量子协处理器 - 高维加速',
                'HYBRID': '经典+量子混合 - 分段优化',
                'DELAY_EXECUTION': '延迟执行 - 等待电价/碳排放下降',
            }.get(orchestration_action.backend.value, 'Unknown'),
            'cost_estimate': cost_estimate,
            'task_info': task_info,
            'weights': weights,
            'recommendation': self._get_recommendation(
                orchestration_action.backend,
                eee_state,
                cost_estimate,
            ),
        }
    
    def _get_recommendation(
        self,
        backend: ComputeBackend,
        eee_state: Optional[Any],
        cost_estimate: Optional[Dict[str, float]],
    ) -> str:
        """生成人类可读的推荐说明。"""
        base_recommendation = {
            ComputeBackend.CLASSICAL_ONLY: "推荐使用经典CPU执行。",
            ComputeBackend.QUANTUM_ONLY: "推荐使用量子协处理器加速。",
            ComputeBackend.HYBRID: "推荐使用经典+量子混合执行。",
            ComputeBackend.DELAY_EXECUTION: "建议延迟执行，等待更优的电价和碳排放条件。",
        }.get(backend, "未知决策")
        
        details = []
        
        if eee_state:
            if eee_state.electricity:
                elec = eee_state.electricity
                peak_text = "（峰时电价）" if elec.is_peak_hour else "（谷时电价）"
                details.append(f"当前电价: {elec.price_per_kwh:.3f} 元/kWh {peak_text}")
            
            if eee_state.carbon:
                carbon = eee_state.carbon
                details.append(f"碳排放强度: {carbon.carbon_intensity_g_per_kwh:.0f} g CO2/kWh")
                details.append(f"可再生能源占比: {carbon.renewable_energy_ratio:.1%}")
            
            if eee_state.compliance:
                comp = eee_state.compliance
                details.append(f"数据敏感度: {comp.data_sensitivity_level.value}")
        
        if cost_estimate:
            total = cost_estimate.get('total_cost', 0)
            details.append(f"估计总成本: {total:.4f} 元")
        
        if details:
            return base_recommendation + "\n  " + "\n  ".join(details)
        
        return base_recommendation
    
    def get_orchestration_weights(self) -> Optional[Dict[str, float]]:
        """获取当前编排权重（经济-环境-效能-合规）。"""
        if self._orchestration_weights:
            return self._orchestration_weights.to_dict()
        return None
    
    def update_orchestration_weights(
        self,
        economic_weight: Optional[float] = None,
        environmental_weight: Optional[float] = None,
        compliance_weight: Optional[float] = None,
        efficiency_weight: Optional[float] = None,
    ):
        """手动更新编排权重。"""
        if self._orchestration_weights is None:
            self._orchestration_weights = OrchestrationWeights()
        
        if economic_weight is not None:
            self._orchestration_weights.economic_weight = economic_weight
        if environmental_weight is not None:
            self._orchestration_weights.environmental_weight = environmental_weight
        if compliance_weight is not None:
            self._orchestration_weights.compliance_weight = compliance_weight
        if efficiency_weight is not None:
            self._orchestration_weights.efficiency_weight = efficiency_weight
        
        self._orchestration_weights.normalize()
        
        self.logger.info(f"Updated orchestration weights: {self._orchestration_weights.to_dict()}")
    
    def get_rl_orchestration_statistics(self) -> Dict[str, Any]:
        """获取RL编排模块统计信息。"""
        stats = {
            'has_rl_orchestration': HAS_RL_ORCHESTRATION,
            'has_agent': self.rl_orchestration_agent is not None,
            'has_env': self.rl_orchestration_env is not None,
            'has_eee_data': self.eee_data_manager is not None,
        }
        
        if self.rl_orchestration_env:
            env_stats = self.rl_orchestration_env.get_statistics()
            stats['env_statistics'] = env_stats
        
        if self._orchestration_weights:
            stats['weights'] = self._orchestration_weights.to_dict()
        
        return stats
