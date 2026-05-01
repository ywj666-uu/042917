from .core.engine import ApeironEngine, ExecutionResult
from .core.config import (
    Configuration,
    RLOptimizerConfig,
    DigitalTwinConfig,
    CausalReasoningConfig,
    QuantumAccelerationConfig,
    SurrogateModelConfig,
    HQASConfig,
    EEEDataConfig,
    RLOrchestrationConfig,
    IndustrialMetaverseConfig,
    MADDPGConfig,
    IndustryType,
    TrainingPhase,
)

from .rl_optimizer.engine import RLOptimizationEngine, ActiveSolver, RLSolution, TrainingStats
from .rl_optimizer.config import RLAlgorithm, ExplorationStrategy
from .rl_optimizer.agent import RLAgent
from .rl_optimizer.environment import ConstraintEnvironment
from .rl_optimizer.reward import ConstraintReward, AdaptiveRewardShaper

from .pluggable_constraints.interfaces import (
    ConstraintInterface,
    ConstraintResult,
    ConstraintMetadata,
    ConstraintParameter,
    ConstraintRegistry,
    ConstraintCategory,
    ConstraintType,
    register_constraint
)
from .pluggable_constraints.field_equations import (
    FieldEquation,
    PoissonEquation,
    HeatEquation,
    WaveEquation,
    MaxwellEquation,
    NavierStokesEquation
)
from .pluggable_constraints.simulation_data import (
    SimulationDataInterface,
    CSVDataInterface,
    JSONDataInterface,
    CFDDataInterface,
    FEADataInterface
)

try:
    from .pinn.config import (
        PINNConfig,
        PDEConfig,
        DesignObjective,
        MultiObjectiveProblem,
        OptimizationMode,
        PDEType,
        NetworkType,
        BoundaryConditionType,
        BoundaryConditionConfig,
        OptimizationConfig,
        AdaptiveWeightConfig,
        NSGA3Config,
        FusedConfig,
        VariableMapping
    )
    from .pinn.networks import (
        BasePINNNetwork,
        MLPNetwork,
        ResNetPINN,
        SIRENNetwork,
        FourierFeatureNetwork,
        AttentionPINN,
        SineActivation,
        ResidualBlock,
        AttentionBlock
    )
    from .pinn.physics import (
        PhysicsConstraint,
        PoissonConstraint,
        HeatEquationConstraint,
        WaveEquationConstraint,
        MaxwellEquationConstraint,
        NavierStokesConstraint,
        LinearElasticityConstraint,
        PhysicsLossCalculator,
        create_constraint
    )
    from .pinn.solver import (
        PINNSolution,
        PINNDesignParameters,
        CollocationPointGenerator,
        PINNSolver
    )
    HAS_PINN = True
except ImportError:
    HAS_PINN = False

try:
    from .nsga3 import (
        Individual,
        ParetoFront,
        NSGA3Result,
        ReferencePoint,
        ReferencePointGenerator,
        NSGA3Operators,
        NSGA3Algorithm
    )
    HAS_NSGA3 = True
except ImportError:
    HAS_NSGA3 = False

try:
    from .fused_optimizer import (
        DesignVariableMapper,
        AdaptiveWeightScheduler,
        ParetoGuidedPINNTrainer,
        FusedOptimizer,
        FusedOptimizationResult,
        FusionCycleResult
    )
    HAS_FUSED = True
except ImportError:
    HAS_FUSED = False

try:
    from .digital_twin import (
        DigitalTwinManager,
        DigitalTwinConfig as DigitalTwinModuleConfig,
        TwinState,
        SensorReading,
        DataQuality,
        SensorType,
        MQTTDataAdapter,
        WebSocketDataAdapter,
        CSVFileAdapter,
        MockSensorAdapter,
        DataCalibrator,
        AnomalyDetector,
        ModelCorrector,
        WearPredictor,
    )
    HAS_DIGITAL_TWIN = True
except ImportError:
    HAS_DIGITAL_TWIN = False

try:
    from .causal_reasoning import (
        CausalReasoningEngine,
        CausalReasoningConfig as CausalReasoningModuleConfig,
        CausalIntervention,
        InterventionType,
        OptimizationState,
        GeneratedConstraint,
        RewrittenObjective,
        CausalGraph,
        DesignPhase,
        CausalNode,
        CausalEdge,
        OpenAIProvider,
        AnthropicProvider,
        MockLLMProvider,
    )
    HAS_CAUSAL_REASONING = True
except ImportError:
    HAS_CAUSAL_REASONING = False

try:
    from .quantum_layer import (
        QuantumAccelerator,
        QuantumAccelerationConfig as QuantumAccelerationModuleConfig,
        QuantumBackend,
        QuantumAlgorithmType,
        OffloadStrategy,
        QuantumResult,
        QuantumTask,
        ClassicalSimulatorProvider,
        QiskitProvider,
        PaddleQuantumProvider,
        TaskRouter,
        QuantumEvolutionOperators,
    )
    HAS_QUANTUM_LAYER = True
except ImportError:
    HAS_QUANTUM_LAYER = False

try:
    from .surrogate_model import (
        SurrogateModelManager,
        SurrogateModelConfig as SurrogateModelModuleConfig,
        SurrogatePrediction,
        ProblemFeatures,
        QuantumHardwareState,
        HardwareStatus,
        HardwareMonitor,
        HistoricalPerformance,
    )
    HAS_SURROGATE_MODEL = True
except ImportError:
    HAS_SURROGATE_MODEL = False

try:
    from .hqas import (
        HQAS,
        HQASConfig as HQASModuleConfig,
        HQASMutationOperator,
        QuantumVariationGenerator,
        QuantumCircuitBuilder,
        CircuitType,
        VariationType,
        VariationDistribution,
    )
    HAS_HQAS = True
except ImportError:
    HAS_HQAS = False

try:
    from .eee_data import (
        EEEDataManager,
        EEEDataConfig as EEEDataModuleConfig,
        EEEState,
        ElectricityPriceData,
        CarbonEmissionData,
        ComplianceData,
        MockEEEDataProvider,
        ComplianceLevel,
        EnergySource,
    )
    HAS_EEE_DATA = True
except ImportError:
    HAS_EEE_DATA = False

try:
    from .rl_orchestration import (
        RLOrchestrationEnv,
        RLOrchestrationAgent,
        OrchestrationAction,
        OrchestrationWeights,
        OrchestrationResult,
        ComputeBackend,
        HAS_STABLE_BASELINES,
    )
    HAS_RL_ORCHESTRATION = True
except ImportError:
    HAS_RL_ORCHESTRATION = False

try:
    from .industrial_metaverse import (
        IndustryType as IndustryTypeEnum,
        DataCategory,
        EquipmentHealth,
        AlertSeverity,
        EnergyConsumptionData,
        EquipmentLoadData,
        EquipmentStatusData,
        IndustrialMetaverseConfig as IndustrialMetaverseModuleConfig,
        BaseMetaverseAdapter,
        MockChangchunMetaverseAdapter,
        DataSynchronizer,
        EquipmentFailurePredictor,
        PricePeakPredictor,
        IndustrialMetaverseManager,
        HAS_INDUSTRIAL_METAVERSE,
    )
    HAS_INDUSTRIAL_METAVERSE = True
except ImportError:
    HAS_INDUSTRIAL_METAVERSE = False

try:
    from .maddpg_orchestration import (
        AgentType,
        TrainingPhase as TrainingPhaseEnum,
        AgentObservation,
        AgentAction,
        AgentReward,
        WhatIfScenario,
        MADDPGAgent,
        WhatIfAnalyzer,
        MADDPGOrchestrationEngine,
        HAS_TORCH,
        HAS_MADDPG,
    )
    HAS_MADDPG_ORCHESTRATION = True
except ImportError:
    HAS_MADDPG_ORCHESTRATION = False

__all__ = [
    'ApeironEngine',
    'Configuration',
    'RLOptimizerConfig',
    'DigitalTwinConfig',
    'CausalReasoningConfig',
    'QuantumAccelerationConfig',
    'SurrogateModelConfig',
    'HQASConfig',
    'EEEDataConfig',
    'RLOrchestrationConfig',
    'IndustrialMetaverseConfig',
    'MADDPGConfig',
    'IndustryType',
    'TrainingPhase',
    'ExecutionResult',
    'RLOptimizationEngine',
    'ActiveSolver',
    'RLSolution',
    'TrainingStats',
    'RLAlgorithm',
    'ExplorationStrategy',
    'RLAgent',
    'ConstraintEnvironment',
    'ConstraintReward',
    'AdaptiveRewardShaper',
    'ConstraintInterface',
    'ConstraintResult',
    'ConstraintMetadata',
    'ConstraintParameter',
    'ConstraintRegistry',
    'ConstraintCategory',
    'ConstraintType',
    'register_constraint',
    'FieldEquation',
    'PoissonEquation',
    'HeatEquation',
    'WaveEquation',
    'MaxwellEquation',
    'NavierStokesEquation',
    'SimulationDataInterface',
    'CSVDataInterface',
    'JSONDataInterface',
    'CFDDataInterface',
    'FEADataInterface',
]

if HAS_PINN:
    __all__.extend([
        'PINNConfig',
        'PDEConfig',
        'DesignObjective',
        'MultiObjectiveProblem',
        'OptimizationMode',
        'PDEType',
        'NetworkType',
        'BoundaryConditionType',
        'BoundaryConditionConfig',
        'OptimizationConfig',
        'AdaptiveWeightConfig',
        'NSGA3Config',
        'FusedConfig',
        'VariableMapping',
        'BasePINNNetwork',
        'MLPNetwork',
        'ResNetPINN',
        'SIRENNetwork',
        'FourierFeatureNetwork',
        'AttentionPINN',
        'SineActivation',
        'ResidualBlock',
        'AttentionBlock',
        'PhysicsConstraint',
        'PoissonConstraint',
        'HeatEquationConstraint',
        'WaveEquationConstraint',
        'MaxwellEquationConstraint',
        'NavierStokesConstraint',
        'LinearElasticityConstraint',
        'PhysicsLossCalculator',
        'create_constraint',
        'PINNSolution',
        'PINNDesignParameters',
        'CollocationPointGenerator',
        'PINNSolver',
    ])

if HAS_NSGA3:
    __all__.extend([
        'Individual',
        'ParetoFront',
        'NSGA3Result',
        'ReferencePoint',
        'ReferencePointGenerator',
        'NSGA3Operators',
        'NSGA3Algorithm',
    ])

if HAS_FUSED:
    __all__.extend([
        'DesignVariableMapper',
        'AdaptiveWeightScheduler',
        'ParetoGuidedPINNTrainer',
        'FusedOptimizer',
        'FusedOptimizationResult',
        'FusionCycleResult',
    ])

if HAS_DIGITAL_TWIN:
    __all__.extend([
        'DigitalTwinManager',
        'DigitalTwinConfig',
        'TwinState',
        'SensorReading',
        'DataQuality',
        'SensorType',
        'MQTTDataAdapter',
        'WebSocketDataAdapter',
        'CSVFileAdapter',
        'MockSensorAdapter',
        'DataCalibrator',
        'AnomalyDetector',
        'ModelCorrector',
        'WearPredictor',
    ])

if HAS_CAUSAL_REASONING:
    __all__.extend([
        'CausalReasoningEngine',
        'CausalReasoningConfig',
        'CausalIntervention',
        'InterventionType',
        'OptimizationState',
        'GeneratedConstraint',
        'RewrittenObjective',
        'CausalGraph',
        'DesignPhase',
        'CausalNode',
        'CausalEdge',
        'OpenAIProvider',
        'AnthropicProvider',
        'MockLLMProvider',
    ])

if HAS_QUANTUM_LAYER:
    __all__.extend([
        'QuantumAccelerator',
        'QuantumAccelerationConfig',
        'QuantumBackend',
        'QuantumAlgorithmType',
        'OffloadStrategy',
        'QuantumResult',
        'QuantumTask',
        'ClassicalSimulatorProvider',
        'QiskitProvider',
        'PaddleQuantumProvider',
        'TaskRouter',
        'QuantumEvolutionOperators',
    ])

if HAS_SURROGATE_MODEL:
    __all__.extend([
        'SurrogateModelManager',
        'SurrogateModelConfig',
        'SurrogatePrediction',
        'ProblemFeatures',
        'QuantumHardwareState',
        'HardwareStatus',
        'HardwareMonitor',
        'HistoricalPerformance',
    ])

if HAS_HQAS:
    __all__.extend([
        'HQAS',
        'HQASConfig',
        'HQASMutationOperator',
        'QuantumVariationGenerator',
        'QuantumCircuitBuilder',
        'CircuitType',
        'VariationType',
        'VariationDistribution',
    ])

if HAS_EEE_DATA:
    __all__.extend([
        'EEEDataManager',
        'EEEDataConfig',
        'EEEState',
        'ElectricityPriceData',
        'CarbonEmissionData',
        'ComplianceData',
        'MockEEEDataProvider',
        'ComplianceLevel',
        'EnergySource',
    ])

if HAS_RL_ORCHESTRATION:
    __all__.extend([
        'RLOrchestrationEnv',
        'RLOrchestrationAgent',
        'OrchestrationAction',
        'OrchestrationWeights',
        'OrchestrationResult',
        'ComputeBackend',
        'HAS_STABLE_BASELINES',
    ])

if HAS_INDUSTRIAL_METAVERSE:
    __all__.extend([
        'IndustryType',
        'DataCategory',
        'EquipmentHealth',
        'AlertSeverity',
        'CausalConstraint',
        'SpacetimeLatentVars',
        'AlignedTimeSeries',
        'DynamicGeographicBaseline',
        'CausalTimestampReport',
        'EnergyConsumptionData',
        'EquipmentLoadData',
        'EquipmentStatusData',
        'IndustrialMetaverseConfig',
        'BaseMetaverseAdapter',
        'MockChangchunMetaverseAdapter',
        'SpacetimeLatentEncoder',
        'CausalTimestampAligner',
        'GeographicBaselineGenerator',
        'SpacetimeCausalInferenceEngine',
        'DataSynchronizer',
        'EquipmentFailurePredictor',
        'PricePeakPredictor',
        'IndustrialMetaverseManager',
        'HAS_INDUSTRIAL_METAVERSE',
        'HAS_SCIPY',
    ])

if HAS_MADDPG_ORCHESTRATION:
    __all__.extend([
        'AgentType',
        'TrainingPhase',
        'AgentObservation',
        'AgentAction',
        'AgentReward',
        'WhatIfScenario',
        'MADDPGAgent',
        'WhatIfAnalyzer',
        'MADDPGOrchestrationEngine',
        'HAS_TORCH',
        'HAS_MADDPG',
    ])

__version__ = '1.5.0'
