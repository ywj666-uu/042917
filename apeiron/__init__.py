from .core.engine import ApeironEngine, ExecutionResult
from .core.config import Configuration, RLOptimizerConfig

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

__all__ = [
    'ApeironEngine',
    'Configuration',
    'RLOptimizerConfig',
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

__version__ = '1.1.0'
