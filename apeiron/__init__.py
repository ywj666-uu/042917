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
    'FEADataInterface'
]
__version__ = '1.0.0'
