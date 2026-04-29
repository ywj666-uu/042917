import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional, List
from copy import deepcopy

from ..rl_optimizer.config import RLOptimizerConfig

try:
    from ..pinn.config import (
        PINNConfig as PINNConfigClass,
        NSGA3Config as NSGA3ConfigClass,
        FusedConfig as FusedConfigClass,
    )
    HAS_PINN_MODULES = True
except ImportError:
    HAS_PINN_MODULES = False
    PINNConfigClass = object
    NSGA3ConfigClass = object
    FusedConfigClass = object


@dataclass
class FeatureDistillationConfig:
    latent_dim: int = 64
    num_layers: int = 3
    dropout_rate: float = 0.1
    activation: str = "leaky_relu"
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    early_stopping_patience: int = 10


@dataclass
class TopologyConfig:
    max_layers: int = 10
    min_layers: int = 1
    layer_types: List[str] = field(default_factory=lambda: ["dense", "conv2d", "lstm", "gru", "attention"])
    max_neurons: int = 512
    min_neurons: int = 8
    mutation_rate: float = 0.2
    crossover_rate: float = 0.5
    population_size: int = 20


@dataclass
class QuantumOptimizerConfig:
    num_qubits: int = 8
    num_layers: int = 5
    learning_rate: float = 0.01
    epochs: int = 50
    temperature: float = 1.0
    noise_scale: float = 0.1
    use_quantum_annealing: bool = True


@dataclass
class LatentSpaceConfig:
    dimension: int = 128
    walk_steps: int = 100
    step_size: float = 0.1
    temperature: float = 1.0
    use_gpu: bool = True
    num_walkers: int = 10
    exploration_rate: float = 0.3


@dataclass
class CodeGenerationConfig:
    max_tokens: int = 1024
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    num_sequences: int = 3
    use_semantic_check: bool = True


@dataclass
class PhysicsConfig:
    constraint_types: List[str] = field(default_factory=lambda: ["structural", "energy", "stability"])
    safety_margin: float = 0.15
    max_iterations: int = 100
    tolerance: float = 1e-6


@dataclass
class Configuration:
    feature_distillation: FeatureDistillationConfig = field(default_factory=FeatureDistillationConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    quantum_optimizer: QuantumOptimizerConfig = field(default_factory=QuantumOptimizerConfig)
    latent_space: LatentSpaceConfig = field(default_factory=LatentSpaceConfig)
    code_generation: CodeGenerationConfig = field(default_factory=CodeGenerationConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    rl_optimizer: RLOptimizerConfig = field(default_factory=RLOptimizerConfig)
    
    pinn_config: Any = None
    nsga3_config: Any = None
    fused_config: Any = None
    
    random_seed: int = 42
    verbose: bool = True
    log_level: str = "INFO"
    
    def __post_init__(self):
        if HAS_PINN_MODULES:
            if self.pinn_config is None:
                self.pinn_config = PINNConfigClass()
            elif isinstance(self.pinn_config, dict):
                self.pinn_config = PINNConfigClass.from_dict(self.pinn_config)
            
            if self.nsga3_config is None:
                self.nsga3_config = NSGA3ConfigClass()
            elif isinstance(self.nsga3_config, dict):
                self.nsga3_config = NSGA3ConfigClass()
            
            if self.fused_config is None:
                self.fused_config = FusedConfigClass()
            elif isinstance(self.fused_config, dict):
                self.fused_config = FusedConfigClass()
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Configuration":
        feature_distillation = FeatureDistillationConfig(**config_dict.get("feature_distillation", {}))
        topology = TopologyConfig(**config_dict.get("topology", {}))
        quantum_optimizer = QuantumOptimizerConfig(**config_dict.get("quantum_optimizer", {}))
        latent_space = LatentSpaceConfig(**config_dict.get("latent_space", {}))
        code_generation = CodeGenerationConfig(**config_dict.get("code_generation", {}))
        physics = PhysicsConfig(**config_dict.get("physics", {}))
        rl_optimizer = RLOptimizerConfig.from_dict(config_dict.get("rl_optimizer", {}))
        
        pinn_config = config_dict.get("pinn_config")
        nsga3_config = config_dict.get("nsga3_config")
        fused_config = config_dict.get("fused_config")
        
        return cls(
            feature_distillation=feature_distillation,
            topology=topology,
            quantum_optimizer=quantum_optimizer,
            latent_space=latent_space,
            code_generation=code_generation,
            physics=physics,
            rl_optimizer=rl_optimizer,
            pinn_config=pinn_config,
            nsga3_config=nsga3_config,
            fused_config=fused_config,
            random_seed=config_dict.get("random_seed", 42),
            verbose=config_dict.get("verbose", True),
            log_level=config_dict.get("log_level", "INFO")
        )
    
    @classmethod
    def from_json(cls, file_path: str) -> "Configuration":
        with open(file_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_json(self, file_path: str) -> None:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    def validate(self) -> bool:
        if self.feature_distillation.latent_dim <= 0:
            raise ValueError("Latent dimension must be positive")
        if self.topology.max_layers < self.topology.min_layers:
            raise ValueError("Max layers cannot be less than min layers")
        if self.quantum_optimizer.num_qubits <= 0:
            raise ValueError("Number of qubits must be positive")
        if self.latent_space.dimension <= 0:
            raise ValueError("Latent space dimension must be positive")
        return True
