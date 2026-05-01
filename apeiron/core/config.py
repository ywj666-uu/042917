import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional, List
from copy import deepcopy
from enum import Enum

from ..rl_optimizer.config import RLOptimizerConfig


class IndustryType(str, Enum):
    AUTOMOTIVE = "automotive"
    RAILWAY = "railway"
    OPTOELECTRONIC = "optoelectronic"
    BIOMEDICAL = "biomedical"
    AGRICULTURE = "agriculture"
    GENERAL = "general"


class CausalConstraint(str, Enum):
    STRICT = "strict"
    LOOSE = "loose"
    NONE = "none"


class TrainingPhase(str, Enum):
    EXPLORATION = "exploration"
    COMPETITION = "competition"
    COOPERATION = "cooperation"
    DEPLOYMENT = "deployment"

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
class EEEDataConfig:
    region: str = "changchun"
    provider_type: str = "mock"
    
    update_interval_ms: float = 5000.0
    enable_monitoring: bool = True
    
    base_electricity_price: float = 0.45
    peak_price_multiplier: float = 2.0
    
    base_carbon_intensity: float = 480.0
    carbon_tax_per_ton: float = 50.0
    
    default_compliance_level: str = "medium"
    
    max_history_size: int = 10000
    logging_enabled: bool = True


@dataclass
class RLOrchestrationConfig:
    enabled: bool = True
    
    algorithm: str = "PPO"
    learning_rate: float = 3e-4
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    
    total_timesteps: int = 10000
    max_steps_per_episode: int = 100
    
    economic_weight: float = 0.35
    environmental_weight: float = 0.25
    compliance_weight: float = 0.20
    efficiency_weight: float = 0.20
    
    enable_dynamic_weight_adjustment: bool = True
    weight_learning_rate: float = 0.01
    weight_momentum: float = 0.9
    
    use_heuristic_fallback: bool = True
    
    auto_save_path: Optional[str] = None
    auto_load_path: Optional[str] = None
    
    logging_enabled: bool = True
    verbose: int = 1


@dataclass
class IndustrialMetaverseConfig:
    enabled: bool = True
    
    platform_name: str = "changchun_industrial_metaverse"
    region: str = "changchun"
    industry_type: IndustryType = IndustryType.AUTOMOTIVE
    
    update_interval_ms: float = 1000.0
    data_buffer_size: int = 10000
    enable_real_time_sync: bool = True
    enable_prediction: bool = True
    
    mqtt_broker: Optional[str] = None
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "industrial/"
    mqtt_username: Optional[str] = None
    mqtt_password: Optional[str] = None
    
    opcua_endpoint: Optional[str] = None
    opcua_username: Optional[str] = None
    opcua_password: Optional[str] = None
    
    http_api_endpoint: Optional[str] = None
    http_api_token: Optional[str] = None
    
    websocket_endpoint: Optional[str] = None
    
    energy_monitoring_enabled: bool = True
    load_monitoring_enabled: bool = True
    equipment_health_enabled: bool = True
    environment_monitoring_enabled: bool = True
    
    anomaly_detection_enabled: bool = True
    anomaly_threshold_std: float = 3.0
    
    prediction_horizon_minutes: int = 60
    failure_prediction_enabled: bool = True
    price_peak_prediction_enabled: bool = True
    
    use_mock_adapter: bool = True
    
    logging_enabled: bool = True
    persist_to_disk: bool = False
    persistence_path: str = "./industrial_metaverse_data"
    
    spacetime_latent_enabled: bool = True
    causal_timestamp_alignment: bool = True
    causal_constraint: CausalConstraint = CausalConstraint.STRICT
    max_time_drift_us: int = 10000
    
    geographic_baseline_enabled: bool = True
    friday_peak_analysis_enabled: bool = True
    grid_load_convolution_enabled: bool = True
    
    reference_timestamp: Optional[float] = None
    reference_date: str = "2026-05-01"


@dataclass
class MADDPGConfig:
    enabled: bool = True
    
    num_agents: int = 3
    obs_dim_per_agent: int = 64
    action_dim_per_agent: int = 16
    global_obs_dim: int = 128
    
    initial_training_phase: TrainingPhase = TrainingPhase.EXPLORATION
    
    lr_actor: float = 1e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 100000
    
    hidden_dims_actor: List[int] = field(default_factory=lambda: [256, 128, 64])
    hidden_dims_critic: List[int] = field(default_factory=lambda: [512, 256, 128])
    action_scale: float = 1.0
    
    exploration_noise_std: float = 0.1
    exploration_decay: float = 0.9995
    
    enable_adversarial_training: bool = True
    adversarial_intensity: float = 0.3
    
    enable_what_if_analysis: bool = True
    what_if_horizon_minutes: int = 60
    
    auto_save_interval: int = 1000
    auto_save_path: Optional[str] = None
    auto_load_path: Optional[str] = None
    
    use_heuristic_fallback: bool = True
    
    logging_enabled: bool = True
    verbose: int = 1


@dataclass
class SurrogateModelConfig:
    use_torch: bool = True
    
    hw_feature_dim: int = 15
    problem_feature_dim: int = 10
    hidden_dims: List[int] = field(default_factory=lambda: [128, 64, 32])
    dropout_rate: float = 0.2
    
    offload_threshold: float = 1.05
    confidence_threshold: float = 0.6
    
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs_per_update: int = 10
    
    enable_hardware_monitoring: bool = True
    hardware_update_interval_ms: float = 1000.0
    
    max_history_size: int = 10000
    
    logging_enabled: bool = True


@dataclass
class HQASConfig:
    num_qubits: int = 4
    num_layers: int = 2
    circuit_type: str = "entanglement_specific"
    
    mutation_rate: float = 0.1
    crossover_rate: float = 0.7
    population_size: int = 100
    num_elites: int = 5
    
    use_quantum_mutation: bool = True
    use_quantum_selection: bool = False
    
    quantum_mutation_fraction: float = 0.3
    quantum_selection_fraction: float = 0.2
    
    enable_quantum_entanglement: bool = True
    entanglement_strength: float = 0.5
    
    learning_rate: float = 0.01
    update_frequency: int = 10
    
    use_hqas_instead_of_qaoa: bool = True
    
    logging_enabled: bool = True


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
class DigitalTwinConfig:
    data_buffer_size: int = 1000
    update_interval_ms: float = 100.0
    enable_anomaly_detection: bool = True
    enable_automatic_calibration: bool = True
    anomaly_threshold_std: float = 3.0
    max_missing_readings: int = 5
    model_correction_factor: float = 0.1
    wear_estimation_enabled: bool = True
    temperature_compensation_enabled: bool = True
    reference_temperature: float = 25.0
    logging_enabled: bool = True
    persist_to_disk: bool = False
    persistence_path: str = "./digital_twin_data"
    
    mqtt_broker: Optional[str] = None
    mqtt_port: int = 1883
    mqtt_topic: str = "apeiron/sensors/#"
    mqtt_username: Optional[str] = None
    mqtt_password: Optional[str] = None
    
    websocket_url: Optional[str] = None


@dataclass
class CausalReasoningConfig:
    llm_provider: str = "mock"
    openai_model: str = "gpt-4-turbo-preview"
    anthropic_model: str = "claude-3-opus-20240229"
    local_model_path: str = ""
    
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    
    enable_auto_intervention: bool = True
    intervention_threshold: float = 0.7
    max_interventions_per_iteration: int = 3
    max_constraints_per_problem: int = 10
    
    enable_causal_graph_learning: bool = True
    causal_graph_update_frequency: int = 10
    
    enable_knowledge_graph: bool = True
    knowledge_graph_persist: bool = False
    
    max_history_length: int = 100
    temperature: float = 0.7
    max_tokens: int = 4096
    
    logging_enabled: bool = True


@dataclass
class QuantumAccelerationConfig:
    backend: str = "simulator"
    offload_strategy: str = "auto"
    
    dimension_threshold: int = 10
    population_threshold: int = 100
    
    qiskit_backend_name: str = "aer_simulator"
    ibm_token: Optional[str] = None
    
    num_qubits_default: int = 8
    num_layers_default: int = 3
    max_iterations_qaoa: int = 100
    max_iterations_vqe: int = 200
    
    enable_quantum_mutation: bool = True
    quantum_mutation_probability: float = 0.3
    enable_quantum_selection: bool = True
    quantum_selection_ratio: float = 0.2
    
    enable_adaptive_tuning: bool = True
    learning_rate_quantum: float = 0.01
    
    logging_enabled: bool = True
    profile_execution: bool = True
    persist_results: bool = False
    
    enabled: bool = True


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
    
    digital_twin: DigitalTwinConfig = field(default_factory=DigitalTwinConfig)
    causal_reasoning: CausalReasoningConfig = field(default_factory=CausalReasoningConfig)
    quantum_acceleration: QuantumAccelerationConfig = field(default_factory=QuantumAccelerationConfig)
    
    surrogate_model: SurrogateModelConfig = field(default_factory=SurrogateModelConfig)
    hqas: HQASConfig = field(default_factory=HQASConfig)
    
    eee_data: EEEDataConfig = field(default_factory=EEEDataConfig)
    rl_orchestration: RLOrchestrationConfig = field(default_factory=RLOrchestrationConfig)
    
    industrial_metaverse: IndustrialMetaverseConfig = field(default_factory=IndustrialMetaverseConfig)
    maddpg: MADDPGConfig = field(default_factory=MADDPGConfig)
    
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
        
        digital_twin = DigitalTwinConfig(**config_dict.get("digital_twin", {}))
        causal_reasoning = CausalReasoningConfig(**config_dict.get("causal_reasoning", {}))
        quantum_acceleration = QuantumAccelerationConfig(**config_dict.get("quantum_acceleration", {}))
        
        surrogate_model = SurrogateModelConfig(**config_dict.get("surrogate_model", {}))
        hqas = HQASConfig(**config_dict.get("hqas", {}))
        
        eee_data = EEEDataConfig(**config_dict.get("eee_data", {}))
        rl_orchestration = RLOrchestrationConfig(**config_dict.get("rl_orchestration", {}))
        
        industrial_metaverse_dict = config_dict.get("industrial_metaverse", {})
        if "industry_type" in industrial_metaverse_dict and isinstance(industrial_metaverse_dict["industry_type"], str):
            industrial_metaverse_dict["industry_type"] = IndustryType(industrial_metaverse_dict["industry_type"])
        industrial_metaverse = IndustrialMetaverseConfig(**industrial_metaverse_dict)
        
        maddpg_dict = config_dict.get("maddpg", {})
        if "initial_training_phase" in maddpg_dict and isinstance(maddpg_dict["initial_training_phase"], str):
            maddpg_dict["initial_training_phase"] = TrainingPhase(maddpg_dict["initial_training_phase"])
        maddpg = MADDPGConfig(**maddpg_dict)
        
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
            digital_twin=digital_twin,
            causal_reasoning=causal_reasoning,
            quantum_acceleration=quantum_acceleration,
            surrogate_model=surrogate_model,
            hqas=hqas,
            eee_data=eee_data,
            rl_orchestration=rl_orchestration,
            industrial_metaverse=industrial_metaverse,
            maddpg=maddpg,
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
        if self.quantum_acceleration.dimension_threshold < 2:
            raise ValueError("Quantum acceleration dimension threshold must be at least 2")
        if self.hqas.num_qubits < 2:
            raise ValueError("HQAS number of qubits must be at least 2")
        return True
