from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional


class RLAlgorithm(Enum):
    DQN = "dqn"
    PPO = "ppo"
    REINFORCE = "reinforce"
    ACTOR_CRITIC = "actor_critic"
    DDPG = "ddpg"
    SAC = "sac"


class ExplorationStrategy(Enum):
    EPSILON_GREEDY = "epsilon_greedy"
    SOFTMAX = "softmax"
    OU_NOISE = "ou_noise"
    GAUSSIAN_NOISE = "gaussian_noise"


@dataclass
class RLOptimizerConfig:
    algorithm: RLAlgorithm = RLAlgorithm.PPO
    
    state_dim: int = 128
    action_dim: int = 64
    hidden_dim: int = 256
    
    learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    
    buffer_size: int = 100000
    batch_size: int = 64
    update_frequency: int = 4
    target_update_frequency: int = 100
    
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    
    n_epochs: int = 10
    clip_epsilon: float = 0.2
    gae_lambda: float = 0.95
    
    exploration_strategy: ExplorationStrategy = ExplorationStrategy.EPSILON_GREEDY
    noise_scale: float = 0.1
    ou_theta: float = 0.15
    ou_sigma: float = 0.2
    
    max_episodes: int = 1000
    max_steps_per_episode: int = 100
    early_stopping_patience: int = 50
    
    reward_scaling: float = 1.0
    violation_penalty_base: float = -10.0
    violation_penalty_scale: float = 1.0
    success_bonus: float = 100.0
    step_penalty: float = -0.1
    
    use_curriculum_learning: bool = True
    curriculum_threshold: float = 0.8
    
    use_prioritized_replay: bool = True
    alpha: float = 0.6
    beta: float = 0.4
    beta_increment: float = 0.001
    
    use_gradient_penalty: bool = False
    gp_lambda: float = 10.0
    
    action_scale: float = 1.0
    action_bias: float = 0.0
    action_low: float = -1.0
    action_high: float = 1.0
    
    use_advantage_normalization: bool = True
    use_reward_normalization: bool = True
    
    log_interval: int = 10
    save_interval: int = 100
    eval_interval: int = 50
    
    random_seed: int = 42
    verbose: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm.value,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "tau": self.tau,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "buffer_size": self.buffer_size,
            "batch_size": self.batch_size,
            "max_episodes": self.max_episodes,
            "max_steps_per_episode": self.max_steps_per_episode,
            "reward_scaling": self.reward_scaling,
            "violation_penalty_base": self.violation_penalty_base,
            "success_bonus": self.success_bonus
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RLOptimizerConfig":
        if "algorithm" in data and isinstance(data["algorithm"], str):
            data["algorithm"] = RLAlgorithm(data["algorithm"])
        if "exploration_strategy" in data and isinstance(data["exploration_strategy"], str):
            data["exploration_strategy"] = ExplorationStrategy(data["exploration_strategy"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
