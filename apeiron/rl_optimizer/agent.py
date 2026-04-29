import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np
from abc import ABC, abstractmethod
from copy import deepcopy

from .config import RLOptimizerConfig, RLAlgorithm, ExplorationStrategy
from .environment import State, Action, Transition
from ..utils.helpers import set_random_seeds


class PolicyNetwork:
    def __init__(self, 
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 256,
                 is_stochastic: bool = True):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.is_stochastic = is_stochastic
        
        self.weights: Dict[str, np.ndarray] = {}
        self.biases: Dict[str, np.ndarray] = {}
        
        self._initialize_network()
        
    def _initialize_network(self) -> None:
        self.weights["fc1"] = np.random.randn(self.state_dim, self.hidden_dim) * 0.01
        self.biases["fc1"] = np.zeros(self.hidden_dim)
        
        self.weights["fc2"] = np.random.randn(self.hidden_dim, self.hidden_dim) * 0.01
        self.biases["fc2"] = np.zeros(self.hidden_dim)
        
        if self.is_stochastic:
            self.weights["mu"] = np.random.randn(self.hidden_dim, self.action_dim) * 0.01
            self.biases["mu"] = np.zeros(self.action_dim)
            
            self.weights["log_std"] = np.random.randn(self.hidden_dim, self.action_dim) * 0.01
            self.biases["log_std"] = np.zeros(self.action_dim)
        else:
            self.weights["action"] = np.random.randn(self.hidden_dim, self.action_dim) * 0.01
            self.biases["action"] = np.zeros(self.action_dim)
            
    def _activation(self, x: np.ndarray, activation_type: str = "leaky_relu") -> np.ndarray:
        if activation_type == "leaky_relu":
            return np.maximum(0.01 * x, x)
        elif activation_type == "tanh":
            return np.tanh(x)
        elif activation_type == "softmax":
            exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
            return exp_x / (np.sum(exp_x, axis=-1, keepdims=True) + 1e-8)
        return x
    
    def forward(self, state: np.ndarray) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
        h = state @ self.weights["fc1"] + self.biases["fc1"]
        h = self._activation(h, "leaky_relu")
        
        h = h @ self.weights["fc2"] + self.biases["fc2"]
        h = self._activation(h, "leaky_relu")
        
        if self.is_stochastic:
            mu = h @ self.weights["mu"] + self.biases["mu"]
            mu = self._activation(mu, "tanh")
            
            log_std = h @ self.weights["log_std"] + self.biases["log_std"]
            log_std = np.clip(log_std, -20, 2)
            
            return mu, log_std
        else:
            action = h @ self.weights["action"] + self.biases["action"]
            return self._activation(action, "tanh")
            
    def sample(self, state: np.ndarray) -> Tuple[Action, float]:
        if self.is_stochastic:
            mu, log_std = self.forward(state)
            std = np.exp(log_std)
            
            noise = np.random.randn(self.action_dim)
            action_values = mu + std * noise
            
            log_prob = self._compute_log_prob(action_values, mu, log_std)
            
            return Action(values=action_values, log_prob=log_prob), log_prob
        else:
            action_values = self.forward(state)
            return Action(values=action_values), 0.0
            
    def _compute_log_prob(self, 
                          action: np.ndarray,
                          mu: np.ndarray,
                          log_std: np.ndarray) -> float:
        std = np.exp(log_std)
        log_prob = -0.5 * (
            np.sum(((action - mu) / (std + 1e-8)) ** 2, axis=-1) +
            np.sum(2 * log_std, axis=-1) +
            self.action_dim * np.log(2 * np.pi)
        )
        return float(log_prob) if np.isscalar(log_prob) else float(log_prob)
        
    def get_parameters(self) -> Dict[str, np.ndarray]:
        params = {}
        for key in self.weights:
            params[f"weights_{key}"] = self.weights[key].copy()
        for key in self.biases:
            params[f"biases_{key}"] = self.biases[key].copy()
        return params
        
    def set_parameters(self, params: Dict[str, np.ndarray]) -> None:
        for key in self.weights:
            param_key = f"weights_{key}"
            if param_key in params:
                self.weights[key] = params[param_key].copy()
        for key in self.biases:
            param_key = f"biases_{key}"
            if param_key in params:
                self.biases[key] = params[param_key].copy()


class QNetwork:
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 256):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        self.weights: Dict[str, np.ndarray] = {}
        self.biases: Dict[str, np.ndarray] = {}
        
        self._initialize_network()
        
    def _initialize_network(self) -> None:
        self.weights["fc1"] = np.random.randn(self.state_dim + self.action_dim, self.hidden_dim) * 0.01
        self.biases["fc1"] = np.zeros(self.hidden_dim)
        
        self.weights["fc2"] = np.random.randn(self.hidden_dim, self.hidden_dim) * 0.01
        self.biases["fc2"] = np.zeros(self.hidden_dim)
        
        self.weights["q"] = np.random.randn(self.hidden_dim, 1) * 0.01
        self.biases["q"] = np.zeros(1)
        
    def _activation(self, x: np.ndarray, activation_type: str = "leaky_relu") -> np.ndarray:
        if activation_type == "leaky_relu":
            return np.maximum(0.01 * x, x)
        return x
        
    def forward(self, state: np.ndarray, action: np.ndarray) -> float:
        combined = np.concatenate([state, action])
        
        h = combined @ self.weights["fc1"] + self.biases["fc1"]
        h = self._activation(h, "leaky_relu")
        
        h = h @ self.weights["fc2"] + self.biases["fc2"]
        h = self._activation(h, "leaky_relu")
        
        q_value = h @ self.weights["q"] + self.biases["q"]
        
        return float(q_value) if np.isscalar(q_value) else float(q_value[0])
        
    def get_parameters(self) -> Dict[str, np.ndarray]:
        params = {}
        for key in self.weights:
            params[f"weights_{key}"] = self.weights[key].copy()
        for key in self.biases:
            params[f"biases_{key}"] = self.biases[key].copy()
        return params
        
    def set_parameters(self, params: Dict[str, np.ndarray]) -> None:
        for key in self.weights:
            param_key = f"weights_{key}"
            if param_key in params:
                self.weights[key] = params[param_key].copy()
        for key in self.biases:
            param_key = f"biases_{key}"
            if param_key in params:
                self.biases[key] = params[param_key].copy()


class ValueNetwork:
    def __init__(self,
                 state_dim: int,
                 hidden_dim: int = 256):
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        
        self.weights: Dict[str, np.ndarray] = {}
        self.biases: Dict[str, np.ndarray] = {}
        
        self._initialize_network()
        
    def _initialize_network(self) -> None:
        self.weights["fc1"] = np.random.randn(self.state_dim, self.hidden_dim) * 0.01
        self.biases["fc1"] = np.zeros(self.hidden_dim)
        
        self.weights["fc2"] = np.random.randn(self.hidden_dim, self.hidden_dim) * 0.01
        self.biases["fc2"] = np.zeros(self.hidden_dim)
        
        self.weights["value"] = np.random.randn(self.hidden_dim, 1) * 0.01
        self.biases["value"] = np.zeros(1)
        
    def _activation(self, x: np.ndarray, activation_type: str = "leaky_relu") -> np.ndarray:
        if activation_type == "leaky_relu":
            return np.maximum(0.01 * x, x)
        return x
        
    def forward(self, state: np.ndarray) -> float:
        h = state @ self.weights["fc1"] + self.biases["fc1"]
        h = self._activation(h, "leaky_relu")
        
        h = h @ self.weights["fc2"] + self.biases["fc2"]
        h = self._activation(h, "leaky_relu")
        
        value = h @ self.weights["value"] + self.biases["value"]
        
        return float(value) if np.isscalar(value) else float(value[0])


class RLAgent:
    def __init__(self,
                 config: RLOptimizerConfig,
                 logger: Optional[logging.Logger] = None):
        
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.rl.agent")
        
        self.algorithm = config.algorithm
        
        self.policy = PolicyNetwork(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            is_stochastic=True
        )
        
        if self.algorithm in [RLAlgorithm.DQN, RLAlgorithm.DDPG, RLAlgorithm.SAC]:
            self.q_network = QNetwork(
                state_dim=config.state_dim,
                action_dim=config.action_dim,
                hidden_dim=config.hidden_dim
            )
            self.target_q_network = deepcopy(self.q_network)
            
        if self.algorithm in [RLAlgorithm.PPO, RLAlgorithm.ACTOR_CRITIC, RLAlgorithm.REINFORCE]:
            self.value_network = ValueNetwork(
                state_dim=config.state_dim,
                hidden_dim=config.hidden_dim
            )
            self.target_value_network = deepcopy(self.value_network)
            
        self.epsilon = config.epsilon_start
        self.beta = config.beta
        
        self.update_count = 0
        self.total_steps = 0
        
        self.logger.info(f"RL Agent initialized with algorithm: {config.algorithm.value}")
        
    def select_action(self,
                      state: State,
                      deterministic: bool = False) -> Tuple[Action, float]:
        
        state_array = state.to_array()
        
        if deterministic or self.algorithm == RLAlgorithm.DDPG:
            if self.algorithm in [RLAlgorithm.PPO, RLAlgorithm.ACTOR_CRITIC, RLAlgorithm.REINFORCE]:
                mu, _ = self.policy.forward(state_array)
                return Action(values=mu), 0.0
            elif self.algorithm in [RLAlgorithm.DDPG, RLAlgorithm.SAC]:
                action = self.policy.forward(state_array)
                if isinstance(action, tuple):
                    action = action[0]
                return Action(values=action), 0.0
            else:
                return self.policy.sample(state_array)
                
        if self.config.exploration_strategy == ExplorationStrategy.EPSILON_GREEDY:
            if np.random.random() < self.epsilon:
                action_values = np.random.uniform(
                    self.config.action_low,
                    self.config.action_high,
                    self.config.action_dim
                )
                return Action(values=action_values), np.log(1.0 / self.config.action_dim)
            else:
                return self.policy.sample(state_array)
                
        elif self.config.exploration_strategy == ExplorationStrategy.SOFTMAX:
            action, log_prob = self.policy.sample(state_array)
            return action, log_prob
            
        elif self.config.exploration_strategy in [ExplorationStrategy.OU_NOISE, ExplorationStrategy.GAUSSIAN_NOISE]:
            action, log_prob = self.policy.sample(state_array)
            
            if self.config.exploration_strategy == ExplorationStrategy.GAUSSIAN_NOISE:
                noise = np.random.normal(0, self.config.noise_scale, self.config.action_dim)
            else:
                noise = self._ou_noise(action.values)
                
            action.values += noise
            return action, log_prob
            
        return self.policy.sample(state_array)
        
    def _ou_noise(self, action: np.ndarray) -> np.ndarray:
        theta = self.config.ou_theta
        sigma = self.config.ou_sigma
        dt = 1e-2
        
        noise = np.zeros_like(action)
        x = np.zeros_like(action)
        
        for i in range(len(action)):
            dx = theta * (-x[i]) * dt + sigma * np.sqrt(dt) * np.random.normal()
            x[i] += dx
            noise[i] = x[i]
            
        return noise
        
    def update_epsilon(self) -> None:
        self.epsilon = max(
            self.config.epsilon_end,
            self.epsilon * self.config.epsilon_decay
        )
        
    def update_beta(self) -> None:
        self.beta = min(1.0, self.beta + self.config.beta_increment)
        
    def get_policy_parameters(self) -> Dict[str, np.ndarray]:
        return self.policy.get_parameters()
        
    def set_policy_parameters(self, params: Dict[str, np.ndarray]) -> None:
        self.policy.set_parameters(params)
        
    def save_checkpoint(self, filepath: str) -> None:
        checkpoint = {
            "policy_params": self.policy.get_parameters(),
            "epsilon": self.epsilon,
            "beta": self.beta,
            "update_count": self.update_count,
            "total_steps": self.total_steps,
            "config": self.config.to_dict()
        }
        
        if hasattr(self, 'q_network'):
            checkpoint["q_params"] = self.q_network.get_parameters()
            checkpoint["target_q_params"] = self.target_q_network.get_parameters()
            
        if hasattr(self, 'value_network'):
            checkpoint["value_params"] = self.value_network.get_parameters()
            checkpoint["target_value_params"] = self.target_value_network.get_parameters()
            
        np.savez(filepath, **checkpoint)
        self.logger.info(f"Checkpoint saved to: {filepath}")
        
    def load_checkpoint(self, filepath: str) -> None:
        checkpoint = np.load(filepath, allow_pickle=True)
        
        self.policy.set_parameters(checkpoint["policy_params"].item())
        self.epsilon = float(checkpoint["epsilon"])
        self.beta = float(checkpoint["beta"])
        self.update_count = int(checkpoint["update_count"])
        self.total_steps = int(checkpoint["total_steps"])
        
        if "q_params" in checkpoint and hasattr(self, 'q_network'):
            self.q_network.set_parameters(checkpoint["q_params"].item())
            self.target_q_network.set_parameters(checkpoint["target_q_params"].item())
            
        if "value_params" in checkpoint and hasattr(self, 'value_network'):
            self.value_network.set_parameters(checkpoint["value_params"].item())
            self.target_value_network.set_parameters(checkpoint["target_value_params"].item())
            
        self.logger.info(f"Checkpoint loaded from: {filepath}")
