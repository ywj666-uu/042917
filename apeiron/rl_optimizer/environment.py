import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np
from abc import ABC, abstractmethod
from copy import deepcopy

from .config import RLOptimizerConfig
from ..pluggable_constraints.interfaces import ConstraintInterface, ConstraintResult
from ..utils.helpers import set_random_seeds


@dataclass
class State:
    observation: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)
    step: int = 0
    episode: int = 0
    
    def to_array(self) -> np.ndarray:
        return self.observation
    
    def get_feature(self, key: str) -> Any:
        return self.info.get(key)


@dataclass
class Action:
    values: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)
    log_prob: Optional[float] = None
    
    def clip(self, low: float, high: float) -> "Action":
        return Action(
            values=np.clip(self.values, low, high),
            info=self.info,
            log_prob=self.log_prob
        )
    
    def scale(self, scale: float, bias: float = 0.0) -> "Action":
        return Action(
            values=self.values * scale + bias,
            info=self.info,
            log_prob=self.log_prob
        )


@dataclass
class Transition:
    state: State
    action: Action
    next_state: State
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)
    
    def to_tuple(self) -> Tuple:
        return (
            self.state.observation,
            self.action.values,
            self.next_state.observation,
            self.reward,
            self.done,
            self.info
        )


@dataclass
class EpisodeStats:
    episode: int
    total_reward: float
    total_steps: int
    final_violations: List[Dict[str, Any]]
    final_valid: bool
    best_reward: float
    mean_reward: float
    constraint_violation_scores: Dict[str, float]


class ReplayBuffer:
    def __init__(self, capacity: int, use_prioritized: bool = False, alpha: float = 0.6):
        self.capacity = capacity
        self.use_prioritized = use_prioritized
        self.alpha = alpha
        
        self.buffer: List[Transition] = []
        self.priorities: np.ndarray = np.array([])
        self.position: int = 0
        
    def push(self, transition: Transition, priority: Optional[float] = None) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            if self.use_prioritized:
                self.priorities = np.append(self.priorities, priority if priority else 1.0)
        else:
            self.buffer[self.position] = transition
            if self.use_prioritized:
                self.priorities[self.position] = priority if priority else 1.0
        
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size: int, beta: float = 0.4) -> Tuple[List[Transition], np.ndarray, np.ndarray]:
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        if self.use_prioritized:
            probs = self.priorities ** self.alpha
            probs = probs / probs.sum()
            
            indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)
            
            weights = (len(self.buffer) * probs[indices]) ** (-beta)
            weights = weights / weights.max()
        else:
            indices = np.random.choice(len(self.buffer), batch_size, replace=False)
            weights = np.ones(batch_size)
        
        samples = [self.buffer[i] for i in indices]
        
        return samples, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        if self.use_prioritized:
            self.priorities[indices] = priorities + 1e-6
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def clear(self) -> None:
        self.buffer = []
        self.priorities = np.array([])
        self.position = 0


class ConstraintEnvironment:
    def __init__(self, 
                 config: RLOptimizerConfig,
                 constraints: List[ConstraintInterface],
                 initial_state_generator: Optional[Callable[[], np.ndarray]] = None,
                 state_to_params: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
                 params_to_state: Optional[Callable[[Dict[str, Any]], np.ndarray]] = None,
                 logger: Optional[logging.Logger] = None):
        
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.rl.env")
        
        self.constraints = constraints
        self.initial_state_generator = initial_state_generator
        self.state_to_params = state_to_params
        self.params_to_state = params_to_state
        
        self.current_state: Optional[State] = None
        self.episode_count: int = 0
        self.step_count: int = 0
        self.best_valid_solution: Optional[Dict[str, Any]] = None
        self.best_violation_score: float = float('inf')
        
        self.violation_history: List[Dict[str, Any]] = []
        self.episode_stats_history: List[EpisodeStats] = []
        
        self._initialize_constraints()
        
        self.logger.info(f"Constraint environment initialized with {len(constraints)} constraints")
        
    def _initialize_constraints(self) -> None:
        for constraint in self.constraints:
            constraint.initialize()
            
    def reset(self) -> State:
        if self.initial_state_generator:
            observation = self.initial_state_generator()
        else:
            observation = np.random.randn(self.config.state_dim) * 0.1
        
        self.current_state = State(
            observation=observation,
            info={
                "episode": self.episode_count,
                "constraint_status": {c.name: {"violations": [], "score": 0.0} for c in self.constraints}
            },
            step=0,
            episode=self.episode_count
        )
        
        self.step_count = 0
        
        self.logger.debug(f"Environment reset. Episode {self.episode_count}")
        
        return self.current_state
    
    def step(self, action: Action) -> Tuple[State, float, bool, Dict[str, Any]]:
        if self.current_state is None:
            raise ValueError("Environment not reset. Call reset() first.")
        
        scaled_action = action.scale(self.config.action_scale, self.config.action_bias)
        scaled_action = scaled_action.clip(self.config.action_low, self.config.action_high)
        
        new_observation = self._apply_action(self.current_state.observation, scaled_action.values)
        
        params = self._state_to_parameters(new_observation)
        
        constraint_results = self._evaluate_constraints(params)
        
        reward = self._compute_reward(constraint_results, self.step_count)
        
        all_valid = all(r.valid for r in constraint_results)
        total_violation_score = sum(1.0 - r.score for r in constraint_results)
        
        done = False
        info = {
            "constraint_results": [r.to_dict() for r in constraint_results],
            "total_violation_score": total_violation_score,
            "all_valid": all_valid,
            "action": scaled_action.values.tolist()
        }
        
        if all_valid:
            done = True
            reward += self.config.success_bonus
            
            if total_violation_score < self.best_violation_score:
                self.best_violation_score = total_violation_score
                self.best_valid_solution = params.copy()
                
                self.logger.info(f"Found valid solution! Violation score: {total_violation_score:.4f}")
        
        self.step_count += 1
        
        if self.step_count >= self.config.max_steps_per_episode:
            done = True
        
        next_state = State(
            observation=new_observation,
            info={
                **self.current_state.info,
                "constraint_status": {
                    c.name: {
                        "violations": constraint_results[i].violations,
                        "score": constraint_results[i].score
                    }
                    for i, c in enumerate(self.constraints)
                }
            },
            step=self.step_count,
            episode=self.episode_count
        )
        
        self.current_state = next_state
        
        if done:
            self.episode_count += 1
            
            stats = EpisodeStats(
                episode=self.episode_count - 1,
                total_reward=0.0,
                total_steps=self.step_count,
                final_violations=[r.to_dict() for r in constraint_results],
                final_valid=all_valid,
                best_reward=0.0,
                mean_reward=0.0,
                constraint_violation_scores={
                    c.name: 1.0 - constraint_results[i].score
                    for i, c in enumerate(self.constraints)
                }
            )
            self.episode_stats_history.append(stats)
        
        return next_state, reward, done, info
    
    def _apply_action(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        action_dim = self.config.action_dim
        state_dim = self.config.state_dim
        
        if action_dim == state_dim:
            return state + action * self.config.learning_rate
        elif action_dim < state_dim:
            new_state = state.copy()
            new_state[:action_dim] += action * self.config.learning_rate
            return new_state
        else:
            action_subset = action[:state_dim]
            return state + action_subset * self.config.learning_rate
    
    def _state_to_parameters(self, observation: np.ndarray) -> Dict[str, Any]:
        if self.state_to_params:
            return self.state_to_params(observation)
        
        params = {
            "observation": observation.copy(),
            "values": observation.tolist()
        }
        
        for i, val in enumerate(observation):
            params[f"param_{i}"] = float(val)
        
        return params
    
    def _parameters_to_state(self, params: Dict[str, Any]) -> np.ndarray:
        if self.params_to_state:
            return self.params_to_state(params)
        
        if "values" in params:
            return np.array(params["values"])
        
        if "observation" in params:
            return params["observation"]
        
        return np.random.randn(self.config.state_dim)
    
    def _evaluate_constraints(self, params: Dict[str, Any]) -> List[ConstraintResult]:
        results = []
        for constraint in self.constraints:
            result = constraint.evaluate(params)
            results.append(result)
        return results
    
    def _compute_reward(self, 
                       constraint_results: List[ConstraintResult],
                       step: int) -> float:
        total_score = 0.0
        total_penalty = 0.0
        
        for result in constraint_results:
            total_score += result.score
            
            if not result.valid:
                penalty = self.config.violation_penalty_base
                penalty *= (1 + self.config.violation_penalty_scale * len(result.violations))
                total_penalty += penalty
        
        mean_score = total_score / len(self.constraints) if self.constraints else 0.0
        
        reward = mean_score * self.config.reward_scaling
        reward += total_penalty
        reward += self.config.step_penalty
        
        return float(reward)
    
    def get_violation_statistics(self) -> Dict[str, Any]:
        if not self.episode_stats_history:
            return {"status": "no_episodes"}
        
        violation_scores = []
        for stats in self.episode_stats_history:
            for name, score in stats.constraint_violation_scores.items():
                violation_scores.append(score)
        
        return {
            "num_episodes": len(self.episode_stats_history),
            "mean_violation_score": float(np.mean(violation_scores)),
            "std_violation_score": float(np.std(violation_scores)),
            "min_violation_score": float(np.min(violation_scores)),
            "max_violation_score": float(np.max(violation_scores)),
            "valid_solutions_found": sum(1 for s in self.episode_stats_history if s.final_valid),
            "best_valid_solution_exists": self.best_valid_solution is not None,
            "best_violation_score": self.best_violation_score
        }
    
    def get_best_solution(self) -> Optional[Dict[str, Any]]:
        return deepcopy(self.best_valid_solution) if self.best_valid_solution else None
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        if self.current_state is None:
            return None
        
        info = {
            "episode": self.episode_count,
            "step": self.step_count,
            "observation": self.current_state.observation.tolist()
        }
        
        if mode == "human":
            self.logger.info(f"Episode {self.episode_count}, Step {self.step_count}")
            return None
        else:
            return self.current_state.observation
    
    def close(self) -> None:
        for constraint in self.constraints:
            constraint.shutdown()
        self.logger.info("Environment closed")
