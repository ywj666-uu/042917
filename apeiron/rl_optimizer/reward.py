import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np
from abc import ABC, abstractmethod
from enum import Enum

from .config import RLOptimizerConfig
from ..pluggable_constraints.interfaces import ConstraintInterface, ConstraintResult


class PenaltyType(Enum):
    LINEAR = "linear"
    QUADRATIC = "quadratic"
    EXPONENTIAL = "exponential"
    LOGARITHMIC = "logarithmic"
    HINGE = "hinge"


@dataclass
class ViolationPenalty:
    constraint_name: str
    penalty_type: PenaltyType
    weight: float = 1.0
    threshold: float = 0.0
    scale: float = 1.0
    
    def compute(self, violation_score: float) -> float:
        if violation_score <= self.threshold:
            return 0.0
            
        excess = violation_score - self.threshold
        
        if self.penalty_type == PenaltyType.LINEAR:
            penalty = excess * self.scale
        elif self.penalty_type == PenaltyType.QUADRATIC:
            penalty = (excess ** 2) * self.scale
        elif self.penalty_type == PenaltyType.EXPONENTIAL:
            penalty = (np.exp(excess * self.scale) - 1)
        elif self.penalty_type == PenaltyType.LOGARITHMIC:
            penalty = np.log(1 + excess * self.scale)
        elif self.penalty_type == PenaltyType.HINGE:
            penalty = max(0.0, excess - self.threshold) * self.scale
        else:
            penalty = excess * self.scale
            
        return -penalty * self.weight


class ConstraintReward:
    def __init__(self,
                 config: RLOptimizerConfig,
                 constraints: List[ConstraintInterface],
                 custom_penalties: Optional[Dict[str, ViolationPenalty]] = None,
                 logger: Optional[logging.Logger] = None):
        
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.rl.reward")
        self.constraints = constraints
        
        self.penalties: Dict[str, ViolationPenalty] = {}
        for constraint in constraints:
            if custom_penalties and constraint.name in custom_penalties:
                self.penalties[constraint.name] = custom_penalties[constraint.name]
            else:
                self.penalties[constraint.name] = ViolationPenalty(
                    constraint_name=constraint.name,
                    penalty_type=PenaltyType.QUADRATIC,
                    weight=1.0,
                    scale=10.0
                )
                
        self.reward_history: List[Dict[str, Any]] = []
        self.violation_history: List[Dict[str, float]] = []
        
        self.logger.info(f"Constraint reward initialized with {len(constraints)} constraints")
        
    def compute(self,
                constraint_results: List[ConstraintResult],
                step: int = 0,
                episode: int = 0) -> Tuple[float, Dict[str, Any]]:
        
        total_reward = 0.0
        total_penalty = 0.0
        constraint_details = {}
        
        all_valid = True
        total_violation_score = 0.0
        
        for result in constraint_results:
            constraint_name = result.constraint_type
            penalty_obj = self.penalties.get(constraint_name)
            
            violation_score = 1.0 - result.score
            total_violation_score += violation_score
            
            if not result.valid:
                all_valid = False
                
            if penalty_obj:
                penalty = penalty_obj.compute(violation_score)
            else:
                penalty = -violation_score * 10.0
                
            total_penalty += penalty
            
            constraint_details[constraint_name] = {
                "valid": result.valid,
                "score": result.score,
                "violation_score": violation_score,
                "penalty": penalty,
                "num_violations": len(result.violations)
            }
            
        total_reward += total_penalty
        
        total_reward += self.config.step_penalty
        
        if all_valid:
            total_reward += self.config.success_bonus
            constraint_details["success_bonus"] = self.config.success_bonus
            
        mean_score = sum(r.score for r in constraint_results) / len(constraint_results) if constraint_results else 0.0
        score_reward = mean_score * self.config.reward_scaling
        total_reward += score_reward
        
        info = {
            "total_reward": float(total_reward),
            "total_penalty": float(total_penalty),
            "mean_constraint_score": float(mean_score),
            "all_valid": all_valid,
            "total_violation_score": float(total_violation_score),
            "constraint_details": constraint_details,
            "step": step,
            "episode": episode
        }
        
        self.reward_history.append(info)
        self.violation_history.append({
            c: constraint_details.get(c, {}).get("violation_score", 0.0)
            for c in constraint_details
            if c in [constraint.name for constraint in self.constraints]
        })
        
        return float(total_reward), info
        
    def get_violation_statistics(self, last_n: int = 100) -> Dict[str, Any]:
        if not self.violation_history:
            return {"status": "no_data"}
            
        recent = self.violation_history[-last_n:]
        
        stats = {}
        constraint_names = set()
        for entry in recent:
            constraint_names.update(entry.keys())
            
        for name in constraint_names:
            values = [entry.get(name, 0.0) for entry in recent]
            stats[name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "count": len([v for v in values if v > 0])
            }
            
        return {
            "num_samples": len(recent),
            "constraint_stats": stats
        }
        
    def get_reward_statistics(self, last_n: int = 100) -> Dict[str, Any]:
        if not self.reward_history:
            return {"status": "no_data"}
            
        recent = self.reward_history[-last_n:]
        
        rewards = [r["total_reward"] for r in recent]
        penalties = [r["total_penalty"] for r in recent]
        valid_counts = sum(1 for r in recent if r["all_valid"])
        
        return {
            "num_samples": len(recent),
            "reward": {
                "mean": float(np.mean(rewards)),
                "std": float(np.std(rewards)),
                "min": float(np.min(rewards)),
                "max": float(np.max(rewards))
            },
            "penalty": {
                "mean": float(np.mean(penalties)),
                "std": float(np.std(penalties))
            },
            "valid_solutions": valid_counts,
            "valid_rate": valid_counts / len(recent) if recent else 0.0
        }
        
    def set_penalty(self,
                    constraint_name: str,
                    penalty_type: PenaltyType,
                    weight: float = 1.0,
                    scale: float = 1.0) -> None:
        
        self.penalties[constraint_name] = ViolationPenalty(
            constraint_name=constraint_name,
            penalty_type=penalty_type,
            weight=weight,
            scale=scale
        )
        
        self.logger.info(f"Updated penalty for constraint: {constraint_name}")
        
    def reset_history(self) -> None:
        self.reward_history = []
        self.violation_history = []
        self.logger.info("Reward history reset")


class AdaptiveRewardShaper:
    def __init__(self,
                 config: RLOptimizerConfig,
                 constraints: List[ConstraintInterface],
                 logger: Optional[logging.Logger] = None):
        
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.rl.shaper")
        self.constraints = constraints
        
        self.constraint_weights: Dict[str, float] = {
            c.name: 1.0 for c in constraints
        }
        
        self.violation_counts: Dict[str, int] = {
            c.name: 0 for c in constraints
        }
        
        self.total_episodes = 0
        
        self.logger.info("Adaptive reward shaper initialized")
        
    def shape_reward(self,
                     base_reward: float,
                     constraint_results: List[ConstraintResult],
                     info: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        
        shaped_reward = base_reward
        shaping_info = {}
        
        for result in constraint_results:
            name = result.constraint_type
            
            if not result.valid:
                self.violation_counts[name] = self.violation_counts.get(name, 0) + 1
                
        if self.config.use_curriculum_learning:
            for name in self.constraint_weights:
                count = self.violation_counts.get(name, 0)
                if self.total_episodes > 0:
                    violation_rate = count / self.total_episodes
                    
                    if violation_rate > self.config.curriculum_threshold:
                        self.constraint_weights[name] *= 1.1
                    elif violation_rate < 0.1:
                        self.constraint_weights[name] *= 0.9
                        
                    self.constraint_weights[name] = np.clip(
                        self.constraint_weights[name], 0.1, 10.0
                    )
                    
            shaping_info["constraint_weights"] = self.constraint_weights.copy()
            
        weighted_penalty = 0.0
        for result in constraint_results:
            name = result.constraint_type
            violation_score = 1.0 - result.score
            weight = self.constraint_weights.get(name, 1.0)
            
            weighted_penalty -= violation_score * weight * 10.0
            
        shaped_reward += weighted_penalty
        shaping_info["weighted_penalty"] = float(weighted_penalty)
        
        potential_based_shaping = 0.0
        if "constraint_details" in info:
            mean_score = info.get("mean_constraint_score", 0.0)
            potential_based_shaping = mean_score * 0.1
            shaped_reward += potential_based_shaping
            
        shaping_info["potential_based_shaping"] = float(potential_based_shaping)
        shaping_info["shaped_reward"] = float(shaped_reward)
        
        self.total_episodes += 1
        
        return float(shaped_reward), shaping_info
        
    def get_weight_statistics(self) -> Dict[str, Any]:
        return {
            "constraint_weights": self.constraint_weights.copy(),
            "violation_counts": self.violation_counts.copy(),
            "total_episodes": self.total_episodes
        }
        
    def reset(self) -> None:
        self.constraint_weights = {c.name: 1.0 for c in self.constraints}
        self.violation_counts = {c.name: 0 for c in self.constraints}
        self.total_episodes = 0
        self.logger.info("Adaptive reward shaper reset")
