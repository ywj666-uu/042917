import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np
from copy import deepcopy
from abc import ABC, abstractmethod
from enum import Enum

from ..core.config import LatentSpaceConfig
from ..feature_distillation.distiller import LatentRepresentation
from ..utils.helpers import set_random_seeds


class WalkStrategy(Enum):
    RANDOM = "random"
    LEVI_FLIGHT = "levi_flight"
    METROPOLIS = "metropolis"
    GRADIENT_GUIDED = "gradient_guided"
    HYBRID = "hybrid"


@dataclass
class ExplorationPath:
    points: List[np.ndarray]
    scores: List[float]
    step_sizes: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __len__(self) -> int:
        return len(self.points)
    
    def get_best_point(self) -> Tuple[np.ndarray, float]:
        if not self.points:
            raise ValueError("No points in path")
        
        best_idx = np.argmax(self.scores)
        return self.points[best_idx], self.scores[best_idx]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_points": len(self.points),
            "points": [p.tolist() for p in self.points],
            "scores": self.scores,
            "step_sizes": self.step_sizes,
            "metadata": self.metadata,
            "best_score": max(self.scores) if self.scores else None,
            "mean_score": np.mean(self.scores) if self.scores else None
        }


@dataclass
class LatentWalkResult:
    final_point: np.ndarray
    path: ExplorationPath
    explored_regions: List[Dict[str, Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_point": self.final_point.tolist(),
            "path": self.path.to_dict(),
            "explored_regions": self.explored_regions,
            "metadata": self.metadata
        }


class NonlinearMapper:
    def __init__(self, input_dim: int, output_dim: int, num_layers: int = 3):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        self.weights = []
        self.biases = []
        
        current_dim = input_dim
        for _ in range(num_layers - 1):
            self.weights.append(np.random.randn(current_dim, current_dim) * 0.01)
            self.biases.append(np.zeros(current_dim))
        
        self.weights.append(np.random.randn(current_dim, output_dim) * 0.01)
        self.biases.append(np.zeros(output_dim))
    
    def _activation(self, x: np.ndarray, activation_type: str = "leaky_relu") -> np.ndarray:
        if activation_type == "leaky_relu":
            return np.maximum(0.01 * x, x)
        elif activation_type == "tanh":
            return np.tanh(x)
        elif activation_type == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(x, -10, 10)))
        return x
    
    def map_forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = self._activation(h, "leaky_relu")
            else:
                h = self._activation(h, "tanh")
        return h
    
    def map_backward(self, z: np.ndarray) -> np.ndarray:
        h = z
        for i in range(len(self.weights) - 1, -1, -1):
            w, b = self.weights[i], self.biases[i]
            h = h @ w.T - b
            if i > 0:
                h = self._activation(h, "leaky_relu")
        return h
    
    def get_manifold_curvature(self, point: np.ndarray, epsilon: float = 1e-4) -> float:
        original = self.map_forward(point)
        
        perturbations = []
        for i in range(len(point)):
            perturbed = point.copy()
            perturbed[i] += epsilon
            perturbations.append(self.map_forward(perturbed))
        
        jacobian = np.array([(p - original) / epsilon for p in perturbations])
        
        if jacobian.ndim >= 2:
            singular_values = np.linalg.svd(jacobian, compute_uv=False)
            curvature = np.std(singular_values) / (np.mean(singular_values) + 1e-8)
            return float(curvature)
        
        return 0.0


class LatentWalker:
    def __init__(self, walker_id: int, start_point: np.ndarray, config: LatentSpaceConfig):
        self.walker_id = walker_id
        self.current_position = start_point.copy()
        self.config = config
        self.path: List[np.ndarray] = [start_point.copy()]
        self.scores: List[float] = []
        self.step_sizes: List[float] = []
        self.trajectory_energy = 0.0
        
        self.rng = np.random.RandomState(walker_id * 42)
    
    def _random_direction(self, dim: int) -> np.ndarray:
        direction = self.rng.randn(dim)
        return direction / (np.linalg.norm(direction) + 1e-8)
    
    def _levy_step(self, alpha: float = 1.5) -> float:
        u = self.rng.normal(0, 1)
        v = self.rng.normal(0, 1)
        
        step = u / (np.abs(v) ** (1 / alpha))
        return step
    
    def take_step(self, 
                  strategy: WalkStrategy,
                  score_fn: Optional[Callable[[np.ndarray], float]] = None,
                  gradient_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> np.ndarray:
        dim = len(self.current_position)
        step_size = self.config.step_size
        
        if strategy == WalkStrategy.RANDOM:
            direction = self._random_direction(dim)
            noise = self.rng.normal(0, self.config.temperature, dim)
            step = step_size * direction + noise * 0.1
            
        elif strategy == WalkStrategy.LEVI_FLIGHT:
            levy_scale = self._levy_step()
            direction = self._random_direction(dim)
            step = step_size * levy_scale * direction
            
        elif strategy == WalkStrategy.METROPOLIS:
            direction = self._random_direction(dim)
            candidate = self.current_position + step_size * direction
            
            if score_fn is not None:
                current_score = score_fn(self.current_position)
                candidate_score = score_fn(candidate)
                
                acceptance_prob = min(1.0, np.exp((candidate_score - current_score) / 
                                                   (self.config.temperature + 1e-8)))
                
                if self.rng.random() < acceptance_prob:
                    step = step_size * direction
                    self.trajectory_energy += candidate_score
                else:
                    step = np.zeros(dim)
            else:
                step = step_size * direction
                
        elif strategy == WalkStrategy.GRADIENT_GUIDED:
            if gradient_fn is not None:
                grad = gradient_fn(self.current_position)
                grad_norm = np.linalg.norm(grad)
                if grad_norm > 0:
                    direction = grad / grad_norm
                else:
                    direction = self._random_direction(dim)
            else:
                direction = self._random_direction(dim)
            
            noise = self.rng.normal(0, self.config.temperature * 0.1, dim)
            step = step_size * direction + noise
            
        elif strategy == WalkStrategy.HYBRID:
            levy_scale = self._levy_step()
            base_direction = self._random_direction(dim)
            
            if gradient_fn is not None:
                grad = gradient_fn(self.current_position)
                grad_norm = np.linalg.norm(grad)
                if grad_norm > 0:
                    grad_direction = grad / grad_norm
                    exploration_weight = self.config.exploration_rate
                    direction = (1 - exploration_weight) * grad_direction + exploration_weight * base_direction
                    direction = direction / (np.linalg.norm(direction) + 1e-8)
                else:
                    direction = base_direction
            else:
                direction = base_direction
            
            step = step_size * levy_scale * direction
        
        self.current_position += step
        self.path.append(self.current_position.copy())
        self.step_sizes.append(float(np.linalg.norm(step)))
        
        if score_fn is not None:
            self.scores.append(score_fn(self.current_position))
        
        return self.current_position
    
    def get_path(self) -> ExplorationPath:
        return ExplorationPath(
            points=self.path,
            scores=self.scores,
            step_sizes=self.step_sizes,
            metadata={
                "walker_id": self.walker_id,
                "num_steps": len(self.path) - 1,
                "total_distance": sum(self.step_sizes),
                "trajectory_energy": self.trajectory_energy
            }
        )


class LatentSpaceExplorer:
    def __init__(self, config: LatentSpaceConfig, logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.latent")
        
        set_random_seeds(42)
        
        self.mapper = NonlinearMapper(
            input_dim=config.dimension,
            output_dim=config.dimension,
            num_layers=3
        )
        
        self.walkers: List[LatentWalker] = []
        self.exploration_history: List[Dict[str, Any]] = []
        
        self.logger.info(f"Latent space explorer initialized with dimension: {config.dimension}")
    
    def explore(self,
                latent_features: Any,
                optimized_params: Optional[Dict[str, Any]] = None,
                task_type: str = "default",
                score_fn: Optional[Callable[[np.ndarray], float]] = None,
                gradient_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> LatentWalkResult:
        self.logger.info(f"Starting latent space exploration for task: {task_type}")
        
        start_point = self._extract_vector(latent_features)
        
        if score_fn is None:
            score_fn = self._create_default_score_fn(start_point, optimized_params)
        
        strategy = self._select_strategy(task_type)
        self.logger.info(f"Using walk strategy: {strategy.value}")
        
        self._initialize_walkers(start_point)
        
        all_paths: List[ExplorationPath] = []
        explored_regions: List[Dict[str, Any]] = []
        
        for walker in self.walkers:
            for step in range(self.config.walk_steps):
                walker.take_step(strategy, score_fn, gradient_fn)
                
                if step % 10 == 0:
                    region = self._analyze_region(walker.current_position, score_fn)
                    explored_regions.append(region)
            
            all_paths.append(walker.get_path())
        
        best_path = max(all_paths, key=lambda p: max(p.scores) if p.scores else 0)
        final_point, best_score = best_path.get_best_point()
        
        self.exploration_history.append({
            "timestamp": np.datetime64('now').astype(str),
            "task_type": task_type,
            "num_walkers": len(self.walkers),
            "total_steps": self.config.walk_steps * len(self.walkers),
            "best_score": best_score,
            "strategy": strategy.value
        })
        
        result = LatentWalkResult(
            final_point=final_point,
            path=best_path,
            explored_regions=explored_regions,
            metadata={
                "start_point": start_point.tolist(),
                "num_walkers": len(self.walkers),
                "strategy": strategy.value,
                "all_paths": [p.to_dict() for p in all_paths],
                "best_score": best_score
            }
        )
        
        self.logger.info(f"Exploration complete. Best score: {best_score:.6f}")
        
        return result
    
    def _extract_vector(self, features: Any) -> np.ndarray:
        if hasattr(features, 'vector'):
            vec = np.array(features.vector)
        elif isinstance(features, np.ndarray):
            vec = features
        elif isinstance(features, list):
            vec = np.array(features)
        else:
            vec = np.array([float(x) for x in features]) if hasattr(features, '__iter__') else np.array([0.0])
        
        if len(vec) != self.config.dimension:
            if len(vec) < self.config.dimension:
                padded = np.zeros(self.config.dimension)
                padded[:len(vec)] = vec
                vec = padded
            else:
                vec = vec[:self.config.dimension]
        
        return vec
    
    def _initialize_walkers(self, start_point: np.ndarray) -> None:
        self.walkers = []
        
        for i in range(self.config.num_walkers):
            noise = np.random.normal(0, 0.01, len(start_point))
            walker_start = start_point + noise
            
            walker = LatentWalker(i, walker_start, self.config)
            self.walkers.append(walker)
        
        self.logger.debug(f"Initialized {len(self.walkers)} walkers")
    
    def _select_strategy(self, task_type: str) -> WalkStrategy:
        strategy_map = {
            "code_generation": WalkStrategy.HYBRID,
            "creative": WalkStrategy.LEVI_FLIGHT,
            "optimization": WalkStrategy.GRADIENT_GUIDED,
            "exploration": WalkStrategy.RANDOM,
            "constrained": WalkStrategy.METROPOLIS
        }
        return strategy_map.get(task_type, WalkStrategy.HYBRID)
    
    def _create_default_score_fn(self, 
                                 start_point: np.ndarray,
                                 optimized_params: Optional[Dict[str, Any]]) -> Callable[[np.ndarray], float]:
        def score_fn(point: np.ndarray) -> float:
            distance = np.linalg.norm(point - start_point)
            
            diversity = -np.std(point)
            
            mapped = self.mapper.map_forward(point)
            manifold_score = np.mean(np.abs(mapped))
            
            if optimized_params is not None and "params" in optimized_params:
                params = optimized_params["params"]
                if len(params) > 0:
                    param_similarity = np.dot(point[:len(params)], params[:len(point)]) / (
                        np.linalg.norm(point[:len(params)]) * np.linalg.norm(params[:len(point)]) + 1e-8
                    )
                else:
                    param_similarity = 0.0
            else:
                param_similarity = 0.0
            
            exploration_bonus = distance * self.config.exploration_rate
            
            total_score = (
                0.3 * manifold_score +
                0.2 * diversity +
                0.3 * param_similarity +
                0.2 * exploration_bonus
            )
            
            return float(total_score)
        
        return score_fn
    
    def _analyze_region(self, point: np.ndarray, 
                        score_fn: Optional[Callable[[np.ndarray], float]]) -> Dict[str, Any]:
        curvature = self.mapper.get_manifold_curvature(point)
        
        score = score_fn(point) if score_fn else 0.0
        
        neighborhood_size = 5
        neighborhood_scores = []
        for _ in range(neighborhood_size):
            neighbor = point + np.random.normal(0, 0.01, len(point))
            neighborhood_scores.append(score_fn(neighbor) if score_fn else 0.0)
        
        return {
            "point": point.tolist(),
            "curvature": float(curvature),
            "score": float(score),
            "neighborhood_mean": float(np.mean(neighborhood_scores)),
            "neighborhood_std": float(np.std(neighborhood_scores))
        }
    
    def refine(self, 
               latent_point: np.ndarray,
               feedback: Dict[str, Any],
               num_iterations: int = 10) -> np.ndarray:
        self.logger.info(f"Refining latent point with feedback: {feedback}")
        
        current_point = latent_point.copy()
        
        feedback_score = feedback.get("score", 0.0)
        feedback_direction = feedback.get("direction", None)
        
        if feedback_direction is None:
            if feedback_score > 0:
                feedback_direction = np.ones_like(current_point)
            else:
                feedback_direction = -np.ones_like(current_point)
        
        feedback_direction = np.array(feedback_direction)
        if len(feedback_direction) != len(current_point):
            feedback_direction = np.resize(feedback_direction, len(current_point))
        
        feedback_direction = feedback_direction / (np.linalg.norm(feedback_direction) + 1e-8)
        
        for i in range(num_iterations):
            step_size = self.config.step_size * (1 - i / num_iterations)
            noise = np.random.normal(0, self.config.temperature * 0.05, len(current_point))
            
            current_point += step_size * feedback_direction + noise
            
            mapped = self.mapper.map_forward(current_point)
            current_point = self.mapper.map_backward(mapped)
        
        self.logger.debug("Refinement complete")
        return current_point
    
    def get_manifold_statistics(self, points: List[np.ndarray]) -> Dict[str, Any]:
        if not points:
            return {"status": "no_points"}
        
        curvatures = []
        mapped_points = []
        
        for point in points:
            curvatures.append(self.mapper.get_manifold_curvature(point))
            mapped_points.append(self.mapper.map_forward(point))
        
        mapped_array = np.array(mapped_points)
        
        return {
            "num_points": len(points),
            "curvature": {
                "mean": float(np.mean(curvatures)),
                "std": float(np.std(curvatures)),
                "min": float(np.min(curvatures)),
                "max": float(np.max(curvatures))
            },
            "mapped_space": {
                "mean": np.mean(mapped_array, axis=0).tolist(),
                "std": np.std(mapped_array, axis=0).tolist(),
                "covariance_det": float(np.linalg.det(np.cov(mapped_array.T) + 1e-8 * np.eye(mapped_array.shape[1])))
            }
        }
    
    def get_exploration_stats(self) -> Dict[str, Any]:
        if not self.exploration_history:
            return {"status": "no_explorations"}
        
        return {
            "num_explorations": len(self.exploration_history),
            "recent_history": self.exploration_history[-5:],
            "walker_count": len(self.walkers),
            "dimension": self.config.dimension
        }
    
    def reset(self) -> None:
        self.walkers = []
        self.exploration_history = []
        
        self.mapper = NonlinearMapper(
            input_dim=self.config.dimension,
            output_dim=self.config.dimension,
            num_layers=3
        )
        
        self.logger.info("Latent space explorer reset")
