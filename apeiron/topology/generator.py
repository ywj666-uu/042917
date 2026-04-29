import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
from copy import deepcopy
from abc import ABC, abstractmethod

from ..core.config import TopologyConfig
from ..utils.helpers import set_random_seeds


@dataclass
class LayerConfig:
    layer_type: str
    units: int
    activation: str
    dropout: float
    use_batch_norm: bool
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_type": self.layer_type,
            "units": self.units,
            "activation": self.activation,
            "dropout": self.dropout,
            "use_batch_norm": self.use_batch_norm,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LayerConfig":
        return cls(
            layer_type=data["layer_type"],
            units=data["units"],
            activation=data["activation"],
            dropout=data["dropout"],
            use_batch_norm=data["use_batch_norm"],
            metadata=data.get("metadata", {})
        )


@dataclass
class NetworkArchitecture:
    layers: List[LayerConfig]
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    fitness: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __len__(self) -> int:
        return len(self.layers)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "layers": [layer.to_dict() for layer in self.layers],
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "fitness": self.fitness,
            "metadata": self.metadata,
            "num_layers": len(self.layers),
            "total_params": self._calculate_total_params()
        }
    
    def _calculate_total_params(self) -> int:
        total = 0
        prev_units = self.input_shape[-1] if self.input_shape else 0
        
        for layer in self.layers:
            if layer.layer_type in ["dense", "attention"]:
                total += prev_units * layer.units + layer.units
            elif layer.layer_type == "conv2d":
                kernel_size = layer.metadata.get("kernel_size", 3)
                total += kernel_size * kernel_size * prev_units * layer.units + layer.units
            elif layer.layer_type in ["lstm", "gru"]:
                total += 4 * (prev_units * layer.units + layer.units * layer.units + layer.units)
            prev_units = layer.units
        
        return total
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NetworkArchitecture":
        return cls(
            layers=[LayerConfig.from_dict(layer) for layer in data["layers"]],
            input_shape=tuple(data["input_shape"]),
            output_shape=tuple(data["output_shape"]),
            fitness=data.get("fitness", 0.0),
            metadata=data.get("metadata", {})
        )


class BaseTopologyStrategy(ABC):
    @abstractmethod
    def generate(self, latent_features: Any, task_type: str) -> NetworkArchitecture:
        pass
    
    @abstractmethod
    def mutate(self, architecture: NetworkArchitecture) -> NetworkArchitecture:
        pass
    
    @abstractmethod
    def crossover(self, parent1: NetworkArchitecture, 
                  parent2: NetworkArchitecture) -> NetworkArchitecture:
        pass


class EvolutionaryTopologyStrategy(BaseTopologyStrategy):
    def __init__(self, config: TopologyConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.rng = np.random.RandomState(42)
        
        self.activation_functions = ["relu", "leaky_relu", "tanh", "sigmoid", "gelu", "swish"]
        
        self.task_specific_layers = {
            "code_generation": ["lstm", "gru", "attention", "dense"],
            "image_processing": ["conv2d", "attention", "dense"],
            "time_series": ["lstm", "gru", "dense"],
            "default": ["dense", "attention", "lstm", "gru"]
        }
    
    def _get_layer_types_for_task(self, task_type: str) -> List[str]:
        return self.task_specific_layers.get(task_type, self.task_specific_layers["default"])
    
    def _sample_layer(self, prev_units: int, 
                      available_layer_types: List[str],
                      is_first: bool = False,
                      is_last: bool = False) -> LayerConfig:
        layer_type = self.rng.choice(available_layer_types)
        
        if is_last:
            layer_type = "dense"
        
        if layer_type == "conv2d":
            units = int(2 ** self.rng.randint(4, 8))
        else:
            min_units = self.config.min_neurons
            max_units = self.config.max_neurons
            
            if is_first and prev_units > 0:
                max_units = min(max_units, prev_units * 2)
            
            units = int(2 ** self.rng.randint(
                int(np.log2(min_units)),
                int(np.log2(max_units)) + 1
            ))
        
        activation = self.rng.choice(self.activation_functions)
        dropout = self.rng.uniform(0.0, 0.3)
        use_batch_norm = self.rng.random() > 0.5
        
        metadata = {}
        if layer_type == "conv2d":
            metadata["kernel_size"] = int(self.rng.choice([3, 5, 7]))
            metadata["strides"] = int(self.rng.choice([1, 2]))
            metadata["padding"] = "same" if self.rng.random() > 0.3 else "valid"
        elif layer_type == "attention":
            metadata["num_heads"] = int(self.rng.choice([2, 4, 8, 16]))
        elif layer_type in ["lstm", "gru"]:
            metadata["return_sequences"] = not is_last
            metadata["bidirectional"] = self.rng.random() > 0.5
        
        return LayerConfig(
            layer_type=layer_type,
            units=units,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            metadata=metadata
        )
    
    def generate(self, latent_features: Any, task_type: str) -> NetworkArchitecture:
        latent_vector = self._extract_vector(latent_features)
        
        available_layer_types = self._get_layer_types_for_task(task_type)
        
        feature_complexity = np.mean(np.abs(latent_vector))
        num_layers = int(np.clip(
            self.config.min_layers + feature_complexity * 5,
            self.config.min_layers,
            self.config.max_layers
        ))
        
        input_dim = len(latent_vector)
        input_shape = (input_dim,)
        
        output_dim = int(np.clip(
            input_dim * (0.5 + self.rng.random() * 1.5),
            self.config.min_neurons,
            self.config.max_neurons
        ))
        output_shape = (output_dim,)
        
        layers = []
        prev_units = input_dim
        
        for i in range(num_layers):
            is_first = i == 0
            is_last = i == num_layers - 1
            
            layer = self._sample_layer(
                prev_units,
                available_layer_types,
                is_first=is_first,
                is_last=is_last
            )
            
            if is_last:
                layer.units = output_dim
                layer.activation = "linear"
            
            layers.append(layer)
            prev_units = layer.units
        
        architecture = NetworkArchitecture(
            layers=layers,
            input_shape=input_shape,
            output_shape=output_shape,
            metadata={
                "task_type": task_type,
                "latent_feature_mean": float(np.mean(latent_vector)),
                "latent_feature_std": float(np.std(latent_vector)),
                "generation_strategy": "evolutionary"
            }
        )
        
        return architecture
    
    def _extract_vector(self, features: Any) -> np.ndarray:
        if hasattr(features, 'vector'):
            return np.array(features.vector)
        elif isinstance(features, np.ndarray):
            return features
        elif isinstance(features, list):
            return np.array(features)
        else:
            return np.array([float(x) for x in features]) if hasattr(features, '__iter__') else np.array([0.0])
    
    def mutate(self, architecture: NetworkArchitecture) -> NetworkArchitecture:
        mutated = deepcopy(architecture)
        
        mutation_type = self.rng.choice([
            "add_layer",
            "remove_layer",
            "modify_layer",
            "swap_layers"
        ])
        
        num_layers = len(mutated.layers)
        
        if mutation_type == "add_layer" and num_layers < self.config.max_layers:
            insert_pos = self.rng.randint(0, num_layers + 1)
            prev_units = (mutated.input_shape[-1] if insert_pos == 0 
                         else mutated.layers[insert_pos - 1].units)
            
            new_layer = self._sample_layer(prev_units, self.config.layer_types)
            mutated.layers.insert(insert_pos, new_layer)
            mutated.metadata["mutation"] = f"added_layer_at_{insert_pos}"
            
        elif mutation_type == "remove_layer" and num_layers > self.config.min_layers:
            remove_pos = self.rng.randint(0, num_layers)
            del mutated.layers[remove_pos]
            mutated.metadata["mutation"] = f"removed_layer_at_{remove_pos}"
            
        elif mutation_type == "modify_layer" and num_layers > 0:
            modify_pos = self.rng.randint(0, num_layers)
            layer = mutated.layers[modify_pos]
            
            param_to_modify = self.rng.choice(["units", "activation", "dropout", "layer_type"])
            
            if param_to_modify == "units":
                scale = self.rng.choice([0.5, 0.75, 1.25, 1.5, 2.0])
                new_units = int(np.clip(
                    layer.units * scale,
                    self.config.min_neurons,
                    self.config.max_neurons
                ))
                layer.units = int(2 ** np.round(np.log2(new_units)))
                
            elif param_to_modify == "activation":
                layer.activation = self.rng.choice([
                    a for a in self.activation_functions if a != layer.activation
                ])
                
            elif param_to_modify == "dropout":
                layer.dropout = np.clip(
                    layer.dropout + self.rng.uniform(-0.1, 0.1),
                    0.0,
                    0.5
                )
                
            elif param_to_modify == "layer_type":
                layer.layer_type = self.rng.choice([
                    t for t in self.config.layer_types if t != layer.layer_type
                ])
            
            mutated.metadata["mutation"] = f"modified_layer_{modify_pos}_{param_to_modify}"
            
        elif mutation_type == "swap_layers" and num_layers >= 2:
            pos1, pos2 = self.rng.choice(num_layers, 2, replace=False)
            mutated.layers[pos1], mutated.layers[pos2] = mutated.layers[pos2], mutated.layers[pos1]
            mutated.metadata["mutation"] = f"swapped_layers_{pos1}_{pos2}"
        
        return mutated
    
    def crossover(self, parent1: NetworkArchitecture, 
                  parent2: NetworkArchitecture) -> NetworkArchitecture:
        min_layers = min(len(parent1.layers), len(parent2.layers))
        
        if min_layers < 2:
            return deepcopy(parent1 if self.rng.random() > 0.5 else parent2)
        
        crossover_point = self.rng.randint(1, min_layers)
        
        child_layers = (
            deepcopy(parent1.layers[:crossover_point]) +
            deepcopy(parent2.layers[crossover_point:])
        )
        
        for i in range(1, len(child_layers)):
            prev_units = child_layers[i-1].units
            current = child_layers[i]
            
            if current.layer_type in ["dense", "attention"]:
                pass
        
        input_shape = parent1.input_shape if self.rng.random() > 0.5 else parent2.input_shape
        output_shape = parent1.output_shape if self.rng.random() > 0.5 else parent2.output_shape
        
        child = NetworkArchitecture(
            layers=child_layers,
            input_shape=input_shape,
            output_shape=output_shape,
            metadata={
                "parent1_fitness": parent1.fitness,
                "parent2_fitness": parent2.fitness,
                "crossover_point": crossover_point
            }
        )
        
        return child


class TopologyGenerator:
    def __init__(self, config: TopologyConfig, logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.topology")
        
        set_random_seeds(42)
        
        self.strategy = EvolutionaryTopologyStrategy(config, self.logger)
        
        self.population: List[NetworkArchitecture] = []
        self.generation_history: List[Dict[str, Any]] = []
        
        self.logger.info(f"Topology generator initialized with population size: {config.population_size}")
    
    def generate(self, latent_features: Any, 
                task_type: str = "default",
                num_generations: int = 10) -> NetworkArchitecture:
        self.logger.info(f"Generating topology for task: {task_type}")
        
        if not self.population:
            self._initialize_population(latent_features, task_type)
        
        best_architecture = None
        best_fitness = -float('inf')
        
        for generation in range(num_generations):
            self._evaluate_population(latent_features)
            
            current_best = max(self.population, key=lambda x: x.fitness)
            
            if current_best.fitness > best_fitness:
                best_fitness = current_best.fitness
                best_architecture = deepcopy(current_best)
            
            self.generation_history.append({
                "generation": generation,
                "best_fitness": best_fitness,
                "population_mean_fitness": float(np.mean([a.fitness for a in self.population])),
                "population_std_fitness": float(np.std([a.fitness for a in self.population]))
            })
            
            if generation < num_generations - 1:
                self._evolve_population()
        
        self.logger.info(f"Topology generation complete. Best fitness: {best_fitness:.4f}")
        
        return best_architecture
    
    def _initialize_population(self, latent_features: Any, task_type: str) -> None:
        self.logger.debug(f"Initializing population with {self.config.population_size} individuals")
        
        self.population = []
        for _ in range(self.config.population_size):
            architecture = self.strategy.generate(latent_features, task_type)
            self.population.append(architecture)
    
    def _evaluate_population(self, latent_features: Any) -> None:
        for architecture in self.population:
            architecture.fitness = self._calculate_fitness(architecture, latent_features)
    
    def _calculate_fitness(self, architecture: NetworkArchitecture, 
                           latent_features: Any) -> float:
        latent_vector = self._extract_vector(latent_features)
        
        fitness = 0.0
        
        num_layers = len(architecture.layers)
        layer_complexity_score = 1.0 - abs(num_layers - 4) / 10.0
        fitness += layer_complexity_score * 0.3
        
        total_params = architecture._calculate_total_params()
        param_efficiency = 1.0 / (1 + total_params / 1e6)
        fitness += param_efficiency * 0.2
        
        for i, layer in enumerate(architecture.layers):
            if layer.layer_type == "dense":
                unit_ratio = layer.units / (architecture.input_shape[-1] if i == 0 else 256)
                if 0.25 <= unit_ratio <= 4.0:
                    fitness += 0.1
            elif layer.layer_type == "attention":
                if "num_heads" in layer.metadata:
                    num_heads = layer.metadata["num_heads"]
                    if layer.units % num_heads == 0:
                        fitness += 0.05
        
        feature_activation = np.mean(np.abs(latent_vector))
        if num_layers >= 2 and feature_activation > 0.3:
            fitness += 0.15
        
        if architecture.layers:
            first_layer = architecture.layers[0]
            if first_layer.dropout > 0.1:
                fitness += 0.05
            
            if first_layer.use_batch_norm:
                fitness += 0.05
        
        return max(0.0, fitness)
    
    def _extract_vector(self, features: Any) -> np.ndarray:
        if hasattr(features, 'vector'):
            return np.array(features.vector)
        elif isinstance(features, np.ndarray):
            return features
        elif isinstance(features, list):
            return np.array(features)
        else:
            return np.array([float(x) for x in features]) if hasattr(features, '__iter__') else np.array([0.0])
    
    def _evolve_population(self) -> None:
        sorted_population = sorted(self.population, key=lambda x: x.fitness, reverse=True)
        
        elite_count = int(self.config.population_size * 0.2)
        new_population = sorted_population[:elite_count]
        
        while len(new_population) < self.config.population_size:
            parent1 = self._tournament_select(sorted_population)
            parent2 = self._tournament_select(sorted_population)
            
            if self._should_crossover():
                child = self.strategy.crossover(parent1, parent2)
            else:
                child = deepcopy(parent1 if parent1.fitness > parent2.fitness else parent2)
            
            if self._should_mutate():
                child = self.strategy.mutate(child)
            
            new_population.append(child)
        
        self.population = new_population
    
    def _tournament_select(self, population: List[NetworkArchitecture], 
                           tournament_size: int = 3) -> NetworkArchitecture:
        indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament = [population[i] for i in indices]
        return max(tournament, key=lambda x: x.fitness)
    
    def _should_crossover(self) -> bool:
        return np.random.random() < self.config.crossover_rate
    
    def _should_mutate(self) -> bool:
        return np.random.random() < self.config.mutation_rate
    
    def get_evolution_history(self) -> List[Dict[str, Any]]:
        return self.generation_history
    
    def get_population_stats(self) -> Dict[str, Any]:
        if not self.population:
            return {"status": "no_population"}
        
        fitness_values = [a.fitness for a in self.population]
        
        return {
            "population_size": len(self.population),
            "num_generations": len(self.generation_history),
            "fitness": {
                "mean": float(np.mean(fitness_values)),
                "std": float(np.std(fitness_values)),
                "min": float(np.min(fitness_values)),
                "max": float(np.max(fitness_values))
            },
            "best_architecture": max(self.population, key=lambda x: x.fitness).to_dict()
        }
    
    def reset(self) -> None:
        self.population = []
        self.generation_history = []
        self.logger.info("Topology generator reset")
