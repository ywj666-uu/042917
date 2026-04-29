import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np
from copy import deepcopy
from abc import ABC, abstractmethod

from ..core.config import QuantumOptimizerConfig
from ..topology.generator import NetworkArchitecture, LayerConfig
from ..utils.helpers import set_random_seeds


@dataclass
class OptimizationResult:
    optimal_params: np.ndarray
    loss_history: List[float]
    quantum_metrics: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    converged: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimal_params": self.optimal_params.tolist() if isinstance(self.optimal_params, np.ndarray) else self.optimal_params,
            "loss_history": self.loss_history,
            "quantum_metrics": self.quantum_metrics,
            "metadata": self.metadata,
            "converged": self.converged,
            "final_loss": self.loss_history[-1] if self.loss_history else None
        }


class QuantumBit:
    def __init__(self, qubit_id: int, initial_state: Optional[Tuple[float, float]] = None):
        self.qubit_id = qubit_id
        if initial_state is None:
            theta = np.random.uniform(0, np.pi)
            phi = np.random.uniform(0, 2 * np.pi)
        else:
            theta, phi = initial_state
        
        self.alpha = np.cos(theta / 2)
        self.beta = np.exp(1j * phi) * np.sin(theta / 2)
        
        self._normalize()
    
    def _normalize(self) -> None:
        norm = np.sqrt(np.abs(self.alpha) ** 2 + np.abs(self.beta) ** 2)
        if norm > 0:
            self.alpha /= norm
            self.beta /= norm
    
    def measure(self) -> int:
        prob_0 = np.abs(self.alpha) ** 2
        return 0 if np.random.random() < prob_0 else 1
    
    def apply_hadamard(self) -> None:
        new_alpha = (self.alpha + self.beta) / np.sqrt(2)
        new_beta = (self.alpha - self.beta) / np.sqrt(2)
        self.alpha, self.beta = new_alpha, new_beta
    
    def apply_rotation_x(self, angle: float) -> None:
        cos = np.cos(angle / 2)
        sin = np.sin(angle / 2)
        new_alpha = cos * self.alpha - 1j * sin * self.beta
        new_beta = -1j * sin * self.alpha + cos * self.beta
        self.alpha, self.beta = new_alpha, new_beta
    
    def apply_rotation_y(self, angle: float) -> None:
        cos = np.cos(angle / 2)
        sin = np.sin(angle / 2)
        new_alpha = cos * self.alpha - sin * self.beta
        new_beta = sin * self.alpha + cos * self.beta
        self.alpha, self.beta = new_alpha, new_beta
    
    def apply_rotation_z(self, angle: float) -> None:
        self.beta = self.beta * np.exp(1j * angle)
    
    def get_expectation_value(self) -> float:
        return np.abs(self.beta) ** 2 - np.abs(self.alpha) ** 2
    
    def get_state_vector(self) -> np.ndarray:
        return np.array([self.alpha, self.beta])


class QuantumRegister:
    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self.qubits = [QuantumBit(i) for i in range(num_qubits)]
        self.entanglements: Dict[Tuple[int, int], float] = {}
    
    def entangle(self, qubit1: int, qubit2: int, strength: float = 1.0) -> None:
        if 0 <= qubit1 < self.num_qubits and 0 <= qubit2 < self.num_qubits:
            self.entanglements[(qubit1, qubit2)] = strength
    
    def apply_all_hadamard(self) -> None:
        for qubit in self.qubits:
            qubit.apply_hadamard()
    
    def measure_all(self) -> List[int]:
        return [qubit.measure() for qubit in self.qubits]
    
    def get_expectation_values(self) -> np.ndarray:
        return np.array([qubit.get_expectation_value() for qubit in self.qubits])
    
    def apply_parametric_rotation(self, params: np.ndarray) -> None:
        for i, qubit in enumerate(self.qubits):
            if i * 3 + 2 < len(params):
                qubit.apply_rotation_x(params[i * 3])
                qubit.apply_rotation_y(params[i * 3 + 1])
                qubit.apply_rotation_z(params[i * 3 + 2])


class VariationalQuantumCircuit:
    def __init__(self, num_qubits: int, num_layers: int, noise_scale: float = 0.1):
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.noise_scale = noise_scale
        self.register = QuantumRegister(num_qubits)
        
        self.num_params = num_layers * num_qubits * 3
        
        for layer in range(num_layers):
            for i in range(num_qubits):
                for j in range(i + 1, num_qubits):
                    if np.random.random() > 0.5:
                        self.register.entangle(i, j, np.random.uniform(0.1, 1.0))
    
    def _add_noise(self, params: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, self.noise_scale, params.shape)
        return params + noise
    
    def forward(self, params: np.ndarray, input_state: Optional[np.ndarray] = None) -> np.ndarray:
        if len(params) != self.num_params:
            params = np.resize(params, self.num_params)
        
        self.register = QuantumRegister(self.num_qubits)
        
        if input_state is not None:
            for i, qubit in enumerate(self.register.qubits):
                if i < len(input_state):
                    theta = input_state[i] * np.pi
                    qubit.apply_rotation_y(theta)
        
        for layer in range(self.num_layers):
            layer_params = params[layer * self.num_qubits * 3: (layer + 1) * self.num_qubits * 3]
            layer_params = self._add_noise(layer_params)
            
            for i, qubit in enumerate(self.register.qubits):
                if i * 3 + 2 < len(layer_params):
                    qubit.apply_rotation_x(layer_params[i * 3])
                    qubit.apply_rotation_y(layer_params[i * 3 + 1])
                    qubit.apply_rotation_z(layer_params[i * 3 + 2])
            
            self.register.apply_all_hadamard()
        
        return self.register.get_expectation_values()


class QuantumAnnealer:
    def __init__(self, num_qubits: int, temperature: float = 1.0, noise_scale: float = 0.1):
        self.num_qubits = num_qubits
        self.initial_temperature = temperature
        self.current_temperature = temperature
        self.noise_scale = noise_scale
        self.register = QuantumRegister(num_qubits)
        
        self.hamiltonian = np.random.randn(num_qubits, num_qubits) * 0.1
        self.hamiltonian = (self.hamiltonian + self.hamiltonian.T) / 2
        
        self.bias = np.random.randn(num_qubits) * 0.1
    
    def _calculate_energy(self, state: np.ndarray) -> float:
        energy = 0.0
        
        for i in range(self.num_qubits):
            energy += self.bias[i] * state[i]
        
        for i in range(self.num_qubits):
            for j in range(i + 1, self.num_qubits):
                energy += self.hamiltonian[i, j] * state[i] * state[j]
        
        return energy
    
    def anneal(self, 
               objective_fn: Callable[[np.ndarray], float],
               num_steps: int = 100,
               cooling_rate: float = 0.95) -> Tuple[np.ndarray, List[float]]:
        self.current_temperature = self.initial_temperature
        
        current_state = np.random.choice([-1, 1], self.num_qubits)
        current_energy = objective_fn(current_state)
        
        best_state = current_state.copy()
        best_energy = current_energy
        
        energy_history = [current_energy]
        
        for step in range(num_steps):
            flip_idx = np.random.randint(self.num_qubits)
            candidate_state = current_state.copy()
            candidate_state[flip_idx] *= -1
            
            candidate_energy = objective_fn(candidate_state)
            delta_energy = candidate_energy - current_energy
            
            if delta_energy < 0:
                current_state = candidate_state
                current_energy = candidate_energy
                
                if current_energy < best_energy:
                    best_state = current_state.copy()
                    best_energy = current_energy
            else:
                acceptance_prob = np.exp(-delta_energy / (self.current_temperature + 1e-8))
                if np.random.random() < acceptance_prob:
                    current_state = candidate_state
                    current_energy = candidate_energy
            
            self.current_temperature *= cooling_rate
            energy_history.append(current_energy)
            
            if step % 10 == 0:
                quantum_tunneling = np.random.random() < self.noise_scale
                if quantum_tunneling:
                    num_flips = max(1, int(self.noise_scale * self.num_qubits))
                    flip_indices = np.random.choice(self.num_qubits, num_flips, replace=False)
                    current_state[flip_indices] *= -1
                    current_energy = objective_fn(current_state)
        
        return best_state, energy_history


class QuantumOptimizer:
    def __init__(self, config: QuantumOptimizerConfig, logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.quantum")
        
        set_random_seeds(42)
        
        self.vqc = VariationalQuantumCircuit(
            num_qubits=config.num_qubits,
            num_layers=config.num_layers,
            noise_scale=config.noise_scale
        )
        
        if config.use_quantum_annealing:
            self.annealer = QuantumAnnealer(
                num_qubits=config.num_qubits,
                temperature=config.temperature,
                noise_scale=config.noise_scale
            )
        else:
            self.annealer = None
        
        self.optimization_history: List[Dict[str, Any]] = []
        self.best_params: Optional[np.ndarray] = None
        self.best_loss: float = float('inf')
        
        self.logger.info(f"Quantum optimizer initialized with {config.num_qubits} qubits, {config.num_layers} layers")
    
    def optimize(self, 
                latent_features: Any,
                architecture: Optional[NetworkArchitecture] = None,
                custom_objective: Optional[Callable] = None,
                epochs: Optional[int] = None) -> Dict[str, Any]:
        epochs = epochs if epochs else self.config.epochs
        
        self.logger.info(f"Starting quantum-inspired optimization for {epochs} epochs")
        
        latent_vector = self._extract_vector(latent_features)
        
        if custom_objective is None:
            objective_fn = self._create_default_objective(latent_vector, architecture)
        else:
            objective_fn = custom_objective
        
        initial_params = self._initialize_params(latent_vector)
        
        if self.annealer is not None:
            self.logger.info("Using quantum annealing for global optimization")
            annealed_state, anneal_history = self.annealer.anneal(
                lambda s: objective_fn(self._state_to_params(s, initial_params.shape)),
                num_steps=epochs // 2
            )
            initial_params = self._state_to_params(annealed_state, initial_params.shape)
        
        self.logger.info("Starting variational quantum optimization")
        optimal_params, loss_history = self._variational_optimization(
            initial_params,
            objective_fn,
            latent_vector,
            epochs=epochs // 2
        )
        
        quantum_metrics = {
            "num_qubits": self.config.num_qubits,
            "num_layers": self.config.num_layers,
            "final_temperature": getattr(self.annealer, 'current_temperature', None),
            "total_evaluations": len(loss_history),
            "improvement": self.best_loss - loss_history[-1] if loss_history else 0
        }
        
        result = OptimizationResult(
            optimal_params=optimal_params,
            loss_history=loss_history,
            quantum_metrics=quantum_metrics,
            metadata={
                "initial_params_shape": initial_params.shape,
                "latent_feature_mean": float(np.mean(latent_vector)),
                "used_annealing": self.annealer is not None
            },
            converged=self._check_convergence(loss_history)
        )
        
        self.optimization_history.append({
            "timestamp": np.datetime64('now').astype(str),
            "best_loss": self.best_loss,
            "metrics": quantum_metrics
        })
        
        self.logger.info(f"Optimization complete. Final loss: {loss_history[-1] if loss_history else 'N/A'}")
        
        return {
            "params": optimal_params,
            "history": loss_history,
            "result": result,
            "metrics": quantum_metrics
        }
    
    def _extract_vector(self, features: Any) -> np.ndarray:
        if hasattr(features, 'vector'):
            return np.array(features.vector)
        elif isinstance(features, np.ndarray):
            return features
        elif isinstance(features, list):
            return np.array(features)
        else:
            return np.array([float(x) for x in features]) if hasattr(features, '__iter__') else np.array([0.0])
    
    def _initialize_params(self, latent_vector: np.ndarray) -> np.ndarray:
        param_size = self.vqc.num_params + len(latent_vector) // 2
        
        params = np.random.randn(param_size) * 0.01
        
        for i, val in enumerate(latent_vector[:self.vqc.num_params]):
            params[i] = val * 0.1
        
        return params
    
    def _state_to_params(self, state: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        scaled = (state + 1) / 2
        params = np.zeros(target_shape[0] if isinstance(target_shape, tuple) else target_shape)
        
        for i in range(len(params)):
            state_idx = i % len(state)
            params[i] = scaled[state_idx] * np.random.randn() * 0.1
        
        return params
    
    def _create_default_objective(self, 
                                   latent_vector: np.ndarray,
                                   architecture: Optional[NetworkArchitecture]) -> Callable[[np.ndarray], float]:
        def objective(params: np.ndarray) -> float:
            quantum_output = self.vqc.forward(params, latent_vector)
            
            similarity = np.dot(quantum_output, latent_vector[:len(quantum_output)]) / (
                np.linalg.norm(quantum_output) * np.linalg.norm(latent_vector[:len(quantum_output)]) + 1e-8
            )
            
            param_reg = np.sum(params ** 2) * 0.001
            
            diversity = -np.var(quantum_output) * 0.1
            
            loss = -similarity + param_reg + diversity
            
            return float(loss)
        
        return objective
    
    def _variational_optimization(self,
                                   initial_params: np.ndarray,
                                   objective_fn: Callable[[np.ndarray], float],
                                   latent_vector: np.ndarray,
                                   epochs: int) -> Tuple[np.ndarray, List[float]]:
        params = initial_params.copy()
        loss_history = []
        
        best_params = params.copy()
        best_loss = float('inf')
        
        learning_rate = self.config.learning_rate
        
        for epoch in range(epochs):
            loss = objective_fn(params)
            loss_history.append(loss)
            
            if loss < best_loss:
                best_loss = loss
                best_params = params.copy()
                
                if best_loss < self.best_loss:
                    self.best_loss = best_loss
                    self.best_params = best_params.copy()
            
            grad = self._estimate_gradient(params, objective_fn)
            
            params -= learning_rate * grad
            
            quantum_noise = np.random.normal(0, self.config.noise_scale * 0.1, params.shape)
            params += quantum_noise
            
            learning_rate *= 0.99
            
            if epoch % 10 == 0:
                self.logger.debug(f"Epoch {epoch}: Loss = {loss:.6f}, Best = {best_loss:.6f}")
        
        return best_params, loss_history
    
    def _estimate_gradient(self, 
                           params: np.ndarray,
                           objective_fn: Callable[[np.ndarray], float],
                           epsilon: float = 1e-4) -> np.ndarray:
        grad = np.zeros_like(params)
        
        for i in range(len(params)):
            params_plus = params.copy()
            params_plus[i] += epsilon
            
            params_minus = params.copy()
            params_minus[i] -= epsilon
            
            loss_plus = objective_fn(params_plus)
            loss_minus = objective_fn(params_minus)
            
            grad[i] = (loss_plus - loss_minus) / (2 * epsilon)
        
        quantum_perturbation = np.random.normal(0, self.config.noise_scale * 0.01, grad.shape)
        grad += quantum_perturbation
        
        return grad
    
    def _check_convergence(self, loss_history: List[float], patience: int = 10) -> bool:
        if len(loss_history) < patience:
            return False
        
        recent = loss_history[-patience:]
        improvements = [recent[i] - recent[i+1] for i in range(len(recent)-1)]
        
        if all(abs(imp) < 1e-6 for imp in improvements):
            return True
        
        if all(imp > 0 for imp in improvements):
            return False
        
        return False
    
    def get_optimization_stats(self) -> Dict[str, Any]:
        if not self.optimization_history:
            return {"status": "no_optimizations"}
        
        return {
            "num_optimizations": len(self.optimization_history),
            "best_loss": self.best_loss,
            "has_best_params": self.best_params is not None,
            "recent_history": self.optimization_history[-5:],
            "vqc_info": {
                "num_qubits": self.vqc.num_qubits,
                "num_layers": self.vqc.num_layers,
                "num_params": self.vqc.num_params
            }
        }
    
    def reset(self) -> None:
        self.optimization_history = []
        self.best_params = None
        self.best_loss = float('inf')
        
        self.vqc = VariationalQuantumCircuit(
            num_qubits=self.config.num_qubits,
            num_layers=self.config.num_layers,
            noise_scale=self.config.noise_scale
        )
        
        if self.config.use_quantum_annealing:
            self.annealer = QuantumAnnealer(
                num_qubits=self.config.num_qubits,
                temperature=self.config.temperature,
                noise_scale=self.config.noise_scale
            )
        
        self.logger.info("Quantum optimizer reset")
