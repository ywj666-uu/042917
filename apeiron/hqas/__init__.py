"""
混合变分量子求解器 (Hybrid Quantum-Annealing Solver - HQAS)
============================================================

本模块实现混合变分量子求解器，是对通用QAOA/VQE的改进。

核心创新点:
    1. 放弃通用的QAOA/VQE，采用"微量子、宏经典"融合策略
    2. 利用量子电路生成种群的非高斯变异分布
    3. 直接在经典进化算法框架内嵌入量子纠缠算子
    4. 规避复杂的量子-经典数据转换
    5. 实现真正的高效融合

架构:
    ┌────────────────────────────────────────────────────────────────┐
    │              HQAS: 微量子、宏经典 架构                            │
    ├────────────────────────────────────────────────────────────────┤
    │                                                                  │
    │  经典进化算法 (Classical Evolutionary Algorithm)                 │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐    │  │
    │  │  │  初始化   │─►│  评估   │─►│  选择   │─►│  变异   │    │  │
    │  │  └─────────┘  └─────────┘  └─────────┘  └────┬────┘    │  │
    │  │                                                   │         │  │
    │  │  ┌─────────────────────────────────────────────┐ │         │  │
    │  │  │         量子辅助变异 (Quantum-Assisted)      │ │         │  │
    │  │  │                                              │ │         │  │
    │  │  │  ┌─────────────┐    ┌─────────────────┐   │ │         │  │
    │  │  │  │  量子电路生成 │───►│  量子态概率分布   │   │ │         │  │
    │  │  │  │ (变分参数化)  │    │ (非高斯、多峰)    │   │ │         │  │
    │  │  │  └─────────────┘    └─────────────────┘   │ │         │  │
    │  │  │           │                       │          │ │         │  │
    │  │  │           ▼                       ▼          │ │         │  │
    │  │  │  ┌─────────────────────────────────────┐   │ │         │  │
    │  │  │  │     量子纠缠变异算子                 │   │ │         │  │
    │  │  │  │  • 量子态 → 经典变异分布             │   │ │         │  │
    │  │  │  │  • 量子相关性 → 变量间依赖            │   │ │         │  │
    │  │  │  │  • 量子相位 → 变异方向               │   │ │         │  │
    │  │  │  └─────────────────────────────────────┘   │ │         │  │
    │  │  └─────────────────────────────────────────────┘ │         │  │
    │  │                                                   │         │  │
    │  │                                                   ▼         │  │
    │  │  ┌─────────┐  ┌─────────┐  ┌─────────┐              │  │
    │  │  │  交叉   │◄─│  替换   │◄─│  新种群  │◄─────────────┘  │
    │  │  └─────────┘  └─────────┘  └─────────┘                 │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                                                                  │
    │  量子部分 (微量子)                                               │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │  特点:                                                       │  │
    │  │  • 仅使用少量量子位 (4-8 qubits)                           │  │
    │  │  • 用于生成变异分布，而非直接求解问题                        │  │
    │  │  • 量子纠缠用于建模变量间的相关性                            │  │
    │  │  • 非高斯分布用于跳出局部最优                                │  │
    │  │                                                              │  │
    │  │  优势:                                                       │  │
    │  │  • 避免完整问题的量子编码                                     │  │
    │  │  • 减少量子-经典通信开销                                     │  │
    │  │  • 充分利用经典算法的成熟性                                  │  │
    │  │  • 量子部分可灵活替换为模拟器                                 │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                                                                  │
    └────────────────────────────────────────────────────────────────┘

关键设计选择:
    1. 放弃QAOA/VQE: 这些算法需要将完整问题编码到量子态，
       对于高维问题扩展性差，且量子-经典转换复杂。
    
    2. 采用微量子策略: 仅使用4-8量子位，专门用于生成变异分布。
       量子电路的输出是概率分布，直接映射到经典变异算子。
    
    3. 量子纠缠算子: 利用量子纠缠来建模设计变量间的相关性，
       这是经典高斯变异难以捕获的。
    
    4. 非高斯变异分布: 量子态的概率分布天然是非高斯的、多峰的，
       有助于跳出局部最优。
"""

import logging
from typing import (
    Any, Dict, List, Optional, Tuple, Union, Callable,
    Protocol, runtime_checkable
)
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
import json
import math
from abc import ABC, abstractmethod
from collections import deque
import numpy as np
import warnings

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from qiskit import QuantumCircuit, Aer
    from qiskit.quantum_info import Statevector, partial_trace
    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False


class VariationType(Enum):
    GAUSSIAN = "gaussian"
    QUANTUM_STATE = "quantum_state"
    QUANTUM_ENTANGLED = "quantum_entangled"
    QUANTUM_PHASE = "quantum_phase"
    MIXED = "mixed"


class CircuitType(Enum):
    HARDWARE_EFFICIENT = "hardware_efficient"
    ENTANGLEMENT_SPECIFIC = "entanglement_specific"
    PHASE_ESTIMATION = "phase_estimation"
    CUSTOM = "custom"


@dataclass
class QuantumVariationalParams:
    num_qubits: int = 4
    num_layers: int = 2
    circuit_type: CircuitType = CircuitType.HARDWARE_EFFICIENT
    
    rotation_angles: Optional[np.ndarray] = None
    entanglement_strength: float = 0.5
    phase_offset: float = 0.0
    
    use_entanglement: bool = True
    use_phase_kickback: bool = False
    
    learning_rate: float = 0.01
    update_frequency: int = 10
    
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VariationDistribution:
    variation_type: VariationType
    num_variables: int
    
    mean: np.ndarray
    covariance: Optional[np.ndarray] = None
    
    quantum_state: Optional[Any] = None
    measurement_probabilities: Optional[np.ndarray] = None
    
    peak_locations: Optional[List[np.ndarray]] = None
    peak_heights: Optional[List[float]] = None
    
    entanglement_matrix: Optional[np.ndarray] = None
    
    samples: Optional[np.ndarray] = None
    
    def sample(self, num_samples: int = 1) -> np.ndarray:
        if self.samples is not None and len(self.samples) >= num_samples:
            return self.samples[:num_samples].copy()
        
        if self.quantum_state is not None and self.measurement_probabilities is not None:
            return self._sample_from_quantum(num_samples)
        
        if self.covariance is not None:
            return np.random.multivariate_normal(self.mean, self.covariance, num_samples)
        
        if self.peak_locations and self.peak_heights:
            return self._sample_from_peaks(num_samples)
        
        return np.random.normal(
            self.mean, 
            np.ones(len(self.mean)) * 0.1,
            (num_samples, len(self.mean))
        )
    
    def _sample_from_quantum(self, num_samples: int) -> np.ndarray:
        if self.measurement_probabilities is None:
            return self._sample_from_peaks(num_samples)
        
        n_vars = self.num_variables
        n_qubits_needed = int(np.ceil(np.log2(n_vars + 1)))
        
        if self.peak_locations is None:
            peaks = []
            probs = self.measurement_probabilities.flatten()
            
            for i, p in enumerate(probs):
                if p > 1e-6:
                    binary = format(i, f'0{int(np.ceil(np.log2(len(probs))))}b')
                    peak = np.array([int(b) for b in binary[:n_vars]]) * 0.5 + 0.25
                    peaks.append(peak)
            
            self.peak_locations = peaks
            self.peak_heights = list(probs[:len(peaks)])
        
        return self._sample_from_peaks(num_samples)
    
    def _sample_from_peaks(self, num_samples: int) -> np.ndarray:
        if not self.peak_locations:
            return np.random.normal(
                self.mean,
                np.ones(len(self.mean)) * 0.1,
                (num_samples, len(self.mean))
            )
        
        samples = []
        heights = np.array(self.peak_heights)
        heights = heights / heights.sum()
        
        for _ in range(num_samples):
            peak_idx = np.random.choice(len(self.peak_locations), p=heights)
            peak = self.peak_locations[peak_idx]
            
            spread = 0.05 / (1 + self.entanglement_matrix.sum() if self.entanglement_matrix is not None else 0)
            sample = peak + np.random.normal(0, spread, len(peak))
            sample = np.clip(sample, 0, 1)
            
            samples.append(sample)
        
        return np.array(samples)


class QuantumCircuitBuilder:
    def __init__(
        self,
        num_qubits: int = 4,
        num_layers: int = 2,
        circuit_type: CircuitType = CircuitType.HARDWARE_EFFICIENT,
        logger: Optional[logging.Logger] = None,
    ):
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.circuit_type = circuit_type
        self.logger = logger or logging.getLogger("HQAS.CircuitBuilder")
        
        self._params: Optional[np.ndarray] = None
        self._initialize_params()
    
    def _initialize_params(self):
        num_params_per_layer = self.num_qubits * 3
        
        if self.circuit_type == CircuitType.ENTANGLEMENT_SPECIFIC:
            num_params_per_layer += self.num_qubits * (self.num_qubits - 1) // 2
        
        total_params = self.num_layers * num_params_per_layer
        self._params = np.random.uniform(0, 2 * np.pi, total_params)
    
    def get_params(self) -> np.ndarray:
        return self._params.copy()
    
    def set_params(self, params: np.ndarray):
        if len(params) != len(self._params):
            raise ValueError(f"Expected {len(self._params)} params, got {len(params)}")
        self._params = params.copy()
    
    def build_circuit(self) -> Any:
        if HAS_QISKIT:
            return self._build_qiskit_circuit()
        else:
            self.logger.warning("Qiskit not available, returning None")
            return None
    
    def _build_qiskit_circuit(self) -> QuantumCircuit:
        qc = QuantumCircuit(self.num_qubits)
        
        param_idx = 0
        params = self._params
        
        for qubit in range(self.num_qubits):
            qc.h(qubit)
        
        for layer in range(self.num_layers):
            if self.circuit_type == CircuitType.HARDWARE_EFFICIENT:
                for qubit in range(self.num_qubits):
                    qc.rx(params[param_idx], qubit)
                    param_idx += 1
                    qc.rz(params[param_idx], qubit)
                    param_idx += 1
                    qc.ry(params[param_idx], qubit)
                    param_idx += 1
                
                for qubit in range(0, self.num_qubits - 1, 2):
                    qc.cx(qubit, qubit + 1)
                
                for qubit in range(1, self.num_qubits - 1, 2):
                    if qubit + 1 < self.num_qubits:
                        qc.cx(qubit, qubit + 1)
            
            elif self.circuit_type == CircuitType.ENTANGLEMENT_SPECIFIC:
                for qubit in range(self.num_qubits):
                    qc.rx(params[param_idx], qubit)
                    param_idx += 1
                    qc.rz(params[param_idx], qubit)
                    param_idx += 1
                    qc.ry(params[param_idx], qubit)
                    param_idx += 1
                
                for i in range(self.num_qubits):
                    for j in range(i + 1, self.num_qubits):
                        theta = params[param_idx]
                        param_idx += 1
                        
                        qc.cx(i, j)
                        qc.rz(theta, j)
                        qc.cx(i, j)
        
        return qc
    
    def simulate_statevector(self) -> Tuple[np.ndarray, np.ndarray]:
        if HAS_QISKIT:
            qc = self.build_circuit()
            if qc is None:
                return self._fallback_simulation()
            
            state = Statevector.from_instruction(qc)
            probabilities = np.abs(state.data) ** 2
            
            return state.data, probabilities
        else:
            return self._fallback_simulation()
    
    def _fallback_simulation(self) -> Tuple[np.ndarray, np.ndarray]:
        self.logger.warning("Using fallback simulation (classical)")
        
        n_states = 2 ** self.num_qubits
        params = self._params
        
        probabilities = np.ones(n_states) / n_states
        
        for i in range(min(len(params) // 3, self.num_layers)):
            phase_factor = np.cos(params[i * 3]) + np.sin(params[i * 3 + 1])
            peak_idx = int(abs(phase_factor) * (n_states - 1))
            
            probabilities[peak_idx] *= 2.0
            if peak_idx + 1 < n_states:
                probabilities[peak_idx + 1] *= 1.5
            if peak_idx - 1 >= 0:
                probabilities[peak_idx - 1] *= 1.5
        
        probabilities = probabilities / probabilities.sum()
        
        statevector = np.sqrt(probabilities) * np.exp(1j * params[:n_states] if len(params) >= n_states else 0)
        
        return statevector, probabilities
    
    def estimate_entanglement(self, statevector: np.ndarray) -> np.ndarray:
        n_qubits = self.num_qubits
        entanglement_matrix = np.zeros((n_qubits, n_qubits))
        
        if not HAS_QISKIT:
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    entanglement_matrix[i, j] = 0.3 * np.abs(self._params[0])
                    entanglement_matrix[j, i] = entanglement_matrix[i, j]
            return entanglement_matrix
        
        try:
            state = Statevector(statevector)
            
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    other_qubits = [k for k in range(n_qubits) if k not in [i, j]]
                    
                    if other_qubits:
                        reduced = partial_trace(state, other_qubits)
                    else:
                        reduced = state.data.copy().reshape(2, 2, 2, 2)
                        reduced = np.trace(reduced, axis1=0, axis2=1) if reduced.ndim == 4 else reduced
                    
                    if hasattr(reduced, 'data'):
                        rho = reduced.data
                    else:
                        rho = np.array(reduced)
                    
                    if rho.ndim == 2:
                        eigenvalues = np.linalg.eigvalsh(rho)
                        eigenvalues = np.clip(eigenvalues, 1e-10, 1)
                        entropy = -np.sum(eigenvalues * np.log2(eigenvalues))
                        
                        entanglement = np.clip(entropy / 2.0, 0, 1)
                        entanglement_matrix[i, j] = entanglement
                        entanglement_matrix[j, i] = entanglement
        except Exception as e:
            self.logger.debug(f"Entanglement estimation error: {e}")
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    entanglement_matrix[i, j] = 0.1
                    entanglement_matrix[j, i] = 0.1
        
        return entanglement_matrix


class QuantumVariationGenerator:
    def __init__(
        self,
        num_qubits: int = 4,
        num_layers: int = 2,
        circuit_type: CircuitType = CircuitType.HARDWARE_EFFICIENT,
        logger: Optional[logging.Logger] = None,
    ):
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.circuit_type = circuit_type
        self.logger = logger or logging.getLogger("HQAS.Generator")
        
        self._circuit_builder = QuantumCircuitBuilder(
            num_qubits=num_qubits,
            num_layers=num_layers,
            circuit_type=circuit_type,
            logger=self.logger,
        )
        
        self._update_count = 0
        self._performance_history: deque = deque(maxlen=100)
    
    def generate_distribution(
        self,
        num_variables: int,
        mean: Optional[np.ndarray] = None,
        parent_individual: Optional[np.ndarray] = None,
    ) -> VariationDistribution:
        if mean is None:
            mean = np.zeros(num_variables) if parent_individual is None else parent_individual.copy()
        
        if parent_individual is not None:
            self._adjust_params_for_parent(parent_individual)
        
        statevector, probabilities = self._circuit_builder.simulate_statevector()
        
        entanglement_matrix = self._circuit_builder.estimate_entanglement(statevector)
        
        peak_locations = self._extract_peaks_from_quantum_state(
            probabilities, num_variables, mean
        )
        
        distribution = VariationDistribution(
            variation_type=VariationType.QUANTUM_ENTANGLED,
            num_variables=num_variables,
            mean=mean.copy(),
            quantum_state=statevector,
            measurement_probabilities=probabilities,
            peak_locations=peak_locations,
            peak_heights=[max(probabilities) * 0.8] * len(peak_locations) if len(peak_locations) > 0 else [0.5],
            entanglement_matrix=entanglement_matrix,
        )
        
        return distribution
    
    def _adjust_params_for_parent(self, parent: np.ndarray):
        params = self._circuit_builder.get_params()
        
        for i in range(min(len(parent), len(params) // 3)):
            phase_offset = parent[i] * 2 * np.pi
            params[i * 3] = (params[i * 3] + phase_offset) % (2 * np.pi)
        
        self._circuit_builder.set_params(params)
    
    def _extract_peaks_from_quantum_state(
        self,
        probabilities: np.ndarray,
        num_variables: int,
        base_mean: np.ndarray,
    ) -> List[np.ndarray]:
        n_states = len(probabilities)
        n_qubits = int(np.log2(n_states))
        
        peaks = []
        
        sorted_indices = np.argsort(probabilities)[::-1]
        
        for idx in sorted_indices[:min(8, n_states)]:
            if probabilities[idx] < 1e-3:
                continue
            
            binary = format(idx, f'0{n_qubits}b')
            
            peak = base_mean.copy()
            
            for var_idx in range(min(num_variables, n_qubits)):
                bit = int(binary[var_idx])
                
                if bit == 1:
                    peak[var_idx] = base_mean[var_idx] + 0.15
                else:
                    peak[var_idx] = base_mean[var_idx] - 0.15
                
                peak[var_idx] = np.clip(peak[var_idx], 0, 1)
            
            peaks.append(peak)
        
        if not peaks:
            peaks = [
                base_mean + np.random.normal(0, 0.1, len(base_mean))
                for _ in range(4)
            ]
            peaks = [np.clip(p, 0, 1) for p in peaks]
        
        return peaks
    
    def update_params(self, feedback: float, learning_rate: Optional[float] = None):
        lr = learning_rate if learning_rate is not None else 0.01
        
        params = self._circuit_builder.get_params()
        
        noise = np.random.normal(0, lr, len(params))
        if feedback < 0:
            noise = -noise
        
        params = (params + noise) % (2 * np.pi)
        self._circuit_builder.set_params(params)
        
        self._update_count += 1
        self._performance_history.append(feedback)
    
    def get_circuit_params(self) -> np.ndarray:
        return self._circuit_builder.get_params()
    
    def set_circuit_params(self, params: np.ndarray):
        self._circuit_builder.set_params(params)


class HQASMutationOperator:
    def __init__(
        self,
        num_qubits: int = 4,
        num_layers: int = 2,
        circuit_type: CircuitType = CircuitType.ENTANGLEMENT_SPECIFIC,
        mutation_rate: float = 0.1,
        use_quantum_entanglement: bool = True,
        logger: Optional[logging.Logger] = None,
    ):
        self.mutation_rate = mutation_rate
        self.use_quantum_entanglement = use_quantum_entanglement
        self.logger = logger or logging.getLogger("HQAS.Mutation")
        
        self._quantum_generator = QuantumVariationGenerator(
            num_qubits=num_qubits,
            num_layers=num_layers,
            circuit_type=circuit_type,
            logger=self.logger,
        )
        
        self._quantum_usage_count = 0
        self._classical_usage_count = 0
        self._mutation_history: deque = deque(maxlen=1000)
    
    def mutate(
        self,
        individual: np.ndarray,
        use_quantum: Optional[bool] = None,
    ) -> np.ndarray:
        if use_quantum is None:
            use_quantum = self.use_quantum_entanglement
        
        if use_quantum and np.random.random() < self.mutation_rate:
            return self._quantum_mutate(individual)
        else:
            return self._classical_mutate(individual)
    
    def _classical_mutate(self, individual: np.ndarray) -> np.ndarray:
        self._classical_usage_count += 1
        
        offspring = individual.copy()
        
        mutation_mask = np.random.random(len(offspring)) < self.mutation_rate
        
        offspring[mutation_mask] += np.random.normal(
            0, 0.1,
            np.sum(mutation_mask)
        )
        
        offspring = np.clip(offspring, 0, 1)
        
        return offspring
    
    def _quantum_mutate(self, individual: np.ndarray) -> np.ndarray:
        self._quantum_usage_count += 1
        
        distribution = self._quantum_generator.generate_distribution(
            num_variables=len(individual),
            parent_individual=individual,
        )
        
        sample = distribution.sample(num_samples=1)[0]
        
        quantum_mask = np.random.random(len(individual)) < 0.3
        
        offspring = individual.copy()
        offspring[quantum_mask] = sample[quantum_mask]
        
        if distribution.entanglement_matrix is not None:
            for i in range(len(individual)):
                for j in range(i + 1, len(individual)):
                    if distribution.entanglement_matrix[i, j] > 0.2:
                        if quantum_mask[i]:
                            corr_factor = distribution.entanglement_matrix[i, j]
                            offspring[j] = (
                                offspring[j] * (1 - corr_factor) 
                                + offspring[i] * corr_factor
                            )
        
        offspring = np.clip(offspring, 0, 1)
        
        self._mutation_history.append({
            "individual": individual.copy(),
            "offspring": offspring.copy(),
            "entanglement_used": distribution.entanglement_matrix is not None,
        })
        
        return offspring
    
    def mutate_population(
        self,
        population: List[np.ndarray],
        quantum_fraction: float = 0.3,
    ) -> List[np.ndarray]:
        new_population = []
        
        for i, ind in enumerate(population):
            use_quantum = (np.random.random() < quantum_fraction)
            offspring = self.mutate(ind, use_quantum=use_quantum)
            new_population.append(offspring)
        
        return new_population
    
    def provide_feedback(self, improvement: float):
        if improvement > 0:
            self._quantum_generator.update_params(1.0)
        else:
            self._quantum_generator.update_params(-0.5)
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "quantum_mutations": self._quantum_usage_count,
            "classical_mutations": self._classical_usage_count,
            "quantum_fraction": (
                self._quantum_usage_count 
                / max(1, self._quantum_usage_count + self._classical_usage_count)
            ),
            "use_quantum_entanglement": self.use_quantum_entanglement,
            "mutation_rate": self.mutation_rate,
        }


class HQAS:
    def __init__(
        self,
        num_qubits: int = 4,
        num_layers: int = 2,
        circuit_type: CircuitType = CircuitType.ENTANGLEMENT_SPECIFIC,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.7,
        population_size: int = 100,
        num_elites: int = 5,
        use_quantum_mutation: bool = True,
        use_quantum_selection: bool = False,
        logger: Optional[logging.Logger] = None,
    ):
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.circuit_type = circuit_type
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.population_size = population_size
        self.num_elites = num_elites
        self.use_quantum_mutation = use_quantum_mutation
        self.use_quantum_selection = use_quantum_selection
        self.logger = logger or logging.getLogger("HQAS")
        
        self._mutation_operator = HQASMutationOperator(
            num_qubits=num_qubits,
            num_layers=num_layers,
            circuit_type=circuit_type,
            mutation_rate=mutation_rate,
            use_quantum_entanglement=use_quantum_mutation,
            logger=self.logger,
        )
        
        self._population: Optional[List[np.ndarray]] = None
        self._fitnesses: Optional[List[float]] = None
        self._generation = 0
        self._best_fitness_history: List[float] = []
        self._avg_fitness_history: List[float] = []
        
        self.logger.info(
            f"HQAS initialized with {num_qubits} qubits, {num_layers} layers, "
            f"circuit_type={circuit_type.value}"
        )
        self.logger.info(
            f"Quantum mutation: {'enabled' if use_quantum_mutation else 'disabled'}, "
            f"Quantum selection: {'enabled' if use_quantum_selection else 'disabled'}"
        )
    
    def initialize_population(self, num_variables: int, bounds: Optional[List[Tuple[float, float]]] = None):
        if bounds is None:
            bounds = [(0.0, 1.0)] * num_variables
        
        self._population = []
        
        for _ in range(self.population_size):
            individual = np.array([
                np.random.uniform(low, high)
                for low, high in bounds
            ])
            self._population.append(individual)
        
        self._generation = 0
        self._best_fitness_history = []
        self._avg_fitness_history = []
        
        self.logger.info(f"Initialized population of {self.population_size} individuals with {num_variables} variables")
    
    def evaluate(self, fitness_function: Callable[[np.ndarray], float]):
        if self._population is None:
            raise ValueError("Population not initialized")
        
        self._fitnesses = [
            fitness_function(ind)
            for ind in self._population
        ]
        
        best_fitness = min(self._fitnesses)
        avg_fitness = np.mean(self._fitnesses)
        
        self._best_fitness_history.append(best_fitness)
        self._avg_fitness_history.append(avg_fitness)
        
        self.logger.debug(
            f"Generation {self._generation}: Best fitness={best_fitness:.4f}, "
            f"Avg fitness={avg_fitness:.4f}"
        )
        
        return self._fitnesses
    
    def evolve(self, num_generations: int, fitness_function: Callable[[np.ndarray], float]):
        if self._population is None:
            raise ValueError("Population not initialized")
        
        for gen in range(num_generations):
            self._generation = gen + 1
            
            self.evaluate(fitness_function)
            
            new_population = self._selection()
            
            new_population = self._crossover(new_population)
            
            new_population = self._mutation(new_population)
            
            self._population = new_population
        
        self.evaluate(fitness_function)
        
        return self.get_result()
    
    def _selection(self) -> List[np.ndarray]:
        if self._fitnesses is None or self._population is None:
            return []
        
        sorted_indices = np.argsort(self._fitnesses)
        
        elites = [self._population[i].copy() for i in sorted_indices[:self.num_elites]]
        
        remaining = self.population_size - self.num_elites
        
        if self.use_quantum_selection:
            selected = self._quantum_selection(remaining)
        else:
            selected = self._tournament_selection(remaining)
        
        return elites + selected
    
    def _tournament_selection(self, num_select: int) -> List[np.ndarray]:
        if self._fitnesses is None or self._population is None:
            return []
        
        selected = []
        tournament_size = 3
        
        for _ in range(num_select):
            indices = np.random.choice(len(self._population), tournament_size, replace=False)
            best_idx = min(indices, key=lambda i: self._fitnesses[i])
            selected.append(self._population[best_idx].copy())
        
        return selected
    
    def _quantum_selection(self, num_select: int) -> List[np.ndarray]:
        if self._fitnesses is None or self._population is None:
            return []
        
        fitness_array = np.array(self._fitnesses)
        
        min_fitness = np.min(fitness_array)
        max_fitness = np.max(fitness_array)
        
        if max_fitness > min_fitness:
            normalized = (max_fitness - fitness_array) / (max_fitness - min_fitness + 1e-10)
        else:
            normalized = np.ones_like(fitness_array) / len(fitness_array)
        
        probabilities = normalized / np.sum(normalized)
        
        distribution = self._mutation_operator._quantum_generator.generate_distribution(
            num_variables=len(self._population),
            mean=probabilities,
        )
        
        if distribution.peak_locations is not None and len(distribution.peak_locations) > 0:
            peak = distribution.peak_locations[0]
            if len(peak) >= len(self._population):
                peak = peak[:len(self._population)]
            elif len(peak) < len(self._population):
                peak = np.concatenate([peak, np.zeros(len(self._population) - len(peak))])
            
            probabilities = probabilities * 0.5 + peak / np.sum(peak + 1e-10) * 0.5
            probabilities = probabilities / np.sum(probabilities)
        
        selected_indices = np.random.choice(
            len(self._population),
            size=num_select,
            p=probabilities,
            replace=True,
        )
        
        return [self._population[i].copy() for i in selected_indices]
    
    def _crossover(self, population: List[np.ndarray]) -> List[np.ndarray]:
        if len(population) < 2:
            return population
        
        new_population = []
        
        for i in range(0, len(population) - 1, 2):
            parent1 = population[i]
            parent2 = population[i + 1]
            
            if np.random.random() < self.crossover_rate:
                child1, child2 = self._sbx_crossover(parent1, parent2)
                new_population.extend([child1, child2])
            else:
                new_population.extend([parent1.copy(), parent2.copy()])
        
        if len(population) % 2 == 1:
            new_population.append(population[-1].copy())
        
        return new_population
    
    def _sbx_crossover(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray,
        eta: float = 15.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        for i in range(len(parent1)):
            if np.random.random() < 0.5:
                x1 = parent1[i]
                x2 = parent2[i]
                
                if abs(x1 - x2) > 1e-10:
                    rand = np.random.random()
                    
                    if rand <= 0.5:
                        beta = (2 * rand) ** (1.0 / (eta + 1))
                    else:
                        beta = (1.0 / (2 * (1 - rand))) ** (1.0 / (eta + 1))
                    
                    child1[i] = 0.5 * ((1 + beta) * x1 + (1 - beta) * x2)
                    child2[i] = 0.5 * ((1 - beta) * x1 + (1 + beta) * x2)
                    
                    child1[i] = np.clip(child1[i], 0, 1)
                    child2[i] = np.clip(child2[i], 0, 1)
        
        return child1, child2
    
    def _mutation(self, population: List[np.ndarray]) -> List[np.ndarray]:
        return self._mutation_operator.mutate_population(
            population,
            quantum_fraction=0.3 if self.use_quantum_mutation else 0.0,
        )
    
    def get_best_individual(self) -> Tuple[Optional[np.ndarray], float]:
        if self._fitnesses is None or self._population is None:
            return None, float('inf')
        
        best_idx = np.argmin(self._fitnesses)
        return self._population[best_idx].copy(), self._fitnesses[best_idx]
    
    def get_result(self) -> Dict[str, Any]:
        best_ind, best_fitness = self.get_best_individual()
        
        return {
            "best_individual": best_ind,
            "best_fitness": best_fitness,
            "generation": self._generation,
            "best_fitness_history": self._best_fitness_history.copy(),
            "avg_fitness_history": self._avg_fitness_history.copy(),
            "mutation_statistics": self._mutation_operator.get_statistics(),
            "population_size": self.population_size,
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "generation": self._generation,
            "population_size": self.population_size,
            "num_qubits": self.num_qubits,
            "num_layers": self.num_layers,
            "circuit_type": self.circuit_type.value,
            "use_quantum_mutation": self.use_quantum_mutation,
            "use_quantum_selection": self.use_quantum_selection,
            "mutation_statistics": self._mutation_operator.get_statistics(),
        }


__all__ = [
    'VariationType',
    'CircuitType',
    'QuantumVariationalParams',
    'VariationDistribution',
    'QuantumCircuitBuilder',
    'QuantumVariationGenerator',
    'HQASMutationOperator',
    'HQAS',
    'HAS_QISKIT',
    'HAS_TORCH',
]
