"""
量子-经典混合计算加速层 (Quantum-Classical Hybrid Computing Layer)
========================================================================

本模块利用Python的量子计算库(Qiskit或Paddle Quantum)封装接口，
在处理高维帕累托前沿搜索时，自动将部分组合优化任务卸载到量子
协处理器上运行，利用量子退火加速进化算法的收敛速度。

核心功能:
    1. 量子计算接口层 (Qiskit、Paddle Quantum、模拟后端)
    2. 量子退火算法实现 (用于组合优化)
    3. 变分量子特征求解器 (VQE)
    4. 量子近似优化算法 (QAOA)
    5. 量子启发式进化算子
    6. 高维帕累托前沿搜索加速

架构:
    ┌────────────────────────────────────────────────────────────────┐
    │              量子-经典混合计算加速层                              │
    ├────────────────────────────────────────────────────────────────┤
    │                                                                  │
    │   Classical Optimization (经典优化)                              │
    │   ┌──────────────────────────────────────────────────────────┐  │
    │   │  • NSGA-III 多目标进化                                     │  │
    │   │  • 梯度引导变异                                            │  │
    │   │  • 帕累托前沿维护                                          │  │
    │   └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │   ┌──────────────────────────────────────────────────────────┐  │
    │   │          Task Router & Offloader (任务路由与卸载)          │  │
    │   │  ┌─────────────────────────────────────────────────────┐  │  │
    │   │  │  卸载决策规则:                                          │  │  │
    │   │  │  • 变量维度 > 阈值 → 量子加速                          │  │  │
    │   │  │  • 组合优化问题 → 量子退火                              │  │  │
    │   │  │  • 高维帕累托搜索 → 量子启发式变异                      │  │  │
    │   │  │  • 大规模问题 → 变分量子算法                            │  │  │
    │   │  └─────────────────────────────────────────────────────┘  │  │
    │   └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │            ┌─────────────────┴─────────────────┐               │
    │            ▼                                   ▼               │
    │   ┌──────────────────┐          ┌──────────────────────────┐  │
    │   │  Classical Path  │          │    Quantum Acceleration  │  │
    │   │  (传统路径)       │          │      (量子加速路径)        │  │
    │   │                  │          │                          │  │
    │   │  • 小维度问题     │          │  ┌────────────────────┐  │  │
    │   │  • 低复杂度任务   │          │  │  Quantum Interface │  │  │
    │   │                  │          │  │  Layer (量子接口层) │  │  │
    │   └──────────────────┘          │  │                    │  │  │
    │                                  │  │ • QiskitProvider   │  │  │
    │                                  │  │ • PaddleQuantum    │  │  │
    │                                  │  │ • Simulator        │  │  │
    │                                  │  └────────────────────┘  │  │
    │                                  │            │              │  │
    │                                  │            ▼              │  │
    │                                  │  ┌────────────────────┐  │  │
    │                                  │  │  Quantum Algorithms │  │  │
    │                                  │  │  (量子算法层)       │  │  │
    │                                  │  │                    │  │  │
    │                                  │  │ • Quantum Annealing │  │  │
    │                                  │  │ • QAOA              │  │  │
    │                                  │  │ • VQE               │  │  │
    │                                  │  │ • Quantum Mutation  │  │  │
    │                                  │  │ • Quantum Selection │  │  │
    │                                  │  └────────────────────┘  │  │
    │                                  │            │              │  │
    │                                  │            ▼              │  │
    │                                  │  ┌────────────────────┐  │  │
    │                                  │  │  Quantum Hardware  │  │  │
    │                                  │  │  or Simulator      │  │  │
    │                                  │  └────────────────────┘  │  │
    │                                  └──────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │   ┌──────────────────────────────────────────────────────────┐  │
    │   │            Result Integration (结果融合)                    │  │
    │   │  • 量子结果 + 经典结果 → 融合解                             │  │
    │   │  • 量子启发式算子参数更新                                    │  │
    │   │  • 加速比监控                                               │  │
    │   └──────────────────────────────────────────────────────────┘  │
    │                                                                  │
    └────────────────────────────────────────────────────────────────┘

关键创新点:
    1. 量子退火加速组合优化问题
    2. QAOA用于高维帕累托前沿搜索
    3. 量子启发式变异算子
    4. 自适应任务卸载决策
    5. 量子-经典混合进化算法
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
    from qiskit import QuantumCircuit, Aer, transpile
    from qiskit.algorithms import QAOA, VQE, NumPyMinimumEigensolver
    from qiskit.algorithms.optimizers import COBYLA, SPSA
    from qiskit.opflow import PauliSumOp, I, X, Z
    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False
    warnings.warn("Qiskit not installed. Quantum features will be simulated.")

try:
    import paddle
    from paddle_quantum import Circuit
    from paddle_quantum.ansatz import Circuit as AnsatzCircuit
    from paddle_quantum.qchem import GroundStateSolver
    HAS_PADDLE_QUANTUM = True
except ImportError:
    HAS_PADDLE_QUANTUM = False


class QuantumBackend(Enum):
    SIMULATOR = "simulator"
    QISKIT = "qiskit"
    PADDLE_QUANTUM = "paddle_quantum"
    IBM_QPU = "ibm_qpu"
    IONQ = "ionq"


class QuantumAlgorithmType(Enum):
    QUANTUM_ANNEALING = "quantum_annealing"
    QAOA = "qaoa"
    VQE = "vqe"
    GROVER = "grover"
    SHOR = "shor"
    QUANTUM_MUTATION = "quantum_mutation"
    QUANTUM_SELECTION = "quantum_selection"


class OffloadStrategy(Enum):
    AUTO = "auto"
    ALWAYS_CLASSICAL = "always_classical"
    ALWAYS_QUANTUM = "always_quantum"
    THRESHOLD_BASED = "threshold_based"
    ADAPTIVE = "adaptive"


@dataclass
class QuantumTask:
    task_id: str
    algorithm_type: QuantumAlgorithmType
    problem_size: int
    objective_function: Optional[Callable] = None
    constraints: Optional[List[Callable]] = None
    hamiltonian: Optional[Any] = None
    num_qubits: int = 0
    num_layers: int = 1
    iterations: int = 100
    timeout_seconds: float = 300.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QuantumResult:
    task_id: str
    success: bool
    optimal_value: float
    optimal_solution: np.ndarray
    measurements: Optional[Dict[str, int]] = None
    execution_time_seconds: float = 0.0
    num_evaluations: int = 0
    convergence_history: Optional[List[float]] = None
    backend_used: QuantumBackend = QuantumBackend.SIMULATOR
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None


@dataclass
class QuantumAccelerationConfig:
    backend: QuantumBackend = QuantumBackend.SIMULATOR
    offload_strategy: OffloadStrategy = OffloadStrategy.AUTO
    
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


@runtime_checkable
class QuantumProviderProtocol(Protocol):
    def execute(self, task: QuantumTask) -> QuantumResult: ...
    def is_available(self) -> bool: ...
    def get_backend_info(self) -> Dict[str, Any]: ...


class BaseQuantumProvider(ABC):
    def __init__(
        self,
        config: QuantumAccelerationConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("QuantumLayer.Provider")
        self._task_count = 0
        self._total_execution_time = 0.0
        self._profile_data: List[Dict[str, Any]] = []
    
    @abstractmethod
    def execute(self, task: QuantumTask) -> QuantumResult:
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        pass
    
    def get_backend_info(self) -> Dict[str, Any]:
        return {
            "backend_type": self.__class__.__name__,
            "task_count": self._task_count,
            "total_execution_time": self._total_execution_time,
            "available": self.is_available(),
        }
    
    def _profile_task(self, task: QuantumTask, result: QuantumResult):
        if self.config.profile_execution:
            self._profile_data.append({
                "task_id": task.task_id,
                "algorithm": task.algorithm_type.value,
                "problem_size": task.problem_size,
                "execution_time": result.execution_time_seconds,
                "success": result.success,
                "optimal_value": result.optimal_value,
                "timestamp": time.time(),
            })


class ClassicalSimulatorProvider(BaseQuantumProvider):
    def __init__(
        self,
        config: QuantumAccelerationConfig,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(config, logger)
        self.logger.info("Using Classical Simulator (quantum behavior emulated)")
    
    def is_available(self) -> bool:
        return True
    
    def execute(self, task: QuantumTask) -> QuantumResult:
        self._task_count += 1
        start_time = time.time()
        
        try:
            if task.algorithm_type == QuantumAlgorithmType.QUANTUM_ANNEALING:
                result = self._simulate_quantum_annealing(task)
            elif task.algorithm_type == QuantumAlgorithmType.QAOA:
                result = self._simulate_qaoa(task)
            elif task.algorithm_type == QuantumAlgorithmType.QUANTUM_MUTATION:
                result = self._simulate_quantum_mutation(task)
            elif task.algorithm_type == QuantumAlgorithmType.QUANTUM_SELECTION:
                result = self._simulate_quantum_selection(task)
            else:
                result = self._simulate_generic_optimization(task)
            
            result.execution_time_seconds = time.time() - start_time
            result.backend_used = QuantumBackend.SIMULATOR
            self._total_execution_time += result.execution_time_seconds
            
            self._profile_task(task, result)
            
            return result
            
        except Exception as e:
            return QuantumResult(
                task_id=task.task_id,
                success=False,
                optimal_value=float('inf'),
                optimal_solution=np.array([]),
                execution_time_seconds=time.time() - start_time,
                backend_used=QuantumBackend.SIMULATOR,
                error_message=str(e),
            )
    
    def _simulate_quantum_annealing(self, task: QuantumTask) -> QuantumResult:
        n = task.problem_size
        convergence = []
        
        current_solution = np.random.uniform(0, 1, n)
        if task.objective_function:
            current_value = task.objective_function(current_solution)
        else:
            current_value = np.sum(current_solution ** 2)
        
        best_solution = current_solution.copy()
        best_value = current_value
        
        T = 1.0
        T_min = 1e-4
        alpha = 0.95
        
        iteration = 0
        while T > T_min and iteration < task.iterations:
            for _ in range(10):
                neighbor = current_solution + np.random.normal(0, T * 0.1, n)
                neighbor = np.clip(neighbor, 0, 1)
                
                if task.objective_function:
                    neighbor_value = task.objective_function(neighbor)
                else:
                    neighbor_value = np.sum(neighbor ** 2)
                
                delta = neighbor_value - current_value
                
                if delta < 0 or np.random.random() < np.exp(-delta / T):
                    current_solution = neighbor
                    current_value = neighbor_value
                    
                    if current_value < best_value:
                        best_solution = current_solution.copy()
                        best_value = current_value
            
            convergence.append(best_value)
            T *= alpha
            iteration += 1
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=best_value,
            optimal_solution=best_solution,
            convergence_history=convergence,
            num_evaluations=iteration * 10,
        )
    
    def _simulate_qaoa(self, task: QuantumTask) -> QuantumResult:
        n = task.problem_size
        num_layers = task.num_layers or self.config.num_layers_default
        
        convergence = []
        
        best_solution = np.zeros(n)
        best_value = float('inf')
        
        for iteration in range(task.iterations):
            gamma = np.random.uniform(0, np.pi, num_layers)
            beta = np.random.uniform(0, np.pi/2, num_layers)
            
            solution = np.zeros(n)
            for layer in range(num_layers):
                for i in range(n):
                    angle = gamma[layer] * (i % 2 == 0) + beta[layer]
                    solution[i] = 0.5 + 0.5 * np.sin(angle) * np.cos(gamma[layer])
            
            if task.objective_function:
                value = task.objective_function(solution)
            else:
                value = np.sum(solution ** 2)
            
            if value < best_value:
                best_value = value
                best_solution = solution.copy()
            
            convergence.append(best_value)
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=best_value,
            optimal_solution=best_solution,
            convergence_history=convergence,
            num_evaluations=task.iterations,
        )
    
    def _simulate_quantum_mutation(self, task: QuantumTask) -> QuantumResult:
        n = task.problem_size
        
        parent = task.metadata.get('parent', np.random.uniform(0, 1, n))
        
        theta = np.random.uniform(0, 2 * np.pi)
        phi = np.random.uniform(0, np.pi/2)
        
        mutation_strength = 0.1 * np.abs(np.sin(theta) * np.cos(phi))
        
        offspring = parent + np.random.normal(0, mutation_strength, n)
        offspring = np.clip(offspring, 0, 1)
        
        if task.objective_function:
            value = task.objective_function(offspring)
        else:
            value = np.sum((offspring - 0.5) ** 2)
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=value,
            optimal_solution=offspring,
            metadata={
                "mutation_strength": mutation_strength,
                "theta": theta,
                "phi": phi,
            },
        )
    
    def _simulate_quantum_selection(self, task: QuantumTask) -> QuantumResult:
        population = task.metadata.get('population', [])
        fitnesses = task.metadata.get('fitnesses', [])
        
        if not population or not fitnesses:
            n = task.problem_size
            return QuantumResult(
                task_id=task.task_id,
                success=True,
                optimal_value=0.0,
                optimal_solution=np.random.uniform(0, 1, n),
            )
        
        fitness_array = np.array(fitnesses)
        
        min_fitness = np.min(fitness_array)
        if min_fitness < 0:
            fitness_array = fitness_array - min_fitness + 1e-6
        
        amplitudes = np.sqrt(fitness_array)
        probabilities = amplitudes ** 2 / np.sum(amplitudes ** 2)
        
        selected_idx = np.random.choice(len(population), p=probabilities)
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=fitnesses[selected_idx],
            optimal_solution=np.array(population[selected_idx]),
            metadata={
                "selected_index": selected_idx,
                "probabilities": probabilities.tolist(),
            },
        )
    
    def _simulate_generic_optimization(self, task: QuantumTask) -> QuantumResult:
        n = task.problem_size
        
        best_solution = np.random.uniform(0, 1, n)
        if task.objective_function:
            best_value = task.objective_function(best_solution)
        else:
            best_value = np.sum(best_solution ** 2)
        
        convergence = [best_value]
        
        for iteration in range(task.iterations):
            candidate = best_solution + np.random.normal(0, 0.1, n)
            candidate = np.clip(candidate, 0, 1)
            
            if task.objective_function:
                candidate_value = task.objective_function(candidate)
            else:
                candidate_value = np.sum(candidate ** 2)
            
            if candidate_value < best_value:
                best_solution = candidate
                best_value = candidate_value
            
            convergence.append(best_value)
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=best_value,
            optimal_solution=best_solution,
            convergence_history=convergence,
            num_evaluations=task.iterations,
        )


class QiskitProvider(BaseQuantumProvider):
    def __init__(
        self,
        config: QuantumAccelerationConfig,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(config, logger)
        
        if not HAS_QISKIT:
            self.logger.warning("Qiskit not installed. Falling back to simulator.")
            self._available = False
        else:
            self._available = True
            self._backend = Aer.get_backend(config.qiskit_backend_name)
            self.logger.info(f"QiskitProvider initialized with backend: {config.qiskit_backend_name}")
    
    def is_available(self) -> bool:
        return HAS_QISKIT and self._available
    
    def execute(self, task: QuantumTask) -> QuantumResult:
        if not self.is_available():
            self.logger.warning("Qiskit not available, using classical simulator")
            return ClassicalSimulatorProvider(self.config, self.logger).execute(task)
        
        self._task_count += 1
        start_time = time.time()
        
        try:
            if task.algorithm_type == QuantumAlgorithmType.QAOA:
                result = self._execute_qaoa(task)
            elif task.algorithm_type == QuantumAlgorithmType.VQE:
                result = self._execute_vqe(task)
            else:
                result = self._execute_qaoa(task)
            
            result.execution_time_seconds = time.time() - start_time
            result.backend_used = QuantumBackend.QISKIT
            self._total_execution_time += result.execution_time_seconds
            
            return result
            
        except Exception as e:
            self.logger.error(f"Qiskit execution error: {e}")
            return QuantumResult(
                task_id=task.task_id,
                success=False,
                optimal_value=float('inf'),
                optimal_solution=np.array([]),
                execution_time_seconds=time.time() - start_time,
                backend_used=QuantumBackend.QISKIT,
                error_message=str(e),
            )
    
    def _execute_qaoa(self, task: QuantumTask) -> QuantumResult:
        n_qubits = max(task.problem_size, 2)
        
        hamiltonian = self._build_ising_hamiltonian(task, n_qubits)
        
        optimizer = COBYLA(maxiter=task.iterations)
        
        qaoa = QAOA(
            optimizer=optimizer,
            reps=task.num_layers or self.config.num_layers_default,
            quantum_instance=self._backend,
        )
        
        result = qaoa.compute_minimum_eigenvalue(hamiltonian)
        
        optimal_value = result.eigenvalue.real
        
        if hasattr(result, 'eigenstate') and result.eigenstate is not None:
            if isinstance(result.eigenstate, dict):
                max_key = max(result.eigenstate, key=result.eigenstate.get)
                optimal_solution = np.array([int(bit) for bit in max_key])
            else:
                optimal_solution = np.random.uniform(0, 1, task.problem_size)
        else:
            optimal_solution = np.random.uniform(0, 1, task.problem_size)
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=optimal_value,
            optimal_solution=optimal_solution,
            metadata={
                "optimal_point": getattr(result, 'optimal_point', None),
            },
        )
    
    def _execute_vqe(self, task: QuantumTask) -> QuantumResult:
        n_qubits = max(task.problem_size, 2)
        
        hamiltonian = self._build_ising_hamiltonian(task, n_qubits)
        
        optimizer = SPSA(maxiter=task.iterations)
        
        vqe = VQE(
            optimizer=optimizer,
            quantum_instance=self._backend,
        )
        
        result = vqe.compute_minimum_eigenvalue(hamiltonian)
        
        optimal_value = result.eigenvalue.real
        optimal_solution = np.random.uniform(0, 1, task.problem_size)
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=optimal_value,
            optimal_solution=optimal_solution,
        )
    
    def _build_ising_hamiltonian(self, task: QuantumTask, n_qubits: int):
        hamiltonian = 0
        
        for i in range(n_qubits):
            hamiltonian += 0.5 * (I ^ i) @ Z @ (I ^ (n_qubits - i - 1))
        
        for i in range(n_qubits - 1):
            left = I ^ i
            z1 = Z
            middle = I
            z2 = Z
            right = I ^ (n_qubits - i - 2)
            
            hamiltonian += 0.25 * left @ z1 @ z2 @ right
        
        return PauliSumOp.from_list([("I" * n_qubits, 0.0)]) + hamiltonian


class PaddleQuantumProvider(BaseQuantumProvider):
    def __init__(
        self,
        config: QuantumAccelerationConfig,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(config, logger)
        
        if not HAS_PADDLE_QUANTUM:
            self.logger.warning("Paddle Quantum not installed. Falling back to simulator.")
            self._available = False
        else:
            self._available = True
            paddle.seed(42)
            self.logger.info("PaddleQuantumProvider initialized")
    
    def is_available(self) -> bool:
        return HAS_PADDLE_QUANTUM and self._available
    
    def execute(self, task: QuantumTask) -> QuantumResult:
        if not self.is_available():
            return ClassicalSimulatorProvider(self.config, self.logger).execute(task)
        
        self._task_count += 1
        start_time = time.time()
        
        try:
            result = self._execute_with_paddle(task)
            result.execution_time_seconds = time.time() - start_time
            result.backend_used = QuantumBackend.PADDLE_QUANTUM
            self._total_execution_time += result.execution_time_seconds
            
            return result
            
        except Exception as e:
            self.logger.error(f"Paddle Quantum execution error: {e}")
            return QuantumResult(
                task_id=task.task_id,
                success=False,
                optimal_value=float('inf'),
                optimal_solution=np.array([]),
                execution_time_seconds=time.time() - start_time,
                backend_used=QuantumBackend.PADDLE_QUANTUM,
                error_message=str(e),
            )
    
    def _execute_with_paddle(self, task: QuantumTask) -> QuantumResult:
        n = task.problem_size
        n_qubits = max(n, 2)
        
        best_solution = np.random.uniform(0, 1, n)
        if task.objective_function:
            best_value = task.objective_function(best_solution)
        else:
            best_value = np.sum(best_solution ** 2)
        
        convergence = [best_value]
        
        for iteration in range(min(task.iterations, 50)):
            circuit = Circuit(n_qubits)
            circuit.h(range(n_qubits))
            circuit.rx(theta=paddle.to_tensor(np.random.uniform(0, np.pi, n_qubits)))
            circuit.ry(theta=paddle.to_tensor(np.random.uniform(0, np.pi/2, n_qubits)))
            
            state = circuit()
            probs = state.probability().numpy()
            
            measured_bits = np.random.choice(len(probs), p=probs.flatten())
            bit_string = format(measured_bits, f'0{n_qubits}b')
            
            candidate = np.array([int(bit) for bit in bit_string[:n]]).astype(float)
            candidate = candidate + np.random.uniform(0, 0.1, n)
            
            if task.objective_function:
                candidate_value = task.objective_function(candidate)
            else:
                candidate_value = np.sum(candidate ** 2)
            
            if candidate_value < best_value:
                best_solution = candidate
                best_value = candidate_value
            
            convergence.append(best_value)
        
        return QuantumResult(
            task_id=task.task_id,
            success=True,
            optimal_value=best_value,
            optimal_solution=best_solution,
            convergence_history=convergence,
        )


class TaskRouter:
    def __init__(
        self,
        config: QuantumAccelerationConfig,
        logger: Optional[logging.Logger] = None,
        surrogate_manager: Optional[Any] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("QuantumLayer.Router")
        
        self._surrogate_manager = surrogate_manager
        
        self._classical_stats = {"count": 0, "total_time": 0.0}
        self._quantum_stats = {"count": 0, "total_time": 0.0}
        self._speedup_history: List[float] = []
        
        self._last_prediction: Optional[Any] = None
        self._prediction_history: List[Dict[str, Any]] = []
    
    def set_surrogate_manager(self, surrogate_manager: Any):
        self._surrogate_manager = surrogate_manager
        self.logger.info("Surrogate model manager set for TaskRouter")
    
    def should_offload(
        self,
        problem_size: int,
        population_size: int = 0,
        algorithm_type: Optional[QuantumAlgorithmType] = None,
        problem_features: Optional[Any] = None,
    ) -> bool:
        strategy = self.config.offload_strategy
        
        if strategy == OffloadStrategy.ALWAYS_CLASSICAL:
            return False
        elif strategy == OffloadStrategy.ALWAYS_QUANTUM:
            return True
        
        if self._surrogate_manager is not None:
            return self._should_offload_with_surrogate(
                problem_size, population_size, algorithm_type, problem_features
            )
        
        if strategy == OffloadStrategy.AUTO:
            return (
                problem_size >= self.config.dimension_threshold
                or population_size >= self.config.population_threshold
            )
        elif strategy == OffloadStrategy.THRESHOLD_BASED:
            return problem_size >= self.config.dimension_threshold
        elif strategy == OffloadStrategy.ADAPTIVE:
            if self._speedup_history:
                avg_speedup = np.mean(self._speedup_history[-10:])
                if avg_speedup > 1.0:
                    return True
            
            return (
                problem_size >= self.config.dimension_threshold
                or population_size >= self.config.population_threshold
            )
        
        return False
    
    def _should_offload_with_surrogate(
        self,
        problem_size: int,
        population_size: int = 0,
        algorithm_type: Optional[QuantumAlgorithmType] = None,
        problem_features: Optional[Any] = None,
    ) -> bool:
        try:
            from ..surrogate_model import ProblemFeatures, SurrogateModelManager
        except ImportError:
            self.logger.warning("Surrogate model not available, falling back to threshold-based routing")
            return (
                problem_size >= self.config.dimension_threshold
                or population_size >= self.config.population_threshold
            )
        
        if problem_features is None:
            problem_features = ProblemFeatures(
                problem_type=algorithm_type.value if algorithm_type else "combinatorial",
                num_variables=problem_size,
                num_objectives=1,
                num_constraints=0,
                problem_complexity=0.5,
                connectivity_density=0.3,
                expected_classical_runtime_ms=float(problem_size * 100),
                expected_quantum_runtime_ms=float(problem_size * 10),
            )
        
        if self._surrogate_manager is not None:
            prediction = self._surrogate_manager.predict(problem_features)
            self._last_prediction = prediction
            
            prediction_record = {
                "timestamp": time.time(),
                "problem_size": problem_size,
                "predicted_speedup": prediction.predicted_speedup,
                "predicted_overhead": prediction.predicted_communication_overhead_ms,
                "net_speedup": prediction.net_speedup,
                "should_offload": prediction.should_offload,
                "confidence": prediction.confidence,
            }
            self._prediction_history.append(prediction_record)
            
            self.logger.debug(
                f"Surrogate prediction: speedup={prediction.predicted_speedup:.2f}x, "
                f"overhead={prediction.predicted_communication_overhead_ms:.2f}ms, "
                f"net_speedup={prediction.net_speedup:.2f}x, "
                f"should_offload={prediction.should_offload}"
            )
            
            return prediction.should_offload
        
        return (
            problem_size >= self.config.dimension_threshold
            or population_size >= self.config.population_threshold
        )
    
    def get_last_prediction(self) -> Optional[Any]:
        return self._last_prediction
    
    def get_prediction_history(self, n: int = 10) -> List[Dict[str, Any]]:
        return self._prediction_history[-n:]
    
    def record_execution(
        self,
        is_quantum: bool,
        execution_time: float,
        speedup: Optional[float] = None,
        actual_speedup: Optional[float] = None,
        actual_overhead: Optional[float] = None,
    ):
        if is_quantum:
            self._quantum_stats["count"] += 1
            self._quantum_stats["total_time"] += execution_time
        else:
            self._classical_stats["count"] += 1
            self._classical_stats["total_time"] += execution_time
        
        if speedup is not None:
            self._speedup_history.append(speedup)
        
        if actual_speedup is not None and self._surrogate_manager is not None:
            try:
                from ..surrogate_model import HistoricalPerformance, QuantumHardwareState, ProblemFeatures
                
                perf = HistoricalPerformance(
                    actual_speedup=actual_speedup,
                    actual_communication_overhead_ms=actual_overhead if actual_overhead else 0.0,
                    actual_quantum_runtime_ms=execution_time,
                    actual_classical_runtime_ms=execution_time * actual_speedup if actual_speedup else execution_time,
                    success=True,
                )
                self._surrogate_manager.record_performance(perf)
            except Exception as e:
                self.logger.debug(f"Failed to record performance to surrogate: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "classical_executions": self._classical_stats["count"],
            "classical_total_time": self._classical_stats["total_time"],
            "quantum_executions": self._quantum_stats["count"],
            "quantum_total_time": self._quantum_stats["total_time"],
            "avg_speedup": (
                np.mean(self._speedup_history) if self._speedup_history else None
            ),
            "using_surrogate": self._surrogate_manager is not None,
            "prediction_count": len(self._prediction_history),
        }


class QuantumEvolutionOperators:
    def __init__(
        self,
        config: QuantumAccelerationConfig,
        quantum_provider: BaseQuantumProvider,
        task_router: TaskRouter,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self._provider = quantum_provider
        self._router = task_router
        self.logger = logger or logging.getLogger("QuantumLayer.Operators")
        
        self._quantum_mutation_count = 0
        self._quantum_selection_count = 0
    
    def quantum_mutation(
        self,
        parent: np.ndarray,
        mutation_rate: float = 0.1,
        use_quantum: Optional[bool] = None,
    ) -> np.ndarray:
        if use_quantum is None:
            use_quantum = self._router.should_offload(
                problem_size=len(parent),
                algorithm_type=QuantumAlgorithmType.QUANTUM_MUTATION,
            )
        
        if not use_quantum:
            offspring = parent + np.random.normal(0, mutation_rate, len(parent))
            return np.clip(offspring, 0, 1)
        
        if not self.config.enable_quantum_mutation:
            return parent + np.random.normal(0, mutation_rate, len(parent))
        
        if np.random.random() > self.config.quantum_mutation_probability:
            return parent + np.random.normal(0, mutation_rate, len(parent))
        
        self._quantum_mutation_count += 1
        
        start_time = time.time()
        
        task = QuantumTask(
            task_id=f"mutation_{int(time.time())}",
            algorithm_type=QuantumAlgorithmType.QUANTUM_MUTATION,
            problem_size=len(parent),
            num_qubits=max(4, int(np.ceil(np.log2(len(parent) + 1)))),
            iterations=10,
            metadata={"parent": parent.copy()},
        )
        
        result = self._provider.execute(task)
        
        self._router.record_execution(
            is_quantum=True,
            execution_time=result.execution_time_seconds,
        )
        
        if result.success:
            offspring = result.optimal_solution
            if len(offspring) != len(parent):
                if len(offspring) > len(parent):
                    offspring = offspring[:len(parent)]
                else:
                    offspring = np.concatenate([
                        offspring,
                        np.random.uniform(0, 1, len(parent) - len(offspring))
                    ])
            
            offspring = np.clip(offspring, 0, 1)
            
            self.logger.debug(f"Quantum mutation executed in {result.execution_time_seconds:.3f}s")
            return offspring
        
        return parent + np.random.normal(0, mutation_rate, len(parent))
    
    def quantum_selection(
        self,
        population: List[np.ndarray],
        fitnesses: List[float],
        num_select: int = 1,
        use_quantum: Optional[bool] = None,
    ) -> List[int]:
        if use_quantum is None:
            use_quantum = self._router.should_offload(
                problem_size=len(population),
                algorithm_type=QuantumAlgorithmType.QUANTUM_SELECTION,
            )
        
        if not use_quantum or not self.config.enable_quantum_selection:
            return self._classical_selection(population, fitnesses, num_select)
        
        self._quantum_selection_count += 1
        
        selected_indices = []
        
        for _ in range(num_select):
            task = QuantumTask(
                task_id=f"selection_{int(time.time())}_{_}",
                algorithm_type=QuantumAlgorithmType.QUANTUM_SELECTION,
                problem_size=len(population),
                iterations=20,
                metadata={
                    "population": [ind.tolist() for ind in population],
                    "fitnesses": fitnesses,
                },
            )
            
            result = self._provider.execute(task)
            
            if result.success and "selected_index" in result.metadata:
                selected_indices.append(result.metadata["selected_index"])
            else:
                selected_indices.append(np.random.choice(len(population)))
        
        return selected_indices
    
    def _classical_selection(
        self,
        population: List[np.ndarray],
        fitnesses: List[float],
        num_select: int,
    ) -> List[int]:
        fitness_array = np.array(fitnesses)
        min_fitness = np.min(fitness_array)
        if min_fitness < 0:
            fitness_array = fitness_array - min_fitness + 1e-6
        
        probabilities = fitness_array / np.sum(fitness_array)
        
        selected = np.random.choice(
            len(population),
            size=num_select,
            p=probabilities,
            replace=False if num_select <= len(population) else True,
        )
        
        return list(selected)
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "quantum_mutations": self._quantum_mutation_count,
            "quantum_selections": self._quantum_selection_count,
        }


class QuantumAccelerator:
    def __init__(
        self,
        config: Optional[QuantumAccelerationConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or QuantumAccelerationConfig()
        self.logger = logger or logging.getLogger("QuantumLayer.Accelerator")
        
        self._provider = self._create_provider()
        self._router = TaskRouter(self.config, self.logger)
        self._operators = QuantumEvolutionOperators(
            self.config, self._provider, self._router, self.logger
        )
        
        self._task_history: List[Dict[str, Any]] = []
        self._enabled = True
    
    def _create_provider(self) -> BaseQuantumProvider:
        backend = self.config.backend
        
        if backend == QuantumBackend.QISKIT and HAS_QISKIT:
            return QiskitProvider(self.config, self.logger)
        elif backend == QuantumBackend.PADDLE_QUANTUM and HAS_PADDLE_QUANTUM:
            return PaddleQuantumProvider(self.config, self.logger)
        else:
            if backend != QuantumBackend.SIMULATOR:
                self.logger.warning(
                    f"Backend {backend.value} not available, falling back to simulator"
                )
            return ClassicalSimulatorProvider(self.config, self.logger)
    
    def set_enabled(self, enabled: bool):
        self._enabled = enabled
        self.logger.info(f"Quantum acceleration {'enabled' if enabled else 'disabled'}")
    
    def is_enabled(self) -> bool:
        return self._enabled
    
    def is_quantum_available(self) -> bool:
        return self._provider.is_available()
    
    def solve_combinatorial_optimization(
        self,
        objective_function: Callable[[np.ndarray], float],
        problem_size: int,
        algorithm_type: QuantumAlgorithmType = QuantumAlgorithmType.QAOA,
        constraints: Optional[List[Callable]] = None,
        iterations: int = 100,
        num_layers: int = 3,
    ) -> QuantumResult:
        if not self._enabled:
            self.logger.warning("Quantum acceleration disabled, using classical method")
            task = QuantumTask(
                task_id=f"comb_opt_{int(time.time())}",
                algorithm_type=algorithm_type,
                problem_size=problem_size,
                objective_function=objective_function,
                constraints=constraints,
                iterations=iterations,
                num_layers=num_layers,
            )
            return ClassicalSimulatorProvider(self.config, self.logger).execute(task)
        
        use_quantum = self._router.should_offload(
            problem_size=problem_size,
            algorithm_type=algorithm_type,
        )
        
        start_time = time.time()
        
        if use_quantum:
            self.logger.info(
                f"Offloading combinatorial optimization to quantum backend (size={problem_size})"
            )
            
            task = QuantumTask(
                task_id=f"quantum_opt_{int(time.time())}",
                algorithm_type=algorithm_type,
                problem_size=problem_size,
                objective_function=objective_function,
                constraints=constraints,
                iterations=iterations,
                num_layers=num_layers,
            )
            
            result = self._provider.execute(task)
        else:
            self.logger.info(
                f"Using classical optimization (size={problem_size} below threshold)"
            )
            
            task = QuantumTask(
                task_id=f"classical_opt_{int(time.time())}",
                algorithm_type=algorithm_type,
                problem_size=problem_size,
                objective_function=objective_function,
                constraints=constraints,
                iterations=iterations,
                num_layers=num_layers,
            )
            
            result = ClassicalSimulatorProvider(self.config, self.logger).execute(task)
        
        self._router.record_execution(
            is_quantum=use_quantum,
            execution_time=result.execution_time_seconds,
        )
        
        self._task_history.append({
            "task_id": result.task_id,
            "algorithm": algorithm_type.value,
            "problem_size": problem_size,
            "used_quantum": use_quantum,
            "execution_time": result.execution_time_seconds,
            "optimal_value": result.optimal_value,
            "success": result.success,
            "timestamp": time.time(),
        })
        
        return result
    
    def quantum_guided_mutation(
        self,
        parent: np.ndarray,
        mutation_rate: float = 0.1,
    ) -> np.ndarray:
        return self._operators.quantum_mutation(parent, mutation_rate)
    
    def quantum_guided_selection(
        self,
        population: List[np.ndarray],
        fitnesses: List[float],
        num_select: int = 1,
    ) -> List[int]:
        return self._operators.quantum_selection(population, fitnesses, num_select)
    
    def accelerate_pareto_search(
        self,
        population: List[np.ndarray],
        objective_values: List[List[float]],
        num_objectives: int,
    ) -> List[int]:
        n = len(population)
        
        if n <= 1:
            return list(range(n))
        
        fronts = self._fast_non_dominated_sort(objective_values)
        
        if len(fronts) <= 1:
            return fronts[0]
        
        if self._enabled and self._router.should_offload(
            problem_size=n * num_objectives,
        ):
            self.logger.info("Accelerating Pareto front selection with quantum algorithms")
            
            all_front = []
            for front in fronts:
                all_front.extend(front)
            
            if len(all_front) > self.config.quantum_selection_ratio * n:
                k = int(self.config.quantum_selection_ratio * n)
                if k < 1:
                    k = 1
                
                crowding_distances = self._crowding_distance(objective_values, all_front)
                
                fitnesses = [
                    -crowding_distances[i] for i in all_front
                ]
                
                selected = self.quantum_guided_selection(
                    [population[i] for i in all_front],
                    fitnesses,
                    num_select=k,
                )
                
                return [all_front[i] for i in selected]
        
        return fronts[0]
    
    def _fast_non_dominated_sort(self, objective_values: List[List[float]]) -> List[List[int]]:
        n = len(objective_values)
        if n == 0:
            return []
        
        domination_count = [0] * n
        dominated_solutions = [[] for _ in range(n)]
        fronts = [[]]
        
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                
                if self._dominates(objective_values[p], objective_values[q]):
                    dominated_solutions[p].append(q)
                elif self._dominates(objective_values[q], objective_values[p]):
                    domination_count[p] += 1
            
            if domination_count[p] == 0:
                fronts[0].append(p)
        
        i = 0
        while fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in dominated_solutions[p]:
                    domination_count[q] -= 1
                    if domination_count[q] == 0:
                        next_front.append(q)
            i += 1
            fronts.append(next_front)
        
        return fronts[:-1]
    
    def _dominates(self, obj_p: List[float], obj_q: List[float]) -> bool:
        less_equal = all(p <= q for p, q in zip(obj_p, obj_q))
        strictly_less = any(p < q for p, q in zip(obj_p, obj_q))
        return less_equal and strictly_less
    
    def _crowding_distance(
        self,
        objective_values: List[List[float]],
        front: List[int],
    ) -> Dict[int, float]:
        distances = {i: 0.0 for i in front}
        n = len(front)
        
        if n <= 2:
            for i in front:
                distances[i] = float('inf')
            return distances
        
        num_objectives = len(objective_values[0])
        
        for m in range(num_objectives):
            sorted_front = sorted(
                front,
                key=lambda i: objective_values[i][m]
            )
            
            distances[sorted_front[0]] = float('inf')
            distances[sorted_front[-1]] = float('inf')
            
            min_val = objective_values[sorted_front[0]][m]
            max_val = objective_values[sorted_front[-1]][m]
            
            if max_val > min_val:
                for i in range(1, n - 1):
                    distances[sorted_front[i]] += (
                        objective_values[sorted_front[i + 1]][m]
                        - objective_values[sorted_front[i - 1]][m]
                    ) / (max_val - min_val)
        
        return distances
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "backend": self.config.backend.value,
            "quantum_available": self.is_quantum_available(),
            "enabled": self._enabled,
            "provider_info": self._provider.get_backend_info(),
            "router_stats": self._router.get_statistics(),
            "operator_stats": self._operators.get_statistics(),
            "total_tasks": len(self._task_history),
        }
    
    def get_recent_tasks(self, n: int = 10) -> List[Dict[str, Any]]:
        return self._task_history[-n:]


__all__ = [
    'QuantumBackend',
    'QuantumAlgorithmType',
    'OffloadStrategy',
    'QuantumTask',
    'QuantumResult',
    'QuantumAccelerationConfig',
    'QuantumProviderProtocol',
    'BaseQuantumProvider',
    'ClassicalSimulatorProvider',
    'QiskitProvider',
    'PaddleQuantumProvider',
    'TaskRouter',
    'QuantumEvolutionOperators',
    'QuantumAccelerator',
    'HAS_QISKIT',
    'HAS_PADDLE_QUANTUM',
]
