"""
代理模型模块 (Surrogate Model Module)
====================================

本模块实现基于经典神经网络的代理模型，用于：
1. 实时监控量子硬件状态（退相干时间、门保真度、通信延迟）
2. 预测量子预期加速比
3. 辅助TaskRouter进行动态任务路由决策

架构:
    ┌────────────────────────────────────────────────────────────────┐
    │                    代理模型架构                                   │
    ├────────────────────────────────────────────────────────────────┤
    │                                                                  │
    │  Quantum Hardware Monitor (量子硬件监控)                         │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │  • 退相干时间 (T1, T2)                                     │  │
    │  │  • 门保真度 (Gate Fidelity)                                │  │
    │  │  • 经典-量子通信延迟 (CQ Delay)                             │  │
    │  │  • 量子处理器队列状态 (Queue Status)                        │  │
    │  │  • 硬件温度/能耗 (Temperature/Energy)                       │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │  Feature Engineering (特征工程)                                  │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │  • 硬件状态特征 (Hardware State Features)                   │  │
    │  │  • 问题特征 (Problem Features) - 维度、复杂度、连通性        │  │
    │  │  • 历史性能特征 (Historical Performance Features)            │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │  Surrogate Neural Network (代理神经网络)                         │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │  Input Layer: [硬件状态, 问题特征, 历史性能]               │  │
    │  │  Hidden Layers: MLP with BatchNorm/Dropout                │  │
    │  │  Output Layer: [量子加速比预测, 通信开销估计]               │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │  Decision Output (决策输出)                                      │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │  predicted_speedup: 预测量子加速比                          │  │
    │  │  communication_overhead: 通信开销估计                        │  │
    │  │  should_offload: 是否应该卸载到量子                          │  │
    │  │  confidence: 决策置信度                                      │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                                                                  │
    └────────────────────────────────────────────────────────────────┘

核心创新点:
    1. 不再仅依赖问题规模进行路由决策
    2. 实时学习量子硬件的实际性能
    3. 预测"净加速比" = 量子加速比 - 通信开销
    4. 只有当净加速比 > 阈值时才触发量子协处理器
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
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch not installed. Surrogate model will use numpy-based fallback.")


class HardwareStatus(Enum):
    AVAILABLE = "available"
    BUSY = "busy"
    MAINTENANCE = "maintenance"
    UNAVAILABLE = "unavailable"
    DEGRADED = "degraded"


@dataclass
class QuantumHardwareState:
    hardware_id: str
    backend_name: str
    status: HardwareStatus = HardwareStatus.AVAILABLE
    
    t1_time: float = 100.0
    t2_time: float = 50.0
    t1_time_std: float = 10.0
    t2_time_std: float = 5.0
    
    gate_fidelity_1q: float = 0.999
    gate_fidelity_2q: float = 0.99
    readout_fidelity: float = 0.98
    
    cq_communication_latency_ms: float = 10.0
    cq_communication_bandwidth_mbps: float = 1000.0
    
    queue_length: int = 0
    estimated_wait_time_ms: float = 0.0
    
    temperature: float = 25.0
    energy_consumption_w: float = 0.0
    
    num_qubits_available: int = 0
    qubit_connectivity: Optional[np.ndarray] = None
    
    last_updated: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_feature_vector(self) -> np.ndarray:
        features = np.array([
            self.t1_time / 1000.0,
            self.t2_time / 1000.0,
            self.t1_time_std / 100.0,
            self.t2_time_std / 100.0,
            self.gate_fidelity_1q,
            self.gate_fidelity_2q,
            self.readout_fidelity,
            self.cq_communication_latency_ms / 1000.0,
            self.cq_communication_bandwidth_mbps / 10000.0,
            self.queue_length / 100.0,
            self.estimated_wait_time_ms / 1000.0,
            self.temperature / 100.0,
            self.energy_consumption_w / 1000.0,
            self.num_qubits_available / 1000.0,
            1.0 if self.status == HardwareStatus.AVAILABLE else 0.0,
        ], dtype=np.float32)
        return features


@dataclass
class ProblemFeatures:
    problem_type: str = "combinatorial"
    
    num_variables: int = 0
    num_objectives: int = 1
    num_constraints: int = 0
    
    problem_complexity: float = 0.5
    connectivity_density: float = 0.5
    
    expected_classical_runtime_ms: float = 0.0
    expected_quantum_runtime_ms: float = 0.0
    
    is_convex: bool = False
    is_quadratic: bool = False
    is_combinatorial: bool = True
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_feature_vector(self) -> np.ndarray:
        features = np.array([
            np.log1p(self.num_variables) / 10.0,
            self.num_objectives / 10.0,
            self.num_constraints / 10.0,
            self.problem_complexity,
            self.connectivity_density,
            np.log1p(self.expected_classical_runtime_ms) / 10.0,
            np.log1p(self.expected_quantum_runtime_ms) / 10.0,
            1.0 if self.is_convex else 0.0,
            1.0 if self.is_quadratic else 0.0,
            1.0 if self.is_combinatorial else 0.0,
        ], dtype=np.float32)
        return features


@dataclass
class HistoricalPerformance:
    problem_features: Optional[ProblemFeatures] = None
    hardware_state: Optional[QuantumHardwareState] = None
    
    actual_speedup: float = 1.0
    actual_communication_overhead_ms: float = 0.0
    actual_quantum_runtime_ms: float = 0.0
    actual_classical_runtime_ms: float = 0.0
    
    success: bool = True
    error_message: Optional[str] = None
    
    timestamp: float = field(default_factory=time.time)
    
    def to_training_sample(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.problem_features or not self.hardware_state:
            return None
        
        hw_features = self.hardware_state.to_feature_vector()
        prob_features = self.problem_features.to_feature_vector()
        
        input_features = np.concatenate([hw_features, prob_features])
        
        target = np.array([
            self.actual_speedup,
            self.actual_communication_overhead_ms / 1000.0,
            1.0 if self.actual_speedup > 1.0 else 0.0,
        ], dtype=np.float32)
        
        return input_features, target


@dataclass
class SurrogatePrediction:
    predicted_speedup: float
    predicted_communication_overhead_ms: float
    
    net_speedup: float
    
    should_offload: bool
    confidence: float
    
    problem_features: Optional[ProblemFeatures] = None
    hardware_state: Optional[QuantumHardwareState] = None
    
    reasoning: str = ""
    alternatives: List[Dict[str, Any]] = field(default_factory=list)


class SurrogateNetwork(nn.Module):
    def __init__(
        self,
        hw_feature_dim: int = 15,
        problem_feature_dim: int = 10,
        hidden_dims: List[int] = None,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        
        input_dim = hw_feature_dim + problem_feature_dim
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim
        
        self.shared_backbone = nn.Sequential(*layers)
        
        self.speedup_head = nn.Sequential(
            nn.Linear(prev_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Softplus(),
        )
        
        self.overhead_head = nn.Sequential(
            nn.Linear(prev_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Softplus(),
        )
        
        self.decision_head = nn.Sequential(
            nn.Linear(prev_dim + 2, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, hw_features, problem_features):
        x = torch.cat([hw_features, problem_features], dim=-1)
        
        shared = self.shared_backbone(x)
        
        speedup = self.speedup_head(shared).squeeze(-1)
        overhead = self.overhead_head(shared).squeeze(-1)
        
        combined = torch.cat([shared, speedup.unsqueeze(-1), overhead.unsqueeze(-1)], dim=-1)
        offload_prob = self.decision_head(combined).squeeze(-1)
        
        return speedup, overhead, offload_prob


class NumpySurrogateModel:
    def __init__(
        self,
        hw_feature_dim: int = 15,
        problem_feature_dim: int = 10,
    ):
        self.hw_feature_dim = hw_feature_dim
        self.problem_feature_dim = problem_feature_dim
        self.input_dim = hw_feature_dim + problem_feature_dim
        
        self.speedup_weights = np.random.randn(self.input_dim, 1) * 0.01
        self.speedup_bias = np.zeros(1)
        
        self.overhead_weights = np.random.randn(self.input_dim, 1) * 0.01
        self.overhead_bias = np.zeros(1)
        
        self.decision_weights = np.random.randn(self.input_dim + 2, 1) * 0.01
        self.decision_bias = np.zeros(1)
        
        self.training_history: List[HistoricalPerformance] = []
        
        self._speedup_baseline = 1.0
        self._overhead_baseline = 10.0
    
    def predict(
        self,
        hw_features: np.ndarray,
        problem_features: np.ndarray,
    ) -> Tuple[float, float, float]:
        x = np.concatenate([hw_features, problem_features])
        
        speedup = max(0.1, np.dot(x, self.speedup_weights) + self.speedup_bias[0])
        speedup = max(speedup, self._speedup_baseline)
        
        overhead = max(0.0, np.dot(x, self.overhead_weights) + self.overhead_bias[0])
        overhead = max(overhead, self._overhead_baseline)
        
        decision_input = np.concatenate([x, [speedup, overhead]])
        offload_prob = 1.0 / (1.0 + np.exp(-np.dot(decision_input, self.decision_weights) - self.decision_bias[0]))
        
        return float(speedup), float(overhead), float(offload_prob)
    
    def update_with_feedback(self, performance: HistoricalPerformance):
        self.training_history.append(performance)
        
        if performance.actual_speedup > 0:
            self._speedup_baseline = 0.9 * self._speedup_baseline + 0.1 * performance.actual_speedup
        
        self._overhead_baseline = (
            0.9 * self._overhead_baseline 
            + 0.1 * performance.actual_communication_overhead_ms
        )
        
        if len(self.training_history) % 10 == 0:
            self._retrain()
    
    def _retrain(self):
        if len(self.training_history) < 10:
            return
        
        samples = []
        for perf in self.training_history[-100:]:
            sample = perf.to_training_sample()
            if sample:
                samples.append(sample)
        
        if not samples:
            return
        
        X = np.array([s[0] for s in samples])
        y_speedup = np.array([s[1][0] for s in samples])
        y_overhead = np.array([s[1][1] for s in samples])
        
        X_pinv = np.linalg.pinv(X)
        self.speedup_weights = np.dot(X_pinv, y_speedup).reshape(-1, 1)
        self.overhead_weights = np.dot(X_pinv, y_overhead).reshape(-1, 1)
        
        if len(X) > 0:
            self.speedup_bias[0] = np.mean(y_speedup - np.dot(X, self.speedup_weights).flatten())
            self.overhead_bias[0] = np.mean(y_overhead - np.dot(X, self.overhead_weights).flatten())


class HardwareMonitor:
    def __init__(
        self,
        hardware_id: str = "default",
        backend_name: str = "simulator",
        logger: Optional[logging.Logger] = None,
    ):
        self.hardware_id = hardware_id
        self.backend_name = backend_name
        self.logger = logger or logging.getLogger(f"Surrogate.Monitor.{hardware_id}")
        
        self._state = QuantumHardwareState(
            hardware_id=hardware_id,
            backend_name=backend_name,
        )
        
        self._state_history: deque = deque(maxlen=1000)
        self._update_lock = threading.Lock()
        
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False
    
    def get_current_state(self) -> QuantumHardwareState:
        with self._update_lock:
            return self._state
    
    def update_state(
        self,
        t1_time: Optional[float] = None,
        t2_time: Optional[float] = None,
        gate_fidelity_1q: Optional[float] = None,
        gate_fidelity_2q: Optional[float] = None,
        readout_fidelity: Optional[float] = None,
        cq_latency_ms: Optional[float] = None,
        queue_length: Optional[int] = None,
        wait_time_ms: Optional[float] = None,
        status: Optional[HardwareStatus] = None,
        num_qubits_available: Optional[int] = None,
    ):
        with self._update_lock:
            if t1_time is not None:
                self._state.t1_time = t1_time
            if t2_time is not None:
                self._state.t2_time = t2_time
            if gate_fidelity_1q is not None:
                self._state.gate_fidelity_1q = gate_fidelity_1q
            if gate_fidelity_2q is not None:
                self._state.gate_fidelity_2q = gate_fidelity_2q
            if readout_fidelity is not None:
                self._state.readout_fidelity = readout_fidelity
            if cq_latency_ms is not None:
                self._state.cq_communication_latency_ms = cq_latency_ms
            if queue_length is not None:
                self._state.queue_length = queue_length
            if wait_time_ms is not None:
                self._state.estimated_wait_time_ms = wait_time_ms
            if status is not None:
                self._state.status = status
            if num_qubits_available is not None:
                self._state.num_qubits_available = num_qubits_available
            
            self._state.last_updated = time.time()
            self._state_history.append(self._state)
    
    def start_simulated_monitoring(self, update_interval_ms: float = 1000.0):
        if self._running:
            return
        
        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._simulated_monitor_loop,
            args=(update_interval_ms,),
            daemon=True,
        )
        self._monitor_thread.start()
        self.logger.info(f"Started simulated hardware monitoring for {self.hardware_id}")
    
    def stop_monitoring(self):
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        self.logger.info(f"Stopped hardware monitoring for {self.hardware_id}")
    
    def _simulated_monitor_loop(self, update_interval_ms: float):
        import random
        
        while self._running:
            try:
                t1_noise = np.random.normal(0, 5.0)
                t2_noise = np.random.normal(0, 2.0)
                
                fidelity_decay = 0.0001 * random.random()
                
                queue_variation = random.randint(-2, 2)
                latency_variation = np.random.normal(0, 1.0)
                
                with self._update_lock:
                    self._state.t1_time = max(50.0, self._state.t1_time + t1_noise)
                    self._state.t2_time = max(25.0, self._state.t2_time + t2_noise)
                    
                    self._state.gate_fidelity_1q = max(
                        0.99, 
                        min(0.9999, self._state.gate_fidelity_1q - fidelity_decay)
                    )
                    self._state.gate_fidelity_2q = max(
                        0.95,
                        min(0.995, self._state.gate_fidelity_2q - fidelity_decay * 2)
                    )
                    
                    self._state.queue_length = max(
                        0, 
                        min(100, self._state.queue_length + queue_variation)
                    )
                    
                    self._state.estimated_wait_time_ms = (
                        self._state.queue_length * 50.0 
                        + abs(np.random.normal(0, 10.0))
                    )
                    
                    self._state.cq_communication_latency_ms = max(
                        1.0,
                        self._state.cq_communication_latency_ms + latency_variation
                    )
                    
                    self._state.last_updated = time.time()
                
                self._state_history.append(self._state)
                
            except Exception as e:
                self.logger.error(f"Simulated monitor error: {e}")
            
            time.sleep(update_interval_ms / 1000.0)
    
    def get_state_history(self, n: int = 100) -> List[QuantumHardwareState]:
        return list(self._state_history)[-n:]


class SurrogateModelManager:
    def __init__(
        self,
        use_torch: bool = True,
        hw_feature_dim: int = 15,
        problem_feature_dim: int = 10,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger("Surrogate.Manager")
        
        self._use_torch = use_torch and HAS_TORCH
        
        if self._use_torch:
            self._model = SurrogateNetwork(
                hw_feature_dim=hw_feature_dim,
                problem_feature_dim=problem_feature_dim,
            )
            self._optimizer = optim.Adam(self._model.parameters(), lr=0.001)
            self._model.eval()
            self.logger.info("Using PyTorch-based surrogate model")
        else:
            self._model = NumpySurrogateModel(
                hw_feature_dim=hw_feature_dim,
                problem_feature_dim=problem_feature_dim,
            )
            self.logger.info("Using NumPy-based surrogate model (fallback)")
        
        self._hardware_monitors: Dict[str, HardwareMonitor] = {}
        self._performance_history: deque = deque(maxlen=10000)
        
        self._offload_threshold = 1.05
        self._confidence_threshold = 0.6
        
        self._total_predictions = 0
        self._correct_predictions = 0
    
    def register_hardware_monitor(
        self,
        hardware_id: str,
        backend_name: str = "simulator",
        start_monitoring: bool = True,
    ) -> HardwareMonitor:
        if hardware_id in self._hardware_monitors:
            self.logger.warning(f"Hardware monitor {hardware_id} already registered, reusing")
            return self._hardware_monitors[hardware_id]
        
        monitor = HardwareMonitor(
            hardware_id=hardware_id,
            backend_name=backend_name,
            logger=self.logger,
        )
        
        self._hardware_monitors[hardware_id] = monitor
        
        if start_monitoring:
            monitor.start_simulated_monitoring()
        
        self.logger.info(f"Registered hardware monitor: {hardware_id} (backend: {backend_name})")
        return monitor
    
    def get_hardware_monitor(self, hardware_id: str) -> Optional[HardwareMonitor]:
        return self._hardware_monitors.get(hardware_id)
    
    def get_all_hardware_states(self) -> Dict[str, QuantumHardwareState]:
        return {
            hw_id: monitor.get_current_state()
            for hw_id, monitor in self._hardware_monitors.items()
        }
    
    def predict(
        self,
        problem_features: ProblemFeatures,
        hardware_id: Optional[str] = None,
    ) -> SurrogatePrediction:
        if hardware_id is None:
            best_hw_id, best_state = self._select_best_hardware(problem_features)
            hardware_id = best_hw_id
            hardware_state = best_state
        else:
            hardware_state = (
                self._hardware_monitors[hardware_id].get_current_state()
                if hardware_id in self._hardware_monitors
                else QuantumHardwareState(hardware_id=hardware_id, backend_name="unknown")
            )
        
        hw_features = hardware_state.to_feature_vector()
        prob_features = problem_features.to_feature_vector()
        
        if self._use_torch:
            with torch.no_grad():
                hw_t = torch.tensor(hw_features, dtype=torch.float32).unsqueeze(0)
                prob_t = torch.tensor(prob_features, dtype=torch.float32).unsqueeze(0)
                
                speedup, overhead, offload_prob = self._model(hw_t, prob_t)
                
                predicted_speedup = float(speedup.item())
                predicted_overhead_ms = float(overhead.item()) * 1000.0
                confidence = float(offload_prob.item())
        else:
            predicted_speedup, predicted_overhead_ms, confidence = self._model.predict(
                hw_features, prob_features
            )
        
        quantum_effective_runtime = (
            problem_features.expected_quantum_runtime_ms 
            / predicted_speedup
            if predicted_speedup > 0 else float('inf')
        )
        
        total_quantum_cost = quantum_effective_runtime + predicted_overhead_ms
        
        classical_runtime = problem_features.expected_classical_runtime_ms
        
        if classical_runtime > 0:
            net_speedup = classical_runtime / total_quantum_cost
        else:
            net_speedup = predicted_speedup - (predicted_overhead_ms / 100.0)
        
        should_offload = (
            net_speedup > self._offload_threshold 
            and confidence > self._confidence_threshold
            and hardware_state.status == HardwareStatus.AVAILABLE
        )
        
        reasoning = self._generate_reasoning(
            predicted_speedup,
            predicted_overhead_ms,
            net_speedup,
            confidence,
            hardware_state,
            problem_features,
            should_offload,
        )
        
        self._total_predictions += 1
        
        return SurrogatePrediction(
            predicted_speedup=predicted_speedup,
            predicted_communication_overhead_ms=predicted_overhead_ms,
            net_speedup=net_speedup,
            should_offload=should_offload,
            confidence=confidence,
            problem_features=problem_features,
            hardware_state=hardware_state,
            reasoning=reasoning,
        )
    
    def _select_best_hardware(
        self,
        problem_features: ProblemFeatures,
    ) -> Tuple[str, QuantumHardwareState]:
        if not self._hardware_monitors:
            default_state = QuantumHardwareState(
                hardware_id="default",
                backend_name="simulator",
            )
            return "default", default_state
        
        best_score = -float('inf')
        best_hw_id = None
        best_state = None
        
        for hw_id, monitor in self._hardware_monitors.items():
            state = monitor.get_current_state()
            
            score = 0.0
            
            if state.status == HardwareStatus.AVAILABLE:
                score += 100.0
            
            score += state.gate_fidelity_1q * 50.0
            score += state.gate_fidelity_2q * 30.0
            
            score += state.t1_time / 10.0
            score += state.t2_time / 10.0
            
            score -= state.queue_length * 2.0
            score -= state.estimated_wait_time_ms / 100.0
            score -= state.cq_communication_latency_ms / 10.0
            
            if problem_features.num_variables > state.num_qubits_available:
                score -= 1000.0
            
            if score > best_score:
                best_score = score
                best_hw_id = hw_id
                best_state = state
        
        if best_hw_id is None:
            best_hw_id = list(self._hardware_monitors.keys())[0]
            best_state = self._hardware_monitors[best_hw_id].get_current_state()
        
        return best_hw_id, best_state
    
    def _generate_reasoning(
        self,
        speedup: float,
        overhead: float,
        net_speedup: float,
        confidence: float,
        hw_state: QuantumHardwareState,
        prob_features: ProblemFeatures,
        should_offload: bool,
    ) -> str:
        if should_offload:
            reasoning = (
                f"推荐卸载到量子硬件 {hw_state.hardware_id}。\n"
                f"  - 预测量子加速比: {speedup:.2f}x\n"
                f"  - 预计通信开销: {overhead:.2f}ms\n"
                f"  - 净加速比: {net_speedup:.2f}x\n"
                f"  - 决策置信度: {confidence:.2%}\n"
                f"  - 硬件状态: {hw_state.status.value}\n"
                f"  - 门保真度 (1Q/2Q): {hw_state.gate_fidelity_1q:.4f}/{hw_state.gate_fidelity_2q:.4f}\n"
                f"  - 队列等待时间: {hw_state.estimated_wait_time_ms:.1f}ms"
            )
        else:
            reasoning = (
                f"不推荐卸载到量子硬件，建议使用经典计算。\n"
                f"  - 预测量子加速比: {speedup:.2f}x\n"
                f"  - 预计通信开销: {overhead:.2f}ms\n"
                f"  - 净加速比: {net_speedup:.2f}x (阈值: {self._offload_threshold}x)\n"
                f"  - 决策置信度: {confidence:.2%} (阈值: {self._confidence_threshold:.0%})\n"
                f"  - 硬件状态: {hw_state.status.value}\n"
                f"原因: "
            )
            if net_speedup < self._offload_threshold:
                reasoning += "净加速比低于阈值 "
            if confidence < self._confidence_threshold:
                reasoning += "决策置信度不足 "
            if hw_state.status != HardwareStatus.AVAILABLE:
                reasoning += "硬件不可用 "
        
        return reasoning
    
    def record_performance(self, performance: HistoricalPerformance):
        self._performance_history.append(performance)
        
        if isinstance(self._model, NumpySurrogateModel):
            self._model.update_with_feedback(performance)
        
        if performance.problem_features and performance.hardware_state:
            actual_net_speedup = (
                performance.actual_classical_runtime_ms 
                / max(1.0, performance.actual_quantum_runtime_ms + performance.actual_communication_overhead_ms)
            )
            
            predicted = self.predict(
                performance.problem_features,
                hardware_id=performance.hardware_state.hardware_id if performance.hardware_state else None,
            )
            
            actual_offload_beneficial = actual_net_speedup > self._offload_threshold
            
            if (predicted.should_offload == actual_offload_beneficial):
                self._correct_predictions += 1
        
        self.logger.debug(
            f"Recorded performance: speedup={performance.actual_speedup:.2f}x, "
            f"quantum_time={performance.actual_quantum_runtime_ms}ms"
        )
    
    def train_with_batch(self, samples: List[HistoricalPerformance], epochs: int = 10):
        if not self._use_torch:
            for sample in samples:
                if isinstance(self._model, NumpySurrogateModel):
                    self._model.update_with_feedback(sample)
            return
        
        training_data = []
        for perf in samples:
            sample = perf.to_training_sample()
            if sample:
                training_data.append(sample)
        
        if not training_data:
            self.logger.warning("No valid training samples")
            return
        
        X = torch.tensor(np.array([s[0] for s in training_data]), dtype=torch.float32)
        y_speedup = torch.tensor(np.array([s[1][0] for s in training_data]), dtype=torch.float32)
        y_overhead = torch.tensor(np.array([s[1][1] for s in training_data]), dtype=torch.float32)
        y_decision = torch.tensor(np.array([s[1][2] for s in training_data]), dtype=torch.float32)
        
        dataset = TensorDataset(X, y_speedup, y_overhead, y_decision)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        self._model.train()
        
        for epoch in range(epochs):
            total_loss = 0.0
            
            for batch_X, batch_speedup, batch_overhead, batch_decision in dataloader:
                self._optimizer.zero_grad()
                
                pred_speedup, pred_overhead, pred_decision = self._model(
                    batch_X[:, :15], batch_X[:, 15:]
                )
                
                loss_speedup = nn.functional.mse_loss(pred_speedup, batch_speedup)
                loss_overhead = nn.functional.mse_loss(pred_overhead, batch_overhead)
                loss_decision = nn.functional.binary_cross_entropy(pred_decision, batch_decision)
                
                loss = loss_speedup + loss_overhead + loss_decision
                
                loss.backward()
                self._optimizer.step()
                
                total_loss += loss.item()
            
            self.logger.debug(f"Surrogate model training epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")
        
        self._model.eval()
    
    def get_statistics(self) -> Dict[str, Any]:
        accuracy = (
            self._correct_predictions / self._total_predictions
            if self._total_predictions > 0 else 0.0
        )
        
        return {
            "use_torch": self._use_torch,
            "total_predictions": self._total_predictions,
            "correct_predictions": self._correct_predictions,
            "prediction_accuracy": accuracy,
            "registered_hardware": list(self._hardware_monitors.keys()),
            "performance_history_size": len(self._performance_history),
            "offload_threshold": self._offload_threshold,
            "confidence_threshold": self._confidence_threshold,
        }
    
    def set_thresholds(
        self,
        offload_threshold: Optional[float] = None,
        confidence_threshold: Optional[float] = None,
    ):
        if offload_threshold is not None:
            self._offload_threshold = offload_threshold
            self.logger.info(f"Set offload threshold to {offload_threshold}x")
        
        if confidence_threshold is not None:
            self._confidence_threshold = confidence_threshold
            self.logger.info(f"Set confidence threshold to {confidence_threshold:.0%}")


__all__ = [
    'HardwareStatus',
    'QuantumHardwareState',
    'ProblemFeatures',
    'HistoricalPerformance',
    'SurrogatePrediction',
    'SurrogateNetwork',
    'NumpySurrogateModel',
    'HardwareMonitor',
    'SurrogateModelManager',
    'HAS_TORCH',
]
