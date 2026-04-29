"""
强化学习算力编排环境 (RL Orchestration Environment)
============================================

本模块实现基于强化学习的算力编排系统，支持Stable-Baselines3兼容的Gym环境。

核心创新点：
1. **状态空间 (State Space)**: 整合经济-环境-效能多维度数据
   - 经济特征：实时电价、成本趋势
   - 环境特征：碳排放因子、绿电占比
   - 合规特征：数据敏感度、合规成本
   - 效能特征：硬件状态、加速比预测
   - 问题特征：问题规模、复杂度

2. **动作空间 (Action Space)**: 算力分配策略
   - 离散动作：选择计算后端（经典CPU/量子协处理器）
   - 连续动作：资源分配比例、任务调度参数

3. **动态奖励函数 (Dynamic Reward Function)**:
   - 在线学习调整权重
   - 多目标加权求和
   - 考虑全生命周期成本

架构:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                    RL 算力编排环境架构                                    │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │                    状态空间 (State Space)                           │   │
    │  │                                                                 │   │
    │  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │   │
    │  │  │ 经济特征  │  │ 环境特征  │  │ 合规特征  │  │ 效能特征  │   │   │
    │  │  │Economic  │  │Environmental│  │Compliance  │  │Efficiency  │   │   │
    │  │  │          │  │          │  │          │  │          │   │   │
    │  │  │ • 电价   │  │ • 碳排放 │  │ • 敏感度  │  │ • 加速比  │   │   │
    │  │  │ • 峰谷   │  │ • 绿电   │  │ • 合规成本 │  │ • 延迟   │   │   │
    │  │  │ • 预测   │  │ • 碳税   │  │ • 隐私评分  │  │ • 队列   │   │   │
    │  │  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │   │
    │  │                                                                 │   │
    │  │  维度: 27维 (6经济 + 4环境 + 6合规 + 7效能 + 4问题)          │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                              │                                           │
    │                              ▼                                           │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │                    动作空间 (Action Space)                      │   │
    │  │                                                                 │   │
    │  │  离散动作 (Discrete):                                            │   │
    │  │  ┌─────────────────────────────────────────────────────┐      │   │
    │  │  │  0: 仅经典CPU执行                                │      │   │
    │  │  │  1: 仅量子协处理器执行                            │      │   │
    │  │  │  2: 经典+量子混合执行 (按问题分段)                   │      │   │
    │  │  │  3: 延迟执行 (等待电价下降)                         │      │   │
    │  │  └─────────────────────────────────────────────────────┘      │   │
    │  │                                                                 │   │
    │  │  连续动作参数 (Continuous Parameters):                           │   │
    │  │  • 资源分配比例 (0-1)                                           │   │
    │  │  • 任务优先级 (0-1)                                             │   │
    │  │  • 延迟容忍度 (0-1)                                             │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                              │                                           │
    │                              ▼                                           │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │                    动态奖励函数 (Dynamic Reward Function)            │   │
    │  │                                                                 │   │
    │  │  奖励 = - (α*经济成本 + β*环境成本 + γ*合规成本 + δ*效能损失) │   │
    │  │                                                                 │   │
    │  │  权重动态调整 (Online Learning):                               │   │
    │  │  • α: 根据电价波动率                                              │   │
    │  │  • β: 根据碳排放强度趋势                                        │   │
    │  │  • γ: 根据合规要求变化                                        │   │
    │  │  • δ: 根据任务SLA要求                                          │   │
    │  │                                                                 │   │
    │  │  额外奖励项:                                                  │   │
    │  │  • 成功完成任务: +1.0                                          │   │
    │  │  • SLA满足: +0.5                                              │   │
    │  │  • 资源利用优化: +0.3                                           │   │
    │  │  • 长期成本节约: +0.2 * 节约比例                                │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
"""

import logging
import time
from typing import (
    Any, Dict, List, Optional, Tuple, Union, Callable,
    TypeVar, Generic
)
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
from collections import deque
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    HAS_GYMNASIUM = True
except ImportError:
    try:
        import gym
        from gym import spaces
        HAS_GYMNASIUM = False
    except ImportError:
        gym = None
        spaces = None
        HAS_GYMNASIUM = False

try:
    from stable_baselines3 import PPO, DQN, A2C, SAC
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecEnv
    HAS_STABLE_BASELINES = True
except ImportError:
    PPO = None
    DQN = None
    A2C = None
    SAC = None
    HAS_STABLE_BASELINES = False

from .eee_data import (
    EEEState,
    EEEDataManager,
    ElectricityPriceData,
    CarbonEmissionData,
    ComplianceData,
    ComplianceLevel,
)


class ComputeBackend(Enum):
    CLASSICAL_ONLY = "classical_only"
    QUANTUM_ONLY = "quantum_only"
    HYBRID = "hybrid"
    DELAY_EXECUTION = "delay_execution"


@dataclass
class OrchestrationAction:
    backend: ComputeBackend
    resource_allocation_ratio: float = 1.0
    task_priority: float = 0.5
    delay_tolerance: float = 0.0
    
    def to_discrete(self) -> int:
        action_map = {
            ComputeBackend.CLASSICAL_ONLY: 0,
            ComputeBackend.QUANTUM_ONLY: 1,
            ComputeBackend.HYBRID: 2,
            ComputeBackend.DELAY_EXECUTION: 3,
        }
        return action_map.get(self.backend, 0)
    
    @classmethod
    def from_discrete(cls, action: int) -> "OrchestrationAction":
        backend_map = {
            0: ComputeBackend.CLASSICAL_ONLY,
            1: ComputeBackend.QUANTUM_ONLY,
            2: ComputeBackend.HYBRID,
            3: ComputeBackend.DELAY_EXECUTION,
        }
        return cls(
            backend=backend_map.get(action, ComputeBackend.CLASSICAL_ONLY)
        )


@dataclass
class OrchestrationWeights:
    economic_weight: float = 0.35
    environmental_weight: float = 0.25
    compliance_weight: float = 0.20
    efficiency_weight: float = 0.20
    
    learning_rate: float = 0.01
    momentum: float = 0.9
    
    _history: List[Dict[str, float]] = field(default_factory=list)
    _gradient_accumulator: Dict[str, float] = field(default_factory=lambda: {
        'economic': 0.0,
        'environmental': 0.0,
        'compliance': 0.0,
        'efficiency': 0.0,
    })
    
    def normalize(self):
        total = (
            self.economic_weight
            + self.environmental_weight
            + self.compliance_weight
            + self.efficiency_weight
        )
        if total > 0:
            self.economic_weight /= total
            self.environmental_weight /= total
            self.compliance_weight /= total
            self.efficiency_weight /= total
    
    def update_based_on_state(
        self,
        eee_state: EEEState,
        problem_features: Optional[Dict[str, Any]] = None,
    ):
        gradients = {
            'economic': 0.0,
            'environmental': 0.0,
            'compliance': 0.0,
            'efficiency': 0.0,
        }
        
        if eee_state.electricity:
            price_volatility = eee_state.electricity.price_per_kwh_std
            price_ratio = eee_state.electricity.price_per_kwh / 0.5
            
            if price_ratio > 1.5:
                gradients['economic'] = 0.1 * (price_ratio - 1.0)
            elif price_ratio < 0.8:
                gradients['economic'] = -0.05
        
        if eee_state.carbon:
            carbon_intensity_ratio = eee_state.carbon.carbon_intensity_g_per_kwh / 500.0
            
            if carbon_intensity_ratio > 1.2:
                gradients['environmental'] = 0.1 * (carbon_intensity_ratio - 1.0)
            elif carbon_intensity_ratio < 0.8:
                gradients['environmental'] = -0.05
        
        if eee_state.compliance:
            level_map = {
                ComplianceLevel.LOW: 0.25,
                ComplianceLevel.MEDIUM: 0.5,
                ComplianceLevel.HIGH: 0.75,
                ComplianceLevel.CRITICAL: 1.0,
            }
            sensitivity_score = level_map.get(eee_state.compliance.data_sensitivity_level, 0.5)
            
            if sensitivity_score > 0.7:
                gradients['compliance'] = 0.1 * (sensitivity_score - 0.5)
        
        if problem_features:
            num_variables = problem_features.get('num_variables', 0)
            if num_variables > 50:
                gradients['efficiency'] = 0.05 * (num_variables / 100.0)
        
        for key in gradients:
            self._gradient_accumulator[key] = (
                self.momentum * self._gradient_accumulator[key]
                + (1 - self.momentum) * gradients[key]
            )
        
        current_weights = np.array([
            self.economic_weight,
            self.environmental_weight,
            self.compliance_weight,
            self.efficiency_weight,
        ])
        
        grads = np.array([
            self._gradient_accumulator['economic'],
            self._gradient_accumulator['environmental'],
            self._gradient_accumulator['compliance'],
            self._gradient_accumulator['efficiency'],
        ])
        
        new_weights = current_weights + self.learning_rate * grads
        
        new_weights = np.clip(new_weights, 0.05, 0.8)
        
        total = new_weights.sum()
        if total > 0:
            new_weights /= total
        
        self.economic_weight = float(new_weights[0])
        self.environmental_weight = float(new_weights[1])
        self.compliance_weight = float(new_weights[2])
        self.efficiency_weight = float(new_weights[3])
        
        self._history.append({
            'economic': self.economic_weight,
            'environmental': self.environmental_weight,
            'compliance': self.compliance_weight,
            'efficiency': self.efficiency_weight,
            'timestamp': time.time(),
        })
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'economic_weight': self.economic_weight,
            'environmental_weight': self.environmental_weight,
            'compliance_weight': self.compliance_weight,
            'efficiency_weight': self.efficiency_weight,
        }


@dataclass
class OrchestrationResult:
    action: OrchestrationAction
    selected_backend: ComputeBackend
    
    total_cost: float
    cost_breakdown: Dict[str, float]
    
    expected_runtime_ms: float
    energy_consumption_kwh: float
    
    success: bool
    reward: float
    
    eee_state_at_time: Optional[EEEState] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)


class RLOrchestrationEnv:
    if HAS_GYMNASIUM or gym:
        if HAS_GYMNASIUM:
            metadata = {"render_modes": ["human"]}
        else:
            metadata = {"render.modes": ["human"]}
    
    def __init__(
        self,
        eee_data_manager: Optional[EEEDataManager] = None,
        region: str = "changchun",
        weights: Optional[OrchestrationWeights] = None,
        max_steps_per_episode: int = 100,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger("RL.OrchestrationEnv")
        
        self._eee_manager = eee_data_manager or EEEDataManager(region=region)
        
        self._weights = weights or OrchestrationWeights()
        
        self._max_steps = max_steps_per_episode
        self._current_step = 0
        self._episode_count = 0
        
        self._task_queue: List[Dict[str, Any]] = []
        self._completed_tasks: List[OrchestrationResult] = []
        
        self._total_reward = 0.0
        self._total_cost = 0.0
        
        self._history: deque = deque(maxlen=1000)
        
        self._setup_spaces()
    
    def _setup_spaces(self):
        if spaces is None:
            self.observation_space = None
            self.action_space = None
            self.logger.warning("Gym not installed, spaces not available")
            return
        
        obs_dim = self._get_observation_dim()
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        
        self.action_space = spaces.Discrete(4)
    
    def _get_observation_dim(self) -> int:
        return 27
    
    def _get_observation(self) -> np.ndarray:
        eee_state = self._eee_manager.get_current_state()
        
        if len(self._task_queue) > 0:
            problem_features = self._task_queue[0]
        else:
            problem_features = {
                'num_variables': 0,
                'num_objectives': 1,
                'num_constraints': 0,
                'problem_complexity': 0.5,
            }
        
        eee_state.problem_features = problem_features
        
        obs = eee_state.to_state_vector(
            include_hardware=True,
            include_problem=True,
        )
        
        queue_info = np.array([
            len(self._task_queue) / 100.0,
            self._current_step / self._max_steps,
        ], dtype=np.float32)
        
        return np.concatenate([obs, queue_info])
    
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            np.random.seed(seed)
        
        self._current_step = 0
        self._total_reward = 0.0
        self._total_cost = 0.0
        self._episode_count += 1
        
        if options and 'tasks' in options:
            self._task_queue = options['tasks']
        else:
            self._generate_random_tasks()
        
        info = {
            'episode': self._episode_count,
            'queue_size': len(self._task_queue),
        }
        
        return self._get_observation(), info
    
    def _generate_random_tasks(self, num_tasks: int = 10):
        self._task_queue = []
        
        for i in range(num_tasks):
            num_variables = np.random.randint(5, 100)
            
            self._task_queue.append({
                'task_id': f'task_{i}_{int(time.time())}',
                'num_variables': num_variables,
                'num_objectives': np.random.randint(1, 4),
                'num_constraints': np.random.randint(0, 20),
                'problem_complexity': np.random.uniform(0.3, 0.9),
                'deadline_ms': np.random.uniform(1000, 10000),
                'priority': np.random.uniform(0.1, 1.0),
            })
    
    def step(
        self,
        action: Union[int, np.ndarray],
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._current_step += 1
        
        if isinstance(action, np.ndarray):
            action = int(action[0])
        
        orchestration_action = OrchestrationAction.from_discrete(action)
        
        reward, info = self._execute_action(orchestration_action)
        
        self._total_reward += reward
        
        terminated = self._current_step >= self._max_steps or len(self._task_queue) == 0
        truncated = False
        
        if terminated:
            info['final_reward = self._get_final_reward()
            reward += final_reward
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _execute_action(
        self,
        action: OrchestrationAction,
    ) -> Tuple[float, Dict[str, Any]]:
        if len(self._task_queue) == 0:
            return 0.0, {'reason': 'no_tasks'}
        
        task = self._task_queue[0]
        eee_state = self._eee_manager.get_current_state()
        
        estimated_cost, cost_breakdown = self._estimate_cost(
            task=task,
            action=action,
            eee_state=eee_state,
        )
        
        estimated_runtime = self._estimate_runtime(task, action)
        
        success = True
        
        reward = self._calculate_reward(
            action, estimated_cost, estimated_runtime, eee_state)
        
        if action.backend != ComputeBackend.DELAY_EXECUTION:
            self._task_queue.pop(0)
            
            result = OrchestrationResult(
                action=action,
                selected_backend=action.backend,
                total_cost=estimated_cost,
                cost_breakdown=cost_breakdown,
                expected_runtime_ms=estimated_runtime,
                energy_consumption_kwh=cost_breakdown.get('energy_consumption_kwh', 0.0),
                success=success,
                reward=reward,
                eee_state_at_time=eee_state,
                metadata={'task': task},
            )
            self._completed_tasks.append(result)
            self._total_cost += estimated_cost
        
        self._weights.update_based_on_state(eee_state, task)
        
        info = {
            'action': action.backend.value,
            'cost': estimated_cost,
            'cost_breakdown': cost_breakdown,
            'runtime': estimated_runtime,
            'weights': self._weights.to_dict(),
        }
        
        return reward, info
    
    def _estimate_cost(
        self,
        task: Dict[str, Any],
        action: OrchestrationAction,
        eee_state: EEEState,
    ) -> Tuple[float, Dict[str, float]]:
        num_variables = task.get('num_variables', 10)
        
        if action.backend == ComputeBackend.CLASSICAL_ONLY:
            runtime_seconds = num_variables * 0.1
            power_watts = 100.0
            data_transfer_gb = 0.01
        
        elif action.backend == ComputeBackend.QUANTUM_ONLY:
            runtime_seconds = num_variables * 0.05
            power_watts = 500.0
            data_transfer_gb = 0.1
        
        elif action.backend == ComputeBackend.HYBRID:
            runtime_seconds = num_variables * 0.03
            power_watts = 300.0
            data_transfer_gb = 0.05
        
        else:
            runtime_seconds = num_variables * 0.01
            power_watts = 50.0
            data_transfer_gb = 0.0
        
        cost_breakdown = eee_state.calculate_total_cost(
            runtime_seconds=runtime_seconds,
            power_watts=power_watts,
            data_transfer_gb=data_transfer_gb,
        )
        
        if action.backend == ComputeBackend.DELAY_EXECUTION:
            if eee_state.electricity:
                delay_cost = -0.1 * task.get('priority', 0.5)
                cost_breakdown['delay_penalty'] = delay_cost
                cost_breakdown['total_cost'] = max(0.0, cost_breakdown['total_cost'] + delay_cost)
        
        total_cost = cost_breakdown.get('total_cost', 0.0)
        
        return total_cost, cost_breakdown
    
    def _estimate_runtime(
        self,
        task: Dict[str, Any],
        action: OrchestrationAction,
    ) -> float:
        num_variables = task.get('num_variables', 10)
        
        runtime_map = {
            ComputeBackend.CLASSICAL_ONLY: 100.0,
            ComputeBackend.QUANTUM_ONLY: 50.0,
            ComputeBackend.HYBRID: 30.0,
            ComputeBackend.DELAY_EXECUTION: 10.0,
        }
        
        base_runtime = runtime_map.get(action.backend, 100.0)
        
        return base_runtime * num_variables
    
    def _calculate_reward(
        self,
        action: OrchestrationAction,
        estimated_cost: float,
        estimated_runtime: float,
        eee_state: EEEState,
    ) -> float:
        base_reward = 0.0
        
        normalized_cost = min(1.0, estimated_cost / 10.0)
        base_reward -= self._weights.economic_weight * (1.0 - normalized_cost)
        
        if eee_state.carbon:
            carbon_intensity = eee_state.carbon.carbon_intensity_g_per_kwh
            normalized_carbon = min(1.0, carbon_intensity / 1000.0)
            base_reward += self._weights.environmental_weight * (1.0 - normalized_carbon)
        
        if eee_state.compliance:
            level_map = {
                ComplianceLevel.LOW: 0.25,
                ComplianceLevel.MEDIUM: 0.5,
                ComplianceLevel.HIGH: 0.75,
                ComplianceLevel.CRITICAL: 1.0,
            }
            sensitivity = level_map.get(eee_state.compliance.data_sensitivity_level, 0.5)
            
            if action.backend == ComputeBackend.CLASSICAL_ONLY:
                base_reward += self._weights.compliance_weight * sensitivity
            elif action.backend == ComputeBackend.QUANTUM_ONLY and sensitivity > 0.7:
                base_reward -= self._weights.compliance_weight * sensitivity * 0.5
        
        if action.backend != ComputeBackend.DELAY_EXECUTION:
            normalized_runtime = min(1.0, estimated_runtime / 1000.0)
            base_reward += self._weights.efficiency_weight * (1.0 - normalized_runtime)
        
        base_reward += 0.1
        
        return float(base_reward)
    
    def _get_final_reward(self) -> float:
        final_reward = 0.0
        
        if len(self._task_queue) == 0:
            final_reward += 1.0
        
        if self._total_cost > 0:
            cost_efficiency = 1.0 / (1.0 + self._total_cost)
            final_reward += cost_efficiency
        
        return final_reward
    
    def render(self, mode: str = "human"):
        if mode == "human":
            eee_state = self._eee_manager.get_current_state()
            
            print(f"\n{'='*60}")
            print(f"Step {self._current_step}/{self._max_steps}")
            print(f"{'='*60}")
            print(f"Queue size: {len(self._task_queue)}")
            print(f"Total reward: {self._total_reward:.4f}")
            print(f"Total cost: {self._total_cost:.4f}")
            print(f"\nWeights: {self._weights.to_dict()}")
            
            if eee_state.electricity:
                print(f"\nElectricity: {eee_state.electricity.price_per_kwh:.3f} yuan/kWh")
            if eee_state.carbon:
                print(f"Carbon intensity: {eee_state.carbon.carbon_intensity_g_per_kwh:.0f} g/kWh")
                print(f"Renewable ratio: {eee_state.carbon.renewable_energy_ratio:.1%}")
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'episode': self._episode_count,
            'current_step': self._current_step,
            'total_reward': self._total_reward,
            'total_cost': self._total_cost,
            'queue_size': len(self._task_queue),
            'completed_tasks': len(self._completed_tasks),
            'weights': self._weights.to_dict(),
            'eee_manager_stats': self._eee_manager.get_statistics(),
        }


class RLOrchestrationAgent:
    def __init__(
        self,
        env: Optional[RLOrchestrationEnv] = None,
        algorithm: str = "PPO",
        learning_rate: float = 3e-4,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        verbose: int = 1,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger("RL.OrchestrationAgent")
        self._env = env
        
        self._algorithm_name = algorithm
        self._model = None
        self._is_trained = False
        
        self._training_stats: Dict[str, List[float]] = {
            'rewards': [],
            'losses': [],
            'episodes': [],
        }
        
        if HAS_STABLE_BASELINES and self._env is not None:
            self._setup_model(
                learning_rate=learning_rate,
                batch_size=batch_size,
                n_epochs=n_epochs,
                gamma=gamma,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                verbose=verbose,
            )
        else:
            self.logger.warning(
                "Stable-Baselines3 not installed or no environment provided. "
                "Using fallback heuristic policy."
            )
    
    def _setup_model(
        self,
        learning_rate: float,
        batch_size: int,
        n_epochs: int,
        gamma: float,
        gae_lambda: float,
        clip_range: float,
        verbose: int,
    ):
        if not HAS_STABLE_BASELINES or self._env is None:
            return
        
        algorithm_map = {
            'PPO': PPO,
            'DQN': DQN,
            'A2C': A2C,
            'SAC': SAC,
        }
        
        algorithm_class = algorithm_map.get(self._algorithm_name, PPO)
        
        if algorithm_class is None:
            self.logger.warning(
                f"Algorithm {self._algorithm_name} not available, using PPO"
            )
            algorithm_class = PPO
        
        try:
            if self._algorithm_name == 'DQN':
                self._model = algorithm_class(
                    "MlpPolicy",
                    self._env,
                    learning_rate=learning_rate,
                    verbose=verbose,
                )
            else:
                self._model = algorithm_class(
                    "MlpPolicy",
                    self._env,
                    learning_rate=learning_rate,
                    n_steps=batch_size,
                    batch_size=batch_size,
                    n_epochs=n_epochs,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                    clip_range=clip_range,
                    verbose=verbose,
                )
            
            self.logger.info(
                f"Created {self._algorithm_name} model for orchestration"
            )
            
        except Exception as e:
            self.logger.error(f"Failed to create RL model: {e}")
            self._model = None
    
    def train(
        self,
        total_timesteps: int = 10000,
        progress_bar: bool = False,
    ) -> Dict[str, Any]:
        if self._model is None:
            self.logger.warning(
                "No RL model available. Cannot train. "
                "Install Stable-Baselines3 for full RL capability."
            )
            return {'status': 'no_model', 'timesteps': 0}
        
        try:
            self._model.learn(
                total_timesteps=total_timesteps,
                progress_bar=progress_bar,
            )
            self._is_trained = True
            
            self.logger.info(f"Trained model for {total_timesteps} timesteps")
            
            return {
                'status': 'success',
                'timesteps': total_timesteps,
                'algorithm': self._algorithm_name,
            }
            
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        if self._model is not None and self._is_trained:
            action, _states = self._model.predict(
                observation,
                deterministic=deterministic,
            )
            return int(action), {'source': 'rl_model'}
        
        return self._heuristic_predict(observation)
    
    def _heuristic_predict(
        self,
        observation: np.ndarray,
    ) -> Tuple[int, Dict[str, Any]]:
        if len(observation) < 27:
            return 0, {'source': 'heuristic_default'}
        
        price_idx = 0
        price = observation[price_idx]
        
        carbon_idx = 6
        carbon = observation[carbon_idx]
        
        renewable_idx = 7
        renewable = observation[renewable_idx]
        
        compliance_idx = 10
        compliance_sensitivity = observation[compliance_idx]
        
        num_vars_idx = 20
        num_vars = observation[num_vars_idx]
        
        if price > 0.5:
            if renewable > 0.3:
                action = 1
            else:
                action = 3
        elif num_vars > 0.5:
            if compliance_sensitivity < 0.7:
                action = 2
            else:
                action = 1
        else:
            action = 0
        
        return action, {'source': 'heuristic'}
    
    def get_weights(self) -> OrchestrationWeights:
        if self._env is not None:
            return self._env._weights
        return OrchestrationWeights()
    
    def save(self, path: str):
        if self._model is not None:
            self._model.save(path)
            self.logger.info(f"Saved model to {path}")
        else:
            self.logger.warning("No model to save")
    
    @classmethod
    def load(cls, path: str, env: RLOrchestrationEnv) -> "RLOrchestrationAgent":
        agent = cls(env=env)
        
        if HAS_STABLE_BASELINES and PPO is not None:
            try:
                agent._model = PPO.load(path, env=env)
                agent._is_trained = True
                agent.logger.info(f"Loaded model from {path}")
            except Exception as e:
                agent.logger.error(f"Failed to load model: {e}")
        
        return agent


__all__ = [
    'ComputeBackend',
    'OrchestrationAction',
    'OrchestrationWeights',
    'OrchestrationResult',
    'RLOrchestrationEnv',
    'RLOrchestrationAgent',
    'HAS_STABLE_BASELINES',
    'HAS_GYMNASIUM',
]
