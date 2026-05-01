"""
多智能体深度确定性策略梯度 (MADDPG) 算力编排引擎
================================================

本模块实现基于MADDPG算法的多智能体强化学习算力编排系统，
让经典算力节点与量子算力节点作为博弈对手进行对抗训练，
实现从"被动适应"到"主动预判"的跨越。

核心创新:
    1. MADDPG算法: 多智能体深度确定性策略梯度
    2. 对抗训练: 经典算力 vs 量子算力 作为博弈对手
    3. 事前预演: What-if分析，主动预判设备故障与电价峰值
    4. 集中式训练, 分布式执行 (CTDE)

架构:
    ┌──────────────────────────────────────────────────────────────────────┐
    │              MADDPG多智能体强化学习算力编排引擎                       │
    ├──────────────────────────────────────────────────────────────────────┤
    │                                                                       │
    │   环境 (Environment)                                                 │
    │   ┌──────────────────────────────────────────────────────────────┐ │
    │   │  状态空间 (State Space)                                       │ │
    │   │  ┌────────────────────────────────────────────────────────┐  │ │
    │   │  │  全局状态:                                              │  │ │
    │   │  │  • 工业元宇宙数据 (能耗、负载、设备状态)                │  │ │
    │   │  │  • EEE数据 (电价、碳排放、合规性)                        │  │ │
    │   │  │  • 硬件监控数据 (T1/T2、保真度、延迟)                   │  │ │
    │   │  │  • 预测数据 (设备故障概率、电价峰值预测)                 │  │ │
    │   │  │  • 任务队列状态                                          │  │ │
    │   │  └────────────────────────────────────────────────────────┘  │ │
    │   │                                                                  │ │
    │   │  动作空间 (Action Space)                                        │ │
    │   │  ┌────────────────────────────────────────────────────────┐  │ │
    │   │  │  每个智能体的动作:                                       │  │ │
    │   │  │  • 任务分配 (给哪个智能体)                               │  │ │
    │   │  │  • 资源分配 (CPU/GPU/量子比特)                          │  │ │
    │   │  │  • 执行优先级                                            │  │ │
    │   │  │  • 延迟执行决策                                          │  │ │
    │   │  └────────────────────────────────────────────────────────┘  │ │
    │   └──────────────────────────────────────────────────────────────┘ │
    │                                    │                                  │
    │                                    ▼                                  │
    │   智能体 (Agents)                                                     │
    │   ┌──────────────────────────────────────────────────────────────┐ │
    │   │                                                                  │ │
    │   │  智能体1: 经典算力节点 (Classical Compute Agent)              │ │
    │   │  ┌────────────────────────────────────────────────────────┐  │ │
    │   │  │  目标: 最大化经典资源利用率                              │  │ │
    │   │  │  动作: 分配任务到CPU/GPU                                 │  │ │
    │   │  │  观测: 自身状态 + 全局状态                               │  │ │
    │   │  │  奖励: 执行速度 + 资源利用率 - 能耗成本                 │  │ │
    │   │  └────────────────────────────────────────────────────────┘  │ │
    │   │                                                                  │ │
    │   │  智能体2: 量子算力节点 (Quantum Compute Agent)                │ │
    │   │  ┌────────────────────────────────────────────────────────┐  │ │
    │   │  │  目标: 最大化量子优势                                    │  │ │
    │   │  │  动作: 分配任务到量子协处理器                            │  │ │
    │   │  │  观测: 自身状态 + 全局状态                               │  │ │
    │   │  │  奖励: 量子加速比 - 通信开销 - 资源成本                 │  │ │
    │   │  └────────────────────────────────────────────────────────┘  │ │
    │   │                                                                  │ │
    │   │  智能体3: 编排协调器 (Orchestration Coordinator)              │ │
    │   │  ┌────────────────────────────────────────────────────────┐  │ │
    │   │  │  目标: 全局优化                                          │  │ │
    │   │  │  动作: 在经典和量子之间分配任务                          │  │ │
    │   │  │  观测: 完整全局状态                                      │  │ │
    │   │  │  奖励: 系统整体性能 - 全生命周期成本                     │  │ │
    │   │  └────────────────────────────────────────────────────────┘  │ │
    │   │                                                                  │ │
    │   └──────────────────────────────────────────────────────────────┘ │
    │                                    │                                  │
    │                                    ▼                                  │
    │   MADDPG训练框架 (Centralized Training, Decentralized Execution)    │
    │   ┌──────────────────────────────────────────────────────────────┐ │
    │   │                                                                  │ │
    │   │  集中式训练 (Centralized Training):                            │ │
    │   │  • Critic网络使用所有智能体的观测和动作                        │ │
    │   │  • 学习全局价值函数 Q(o₁, o₂, o₃, a₁, a₂, a₃)              │ │
    │   │  • 考虑智能体之间的相互作用                                    │ │
    │   │                                                                  │ │
    │   │  分布式执行 (Decentralized Execution):                         │ │
    │   │  • 每个智能体只使用自己的观测进行决策                          │ │
    │   │  • Actor网络只依赖局部观测 oᵢ                                 │ │
    │   │  • 不需要通信其他智能体的状态                                  │ │
    │   │                                                                  │ │
    │   │  对抗训练机制 (Adversarial Training):                          │ │
    │   │  • 经典和量子智能体竞争任务资源                                │ │
    │   │  • 每个智能体试图最大化自身效用                                │ │
    │   │  • 协调器智能体平衡全局优化                                   │ │
    │   │  • 形成动态博弈均衡                                            │ │
    │   │                                                                  │ │
    │   └──────────────────────────────────────────────────────────────┘ │
    │                                    │                                  │
    │                                    ▼                                  │
    │   事前预演引擎 (What-if Analysis Engine)                             │
    │   ┌──────────────────────────────────────────────────────────────┐ │
    │   │                                                                  │ │
    │   │  核心功能:                                                      │ │
    │   │  • 设备故障预判: 预测设备可能故障的时间点                      │ │
    │   │  • 电价峰值预判: 预测电价峰值出现的时间和持续时间             │ │
    │   │  • 负载波动预判: 预测未来负载变化趋势                         │ │
    │   │  • 决策预演: 在虚拟环境中测试不同决策的效果                   │ │
    │   │                                                                  │ │
    │   │  从"事后编排"到"事前预演":                                     │ │
    │   │  ┌──────────────────────────────────────────────────────────┐ │ │
    │   │  │  事后编排 (传统方法):                                      │ │ │
    │   │  │  • 问题发生后才调整                                        │ │ │
    │   │  │  • 响应式，被动                                             │ │ │
    │   │  │  • 可能已经造成损失                                        │ │ │
    │   │  │                                                            │ │ │
    │   │  │  事前预演 (新方法):                                        │ │ │
    │   │  │  • 预测问题可能发生                                        │ │ │
    │   │  │  • 主动调整，预防                                          │ │ │
    │   │  │  • 避免损失或最小化损失                                    │ │ │
    │   │  └──────────────────────────────────────────────────────────┘ │ │
    │   │                                                                  │ │
    │   └──────────────────────────────────────────────────────────────┘ │
    │                                                                       │
    └──────────────────────────────────────────────────────────────────────┘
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
import copy
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime, timedelta
import numpy as np
import warnings

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from stable_baselines3.common.env_util import make_vec_env
    HAS_STABLE_BASELINES = True
except ImportError:
    HAS_STABLE_BASELINES = False


class AgentType(Enum):
    CLASSICAL = "classical"
    QUANTUM = "quantum"
    ORCHESTRATOR = "orchestrator"


class TrainingPhase(Enum):
    EXPLORATION = "exploration"
    COMPETITION = "competition"
    COOPERATION = "cooperation"
    DEPLOYMENT = "deployment"


@dataclass
class AgentObservation:
    agent_id: str
    agent_type: AgentType
    timestamp: float
    
    local_state: np.ndarray
    global_state: Optional[np.ndarray] = None
    
    energy_data: Optional[Dict[str, Any]] = None
    load_data: Optional[Dict[str, Any]] = None
    equipment_status: Optional[Dict[str, Any]] = None
    
    predicted_failure_prob: float = 0.0
    predicted_price_peak_prob: float = 0.0
    
    queue_length: int = 0
    waiting_tasks: int = 0
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        local_dim = len(self.local_state) if self.local_state is not None else 0
        global_dim = len(self.global_state) if self.global_state is not None else 0
        
        vector = np.zeros(local_dim + global_dim + 8)
        
        if self.local_state is not None:
            vector[:local_dim] = self.local_state
        
        if self.global_state is not None:
            vector[local_dim:local_dim+global_dim] = self.global_state
        
        offset = local_dim + global_dim
        vector[offset] = self.predicted_failure_prob
        vector[offset+1] = self.predicted_price_peak_prob
        vector[offset+2] = min(self.queue_length / 100.0, 1.0)
        vector[offset+3] = min(self.waiting_tasks / 1000.0, 1.0)
        vector[offset+4] = self.energy_data.get("active_power", 0.0) / 10000.0 if self.energy_data else 0.0
        vector[offset+5] = self.load_data.get("cpu_utilization", 0.0) / 100.0 if self.load_data else 0.0
        vector[offset+6] = self.equipment_status.get("temperature", 25.0) / 100.0 if self.equipment_status else 0.25
        vector[offset+7] = 1.0 if self.timestamp else 0.0
        
        return vector


@dataclass
class AgentAction:
    agent_id: str
    agent_type: AgentType
    timestamp: float
    
    task_assignment: np.ndarray
    resource_allocation: Dict[str, float]
    execution_priority: float
    defer_decision: bool
    
    selected_backend: Optional[str] = None
    estimated_runtime: float = 0.0
    estimated_cost: float = 0.0
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        assignment_dim = len(self.task_assignment) if self.task_assignment is not None else 0
        
        vector = np.zeros(assignment_dim + 6)
        
        if self.task_assignment is not None:
            vector[:assignment_dim] = self.task_assignment
        
        offset = assignment_dim
        vector[offset] = self.resource_allocation.get("cpu", 0.0)
        vector[offset+1] = self.resource_allocation.get("gpu", 0.0)
        vector[offset+2] = self.resource_allocation.get("quantum", 0.0)
        vector[offset+3] = self.execution_priority
        vector[offset+4] = 1.0 if self.defer_decision else 0.0
        vector[offset+5] = min(self.estimated_runtime / 3600.0, 1.0)
        
        return vector


@dataclass
class AgentReward:
    agent_id: str
    agent_type: AgentType
    timestamp: float
    
    total_reward: float
    
    performance_reward: float
    cost_reward: float
    efficiency_reward: float
    prediction_reward: float
    
    collaboration_bonus: float
    competition_penalty: float
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __add__(self, other: 'AgentReward') -> 'AgentReward':
        return AgentReward(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            timestamp=time.time(),
            total_reward=self.total_reward + other.total_reward,
            performance_reward=self.performance_reward + other.performance_reward,
            cost_reward=self.cost_reward + other.cost_reward,
            efficiency_reward=self.efficiency_reward + other.efficiency_reward,
            prediction_reward=self.prediction_reward + other.prediction_reward,
            collaboration_bonus=self.collaboration_bonus + other.collaboration_bonus,
            competition_penalty=self.competition_penalty + other.competition_penalty,
        )


if HAS_TORCH:
    class ActorNetwork(nn.Module):
        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            hidden_dims: List[int] = [256, 128, 64],
            action_scale: float = 1.0,
        ):
            super().__init__()
            
            self.obs_dim = obs_dim
            self.action_dim = action_dim
            self.action_scale = action_scale
            
            layers = []
            prev_dim = obs_dim
            
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.LayerNorm(hidden_dim))
                prev_dim = hidden_dim
            
            self.shared_layers = nn.Sequential(*layers)
            
            self.mean_layer = nn.Linear(prev_dim, action_dim)
            self.log_std_layer = nn.Linear(prev_dim, action_dim)
            
            self._initialize_weights()
        
        def _initialize_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.constant_(m.bias, 0.0)
        
        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            x = self.shared_layers(obs)
            
            mean = torch.tanh(self.mean_layer(x)) * self.action_scale
            
            return mean
        
        def sample(self, obs: torch.Tensor, add_noise: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
            mean = self.forward(obs)
            
            if add_noise:
                noise = torch.randn_like(mean) * 0.1
                action = torch.clamp(mean + noise, -self.action_scale, self.action_scale)
            else:
                action = mean
            
            return action, mean
    
    
    class CriticNetwork(nn.Module):
        def __init__(
            self,
            global_obs_dim: int,
            num_agents: int,
            action_dim_per_agent: int,
            hidden_dims: List[int] = [512, 256, 128],
        ):
            super().__init__()
            
            self.global_obs_dim = global_obs_dim
            self.num_agents = num_agents
            self.action_dim_per_agent = action_dim_per_agent
            
            total_action_dim = num_agents * action_dim_per_agent
            input_dim = global_obs_dim + total_action_dim
            
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.LayerNorm(hidden_dim))
                prev_dim = hidden_dim
            
            self.shared_layers = nn.Sequential(*layers)
            
            self.q_value_layer = nn.Linear(prev_dim, 1)
            
            self._initialize_weights()
        
        def _initialize_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.constant_(m.bias, 0.0)
        
        def forward(
            self,
            global_obs: torch.Tensor,
            all_actions: torch.Tensor,
        ) -> torch.Tensor:
            x = torch.cat([global_obs, all_actions], dim=-1)
            x = self.shared_layers(x)
            q_value = self.q_value_layer(x)
            return q_value
    
    
    class MADDPGAgent:
        def __init__(
            self,
            agent_id: str,
            agent_type: AgentType,
            obs_dim: int,
            action_dim: int,
            global_obs_dim: int,
            num_agents: int,
            config: Optional[Dict[str, Any]] = None,
            logger: Optional[logging.Logger] = None,
        ):
            self.agent_id = agent_id
            self.agent_type = agent_type
            self.obs_dim = obs_dim
            self.action_dim = action_dim
            self.global_obs_dim = global_obs_dim
            self.num_agents = num_agents
            
            self.config = config or {}
            self.logger = logger or logging.getLogger(f"MADDPG.{agent_id}")
            
            self.lr_actor = self.config.get("lr_actor", 1e-4)
            self.lr_critic = self.config.get("lr_critic", 1e-3)
            self.gamma = self.config.get("gamma", 0.99)
            self.tau = self.config.get("tau", 0.005)
            self.batch_size = self.config.get("batch_size", 256)
            self.buffer_size = self.config.get("buffer_size", 100000)
            
            self.actor = ActorNetwork(obs_dim, action_dim)
            self.actor_target = ActorNetwork(obs_dim, action_dim)
            self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.lr_actor)
            
            self.critic = CriticNetwork(global_obs_dim, num_agents, action_dim)
            self.critic_target = CriticNetwork(global_obs_dim, num_agents, action_dim)
            self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.lr_critic)
            
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic_target.load_state_dict(self.critic.state_dict())
            
            self.replay_buffer = deque(maxlen=self.buffer_size)
            
            self.step_count = 0
            self.episode_count = 0
            self.training_stats = {
                "actor_loss": [],
                "critic_loss": [],
                "q_values": [],
                "rewards": [],
            }
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.actor.to(self.device)
            self.actor_target.to(self.device)
            self.critic.to(self.device)
            self.critic_target.to(self.device)
            
            self.logger.info(f"MADDPG Agent initialized: {agent_id} ({agent_type.value}) on {self.device}")
        
        def get_action(
            self,
            observation: AgentObservation,
            add_noise: bool = True,
        ) -> AgentAction:
            obs_tensor = torch.FloatTensor(observation.to_vector()).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action_tensor, mean_tensor = self.actor.sample(obs_tensor, add_noise=add_noise)
                action_array = action_tensor.cpu().numpy()[0]
                mean_array = mean_tensor.cpu().numpy()[0]
            
            task_assignment = action_array[:max(1, len(action_array) - 5)] if len(action_array) > 5 else np.array([0.5])
            
            resource_split = len(action_array) // 3 if len(action_array) >= 3 else 1
            cpu_alloc = float(np.clip(mean_array[0] if len(mean_array) > 0 else 0.5, 0, 1))
            gpu_alloc = float(np.clip(mean_array[1] if len(mean_array) > 1 else 0.3, 0, 1))
            quantum_alloc = float(np.clip(mean_array[2] if len(mean_array) > 2 else 0.2, 0, 1))
            
            total = cpu_alloc + gpu_alloc + quantum_alloc + 1e-6
            resource_allocation = {
                "cpu": cpu_alloc / total,
                "gpu": gpu_alloc / total,
                "quantum": quantum_alloc / total,
            }
            
            execution_priority = float(np.clip(mean_array[3] if len(mean_array) > 3 else 0.5, 0, 1))
            defer_decision = mean_array[4] > 0.5 if len(mean_array) > 4 else False
            
            if resource_allocation["quantum"] > 0.5:
                selected_backend = "quantum"
            elif resource_allocation["gpu"] > 0.3:
                selected_backend = "hybrid"
            else:
                selected_backend = "classical"
            
            return AgentAction(
                agent_id=self.agent_id,
                agent_type=self.agent_type,
                timestamp=time.time(),
                task_assignment=task_assignment,
                resource_allocation=resource_allocation,
                execution_priority=execution_priority,
                defer_decision=defer_decision,
                selected_backend=selected_backend,
                metadata={"raw_action": action_array.tolist(), "mean_action": mean_array.tolist()},
            )
        
        def store_transition(
            self,
            obs: AgentObservation,
            action: AgentAction,
            reward: AgentReward,
            next_obs: AgentObservation,
            global_obs: np.ndarray,
            all_actions: np.ndarray,
            next_global_obs: np.ndarray,
            next_all_actions: np.ndarray,
            done: bool = False,
        ):
            transition = {
                "obs": obs.to_vector(),
                "action": action.to_vector(),
                "reward": reward.total_reward,
                "next_obs": next_obs.to_vector(),
                "global_obs": global_obs,
                "all_actions": all_actions,
                "next_global_obs": next_global_obs,
                "next_all_actions": next_all_actions,
                "done": float(done),
            }
            self.replay_buffer.append(transition)
        
        def train_step(self, all_agents: List['MADDPGAgent']) -> Dict[str, float]:
            if len(self.replay_buffer) < self.batch_size:
                return {"actor_loss": 0.0, "critic_loss": 0.0}
            
            indices = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
            batch = [self.replay_buffer[i] for i in indices]
            
            obs_batch = torch.FloatTensor(np.array([t["obs"] for t in batch])).to(self.device)
            action_batch = torch.FloatTensor(np.array([t["action"] for t in batch])).to(self.device)
            reward_batch = torch.FloatTensor(np.array([t["reward"] for t in batch])).unsqueeze(1).to(self.device)
            next_obs_batch = torch.FloatTensor(np.array([t["next_obs"] for t in batch])).to(self.device)
            global_obs_batch = torch.FloatTensor(np.array([t["global_obs"] for t in batch])).to(self.device)
            all_actions_batch = torch.FloatTensor(np.array([t["all_actions"] for t in batch])).to(self.device)
            next_global_obs_batch = torch.FloatTensor(np.array([t["next_global_obs"] for t in batch])).to(self.device)
            next_all_actions_batch = torch.FloatTensor(np.array([t["next_all_actions"] for t in batch])).to(self.device)
            done_batch = torch.FloatTensor(np.array([t["done"] for t in batch])).unsqueeze(1).to(self.device)
            
            with torch.no_grad():
                next_all_target_actions = []
                for i, agent in enumerate(all_agents):
                    if i < len(next_obs_batch.shape):
                        next_actions_i = agent.actor_target(next_obs_batch)
                    else:
                        next_actions_i = torch.zeros_like(action_batch)
                    next_all_target_actions.append(next_actions_i)
                
                next_all_target_actions_tensor = torch.cat(next_all_target_actions, dim=-1)
                
                target_q_values = self.critic_target(
                    next_global_obs_batch,
                    next_all_target_actions_tensor,
                )
                
                target_q = reward_batch + (1 - done_batch) * self.gamma * target_q_values
            
            current_q = self.critic(global_obs_batch, all_actions_batch)
            critic_loss = F.mse_loss(current_q, target_q)
            
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()
            
            predicted_actions = self.actor(obs_batch)
            
            all_predicted_actions_list = []
            for i, agent in enumerate(all_agents):
                if agent.agent_id == self.agent_id:
                    all_predicted_actions_list.append(predicted_actions)
                else:
                    if i < len(all_actions_batch.shape):
                        all_predicted_actions_list.append(all_actions_batch[:, i*action_batch.shape[1]:(i+1)*action_batch.shape[1]])
                    else:
                        all_predicted_actions_list.append(torch.zeros_like(action_batch))
            
            all_predicted_actions = torch.cat(all_predicted_actions_list, dim=-1)
            
            actor_loss = -self.critic(global_obs_batch, all_predicted_actions).mean()
            
            regularization = 0.001 * (predicted_actions ** 2).mean()
            actor_loss = actor_loss + regularization
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()
            
            self._update_target_networks()
            
            self.step_count += 1
            
            stats = {
                "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "mean_q_value": current_q.mean().item(),
            }
            
            self.training_stats["actor_loss"].append(stats["actor_loss"])
            self.training_stats["critic_loss"].append(stats["critic_loss"])
            self.training_stats["q_values"].append(stats["mean_q_value"])
            
            return stats
        
        def _update_target_networks(self):
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        def get_statistics(self) -> Dict[str, Any]:
            recent_actor_loss = np.mean(self.training_stats["actor_loss"][-100:]) if self.training_stats["actor_loss"] else 0
            recent_critic_loss = np.mean(self.training_stats["critic_loss"][-100:]) if self.training_stats["critic_loss"] else 0
            recent_q = np.mean(self.training_stats["q_values"][-100:]) if self.training_stats["q_values"] else 0
            
            return {
                "agent_id": self.agent_id,
                "agent_type": self.agent_type.value,
                "step_count": self.step_count,
                "episode_count": self.episode_count,
                "buffer_size": len(self.replay_buffer),
                "recent_actor_loss": recent_actor_loss,
                "recent_critic_loss": recent_critic_loss,
                "recent_q_value": recent_q,
                "device": str(self.device),
            }
        
        def save(self, path: str):
            torch.save({
                "actor_state_dict": self.actor.state_dict(),
                "actor_target_state_dict": self.actor_target.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "critic_target_state_dict": self.critic_target.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
                "config": self.config,
                "step_count": self.step_count,
                "episode_count": self.episode_count,
            }, path)
            self.logger.info(f"Agent saved to: {path}")
        
        def load(self, path: str):
            checkpoint = torch.load(path, map_location=self.device)
            
            self.actor.load_state_dict(checkpoint["actor_state_dict"])
            self.actor_target.load_state_dict(checkpoint["actor_target_state_dict"])
            self.critic.load_state_dict(checkpoint["critic_state_dict"])
            self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
            
            self.config = checkpoint.get("config", self.config)
            self.step_count = checkpoint.get("step_count", 0)
            self.episode_count = checkpoint.get("episode_count", 0)
            
            self.logger.info(f"Agent loaded from: {path}")


@dataclass
class WhatIfScenario:
    scenario_id: str
    scenario_name: str
    description: str
    
    timestamp: float
    duration_minutes: float
    
    modified_parameters: Dict[str, Any]
    expected_outcome: Optional[Dict[str, Any]] = None
    actual_outcome: Optional[Dict[str, Any]] = None
    
    risk_assessment: str = "unknown"
    recommendation: str = ""
    
    metadata: Dict[str, Any] = field(default_factory=dict)


class WhatIfAnalyzer:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or {}
        self.logger = logger or logging.getLogger("WhatIfAnalyzer")
        
        self.prediction_horizon_minutes = self.config.get("prediction_horizon_minutes", 60)
        
        self._scenario_history: deque = deque(maxlen=1000)
        self._prediction_models: Dict[str, Any] = {}
        
        self._failure_prediction_model = self._build_failure_prediction_model()
        self._price_peak_prediction_model = self._build_price_peak_prediction_model()
        self._load_prediction_model = self._build_load_prediction_model()
        
        self.logger.info("What-If Analyzer initialized")
    
    def _build_failure_prediction_model(self) -> Dict[str, Any]:
        return {
            "temperature_threshold": 65.0,
            "vibration_threshold": 2.5,
            "cpu_util_threshold": 95.0,
            "warning_count_threshold": 10,
            "operating_hours_warning": 5000,
        }
    
    def _build_price_peak_prediction_model(self) -> Dict[str, Any]:
        return {
            "peak_windows": [
                {"start_hour": 8, "end_hour": 12, "probability": 0.9},
                {"start_hour": 18, "end_hour": 22, "probability": 0.95},
            ],
            "weekday_factor": 1.0,
            "weekend_factor": 0.4,
            "price_multiplier": 2.0,
        }
    
    def _build_load_prediction_model(self) -> Dict[str, Any]:
        return {
            "work_hour_factor": 1.5,
            "night_factor": 0.3,
            "weekend_factor": 0.5,
            "trend_smoothing": 0.9,
        }
    
    def predict_equipment_failure(
        self,
        equipment_status: Dict[str, Any],
        energy_data: Optional[Dict[str, Any]] = None,
        load_data: Optional[Dict[str, Any]] = None,
        horizon_minutes: Optional[int] = None,
    ) -> Dict[str, Any]:
        if horizon_minutes is None:
            horizon_minutes = self.prediction_horizon_minutes
        
        temp = equipment_status.get("temperature", 25.0)
        vib = equipment_status.get("vibration", 0.0)
        warnings = equipment_status.get("warning_count", 0)
        operating_hours = equipment_status.get("operating_hours", 0)
        
        failure_prob = 0.0
        risk_factors = []
        
        if temp > self._failure_prediction_model["temperature_threshold"]:
            temp_factor = (temp - self._failure_prediction_model["temperature_threshold"]) * 0.02
            failure_prob += temp_factor
            risk_factors.append(f"温度过高: {temp:.1f}°C (贡献: {temp_factor:.3f})")
        
        if vib > self._failure_prediction_model["vibration_threshold"]:
            vib_factor = (vib - self._failure_prediction_model["vibration_threshold"]) * 0.1
            failure_prob += vib_factor
            risk_factors.append(f"振动异常: {vib:.2f} (贡献: {vib_factor:.3f})")
        
        if warnings > self._failure_prediction_model["warning_count_threshold"]:
            warn_factor = (warnings - self._failure_prediction_model["warning_count_threshold"]) * 0.02
            failure_prob += warn_factor
            risk_factors.append(f"警告次数过多: {warnings} (贡献: {warn_factor:.3f})")
        
        if operating_hours > self._failure_prediction_model["operating_hours_warning"]:
            age_factor = (operating_hours - self._failure_prediction_model["operating_hours_warning"]) / 100000.0
            failure_prob += min(age_factor, 0.1)
            risk_factors.append(f"设备老化: {operating_hours:.0f}小时 (贡献: {min(age_factor, 0.1):.3f})")
        
        if load_data:
            cpu_util = load_data.get("cpu_utilization", 0)
            if cpu_util > self._failure_prediction_model["cpu_util_threshold"]:
                cpu_factor = (cpu_util - self._failure_prediction_model["cpu_util_threshold"]) * 0.005
                failure_prob += cpu_factor
                risk_factors.append(f"CPU过载: {cpu_util:.1f}% (贡献: {cpu_factor:.3f})")
        
        if energy_data:
            power_factor = energy_data.get("power_factor", 1.0)
            if power_factor < 0.8:
                pf_factor = (0.8 - power_factor) * 0.1
                failure_prob += pf_factor
                risk_factors.append(f"功率因数过低: {power_factor:.2f} (贡献: {pf_factor:.3f})")
        
        failure_prob = min(1.0, failure_prob)
        
        if failure_prob > 0.5:
            risk_level = "critical"
            estimated_time_hours = max(0.1, (0.8 - failure_prob) * 24)
        elif failure_prob > 0.2:
            risk_level = "high"
            estimated_time_hours = max(1, (0.5 - failure_prob) * 72)
        elif failure_prob > 0.05:
            risk_level = "medium"
            estimated_time_hours = max(24, (0.2 - failure_prob) * 168)
        else:
            risk_level = "low"
            estimated_time_hours = 168
        
        recommendations = []
        if risk_level in ["critical", "high"]:
            recommendations.append("建议立即启动设备检查流程")
            recommendations.append("考虑将任务迁移到备用设备")
        elif risk_level == "medium":
            recommendations.append("建议增加监控频率")
            recommendations.append("计划近期维护")
        else:
            recommendations.append("设备运行正常，继续监控")
        
        if temp > 50:
            recommendations.append(f"检查冷却系统 (当前温度: {temp:.1f}°C)")
        if vib > 1.0:
            recommendations.append(f"检查机械部件 (当前振动: {vib:.2f})")
        
        return {
            "failure_probability": failure_prob,
            "risk_level": risk_level,
            "estimated_failure_time_hours": estimated_time_hours,
            "risk_factors": risk_factors,
            "recommendations": recommendations,
            "horizon_minutes": horizon_minutes,
            "timestamp": time.time(),
        }
    
    def predict_price_peak(
        self,
        current_time: Optional[datetime] = None,
        horizon_minutes: Optional[int] = None,
    ) -> Dict[str, Any]:
        if current_time is None:
            current_time = datetime.now()
        
        if horizon_minutes is None:
            horizon_minutes = self.prediction_horizon_minutes
        
        current_hour = current_time.hour
        current_minute = current_time.minute
        is_weekday = current_time.weekday() < 5
        
        upcoming_peaks = []
        active_peak = None
        
        for window in self._price_peak_prediction_model["peak_windows"]:
            start_hour = window["start_hour"]
            end_hour = window["end_hour"]
            base_prob = window["probability"]
            
            if not is_weekday:
                base_prob *= self._price_peak_prediction_model["weekend_factor"]
            
            if start_hour <= current_hour < end_hour:
                minutes_remaining = (end_hour - current_hour) * 60 - current_minute
                active_peak = {
                    "start_hour": start_hour,
                    "end_hour": end_hour,
                    "is_active": True,
                    "minutes_remaining": minutes_remaining,
                    "probability": base_prob,
                    "expected_price_multiplier": self._price_peak_prediction_model["price_multiplier"],
                }
            else:
                if current_hour < start_hour:
                    minutes_to_start = (start_hour - current_hour) * 60 - current_minute
                else:
                    minutes_to_start = (24 - current_hour + start_hour) * 60 - current_minute
                
                if minutes_to_start <= horizon_minutes:
                    upcoming_peaks.append({
                        "start_hour": start_hour,
                        "end_hour": end_hour,
                        "is_active": False,
                        "minutes_to_start": minutes_to_start,
                        "probability": base_prob,
                        "expected_price_multiplier": self._price_peak_prediction_model["price_multiplier"],
                    })
        
        recommendation = self._generate_price_recommendation(active_peak, upcoming_peaks)
        
        return {
            "current_time": current_time.isoformat(),
            "current_hour": current_hour,
            "is_weekday": is_weekday,
            "horizon_minutes": horizon_minutes,
            "active_peak": active_peak,
            "upcoming_peaks": upcoming_peaks,
            "has_upcoming_peak": len(upcoming_peaks) > 0 or active_peak is not None,
            "recommendation": recommendation,
            "timestamp": time.time(),
        }
    
    def _generate_price_recommendation(
        self,
        active_peak: Optional[Dict],
        upcoming_peaks: List[Dict],
    ) -> str:
        if active_peak:
            return (
                f"当前处于电价峰值时段，预计还将持续 {active_peak['minutes_remaining']} 分钟。"
                f"建议延迟非紧急任务至谷时段执行，或使用更节能的执行方式。"
            )
        
        if upcoming_peaks:
            next_peak = upcoming_peaks[0]
            if next_peak["minutes_to_start"] < 30:
                return (
                    f"电价峰值即将来临（{next_peak['minutes_to_start']}分钟后开始）。"
                    f"建议尽快完成当前任务，或延迟至谷时段执行。"
                )
            else:
                return (
                    f"电价峰值预计在 {next_peak['minutes_to_start']} 分钟后到来。"
                    f"当前电价相对较低，适合执行计算密集型任务。"
                )
        
        return "当前及近期无电价峰值，适合执行计算任务。"
    
    def create_what_if_scenario(
        self,
        scenario_name: str,
        description: str,
        modified_parameters: Dict[str, Any],
        duration_minutes: float = 60.0,
    ) -> WhatIfScenario:
        scenario = WhatIfScenario(
            scenario_id=f"scenario_{int(time.time())}_{np.random.randint(1000)}",
            scenario_name=scenario_name,
            description=description,
            timestamp=time.time(),
            duration_minutes=duration_minutes,
            modified_parameters=modified_parameters,
        )
        
        self._scenario_history.append(scenario)
        self.logger.info(f"Created what-if scenario: {scenario_name}")
        
        return scenario
    
    def run_scenario_simulation(
        self,
        scenario: WhatIfScenario,
        baseline_obs: AgentObservation,
        agents: List[Any],
    ) -> Dict[str, Any]:
        self.logger.info(f"Running simulation for scenario: {scenario.scenario_name}")
        
        simulated_obs = copy.deepcopy(baseline_obs)
        
        modifications = scenario.modified_parameters
        
        if "equipment_failure_prob" in modifications:
            simulated_obs.predicted_failure_prob = modifications["equipment_failure_prob"]
        
        if "price_peak_prob" in modifications:
            simulated_obs.predicted_price_peak_prob = modifications["price_peak_prob"]
        
        if "queue_length" in modifications:
            simulated_obs.queue_length = modifications["queue_length"]
        
        if "energy_data" in modifications and simulated_obs.energy_data:
            simulated_obs.energy_data.update(modifications["energy_data"])
        
        if "load_data" in modifications and simulated_obs.load_data:
            simulated_obs.load_data.update(modifications["load_data"])
        
        simulation_results = {
            "scenario_id": scenario.scenario_id,
            "scenario_name": scenario.scenario_name,
            "baseline_obs": {
                "failure_prob": baseline_obs.predicted_failure_prob,
                "price_peak_prob": baseline_obs.predicted_price_peak_prob,
                "queue_length": baseline_obs.queue_length,
            },
            "modified_obs": {
                "failure_prob": simulated_obs.predicted_failure_prob,
                "price_peak_prob": simulated_obs.predicted_price_peak_prob,
                "queue_length": simulated_obs.queue_length,
            },
            "agent_actions": [],
            "estimated_impact": {},
        }
        
        for agent in agents:
            if hasattr(agent, 'get_action'):
                action = agent.get_action(simulated_obs, add_noise=False)
                simulation_results["agent_actions"].append({
                    "agent_id": agent.agent_id,
                    "agent_type": agent.agent_type.value,
                    "selected_backend": action.selected_backend,
                    "resource_allocation": action.resource_allocation,
                    "defer_decision": action.defer_decision,
                })
        
        failure_prob_change = simulated_obs.predicted_failure_prob - baseline_obs.predicted_failure_prob
        price_peak_change = simulated_obs.predicted_price_peak_prob - baseline_obs.predicted_price_peak_prob
        queue_change = simulated_obs.queue_length - baseline_obs.queue_length
        
        impact_score = 0.0
        risk_factors = []
        
        if failure_prob_change > 0.1:
            impact_score += 0.5
            risk_factors.append(f"设备故障风险显著增加 (+{failure_prob_change:.2f})")
        elif failure_prob_change > 0:
            impact_score += 0.2
            risk_factors.append(f"设备故障风险略有增加 (+{failure_prob_change:.2f})")
        
        if price_peak_change > 0.3:
            impact_score += 0.4
            risk_factors.append(f"电价峰值概率显著增加 (+{price_peak_change:.2f})")
        elif price_peak_change > 0:
            impact_score += 0.15
            risk_factors.append(f"电价峰值概率略有增加 (+{price_peak_change:.2f})")
        
        if queue_change > 50:
            impact_score += 0.3
            risk_factors.append(f"任务队列显著增加 (+{queue_change})")
        
        if impact_score > 0.7:
            risk_assessment = "critical"
            recommendation = "强烈建议调整策略，避免在此场景下执行重要任务"
        elif impact_score > 0.4:
            risk_assessment = "high"
            recommendation = "建议调整策略，考虑延迟或分散任务"
        elif impact_score > 0.2:
            risk_assessment = "medium"
            recommendation = "建议监控执行情况，准备备选方案"
        else:
            risk_assessment = "low"
            recommendation = "风险较低，可以按计划执行"
        
        simulation_results["estimated_impact"] = {
            "impact_score": impact_score,
            "risk_assessment": risk_assessment,
            "risk_factors": risk_factors,
            "recommendation": recommendation,
        }
        
        scenario.actual_outcome = simulation_results
        scenario.risk_assessment = risk_assessment
        scenario.recommendation = recommendation
        
        return simulation_results
    
    def get_scenario_history(self, limit: int = 100) -> List[WhatIfScenario]:
        return list(self._scenario_history)[-limit:]
    
    def get_statistics(self) -> Dict[str, Any]:
        scenarios = list(self._scenario_history)
        
        if not scenarios:
            return {"total_scenarios": 0}
        
        risk_counts = {
            "critical": sum(1 for s in scenarios if s.risk_assessment == "critical"),
            "high": sum(1 for s in scenarios if s.risk_assessment == "high"),
            "medium": sum(1 for s in scenarios if s.risk_assessment == "medium"),
            "low": sum(1 for s in scenarios if s.risk_assessment == "low"),
            "unknown": sum(1 for s in scenarios if s.risk_assessment == "unknown"),
        }
        
        return {
            "total_scenarios": len(scenarios),
            "risk_distribution": risk_counts,
            "prediction_horizon_minutes": self.prediction_horizon_minutes,
        }


class MADDPGOrchestrationEngine:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or {}
        self.logger = logger or logging.getLogger("MADDPGOrchestration")
        
        self.num_agents = self.config.get("num_agents", 3)
        self.obs_dim_per_agent = self.config.get("obs_dim_per_agent", 64)
        self.action_dim_per_agent = self.config.get("action_dim_per_agent", 16)
        self.global_obs_dim = self.config.get("global_obs_dim", 128)
        
        self.training_phase = TrainingPhase.EXPLORATION
        self.episode_count = 0
        self.step_count = 0
        
        self.agents: List[MADDPGAgent] = []
        
        if HAS_TORCH:
            self._initialize_agents()
        else:
            self.logger.warning("PyTorch not available. Using fallback mode.")
        
        self.what_if_analyzer = WhatIfAnalyzer(self.config.get("what_if", {}), self.logger)
        
        self._global_obs_buffer: deque = deque(maxlen=1000)
        self._reward_history: deque = deque(maxlen=1000)
        
        self.logger.info("MADDPG Orchestration Engine initialized")
    
    def _initialize_agents(self):
        agent_configs = [
            ("classical_agent", AgentType.CLASSICAL),
            ("quantum_agent", AgentType.QUANTUM),
            ("orchestrator_agent", AgentType.ORCHESTRATOR),
        ]
        
        for agent_id, agent_type in agent_configs[:self.num_agents]:
            agent = MADDPGAgent(
                agent_id=agent_id,
                agent_type=agent_type,
                obs_dim=self.obs_dim_per_agent,
                action_dim=self.action_dim_per_agent,
                global_obs_dim=self.global_obs_dim,
                num_agents=self.num_agents,
                config=self.config.get("agent_config", {}),
                logger=self.logger,
            )
            self.agents.append(agent)
        
        self.logger.info(f"Initialized {len(self.agents)} MADDPG agents")
    
    def set_training_phase(self, phase: TrainingPhase):
        self.training_phase = phase
        self.logger.info(f"Training phase set to: {phase.value}")
    
    def get_global_observation(
        self,
        all_agent_obs: List[AgentObservation],
        metaverse_data: Optional[Dict[str, Any]] = None,
        eee_data: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        global_vec = np.zeros(self.global_obs_dim)
        
        offset = 0
        for obs in all_agent_obs:
            obs_vec = obs.to_vector()
            vec_len = min(len(obs_vec), self.obs_dim_per_agent)
            if offset + vec_len <= self.global_obs_dim:
                global_vec[offset:offset+vec_len] = obs_vec[:vec_len]
            offset += self.obs_dim_per_agent
        
        if metaverse_data and offset + 16 <= self.global_obs_dim:
            metaverse_vec = np.zeros(16)
            
            energy = metaverse_data.get("energy_data", {})
            metaverse_vec[0] = energy.get("active_power", 0) / 10000.0
            metaverse_vec[1] = energy.get("power_factor", 1.0)
            metaverse_vec[2] = energy.get("energy_consumed_kwh", 0) / 100.0
            
            load = metaverse_data.get("load_data", {})
            metaverse_vec[3] = load.get("cpu_utilization", 0) / 100.0
            metaverse_vec[4] = load.get("memory_utilization", 0) / 100.0
            metaverse_vec[5] = load.get("queue_length", 0) / 100.0
            
            status = metaverse_data.get("status_data", {})
            metaverse_vec[6] = status.get("temperature", 25.0) / 100.0
            metaverse_vec[7] = status.get("vibration", 0.0) / 10.0
            
            predictions = metaverse_data.get("predictions", {})
            metaverse_vec[8] = predictions.get("failure_probability", 0.0)
            metaverse_vec[9] = predictions.get("price_peak_probability", 0.0)
            
            global_vec[offset:offset+16] = metaverse_vec
            offset += 16
        
        if eee_data and offset + 8 <= self.global_obs_dim:
            eee_vec = np.zeros(8)
            
            eee_vec[0] = eee_data.get("electricity_price", 0.5) / 1.0
            eee_vec[1] = eee_data.get("carbon_intensity", 480) / 1000.0
            eee_vec[2] = eee_data.get("data_sensitivity", 0.5)
            eee_vec[3] = 1.0 if eee_data.get("is_peak_hour", False) else 0.0
            
            global_vec[offset:offset+8] = eee_vec
            offset += 8
        
        self._global_obs_buffer.append(global_vec)
        
        return global_vec
    
    def compute_reward(
        self,
        agent_id: str,
        agent_type: AgentType,
        obs: AgentObservation,
        action: AgentAction,
        all_actions: List[AgentAction],
        global_obs: np.ndarray,
        execution_result: Optional[Dict[str, Any]] = None,
    ) -> AgentReward:
        performance_reward = 0.0
        cost_reward = 0.0
        efficiency_reward = 0.0
        prediction_reward = 0.0
        collaboration_bonus = 0.0
        competition_penalty = 0.0
        
        if execution_result:
            speedup = execution_result.get("speedup", 1.0)
            if speedup > 1.0:
                performance_reward = np.log(speedup) * 0.5
            
            actual_time = execution_result.get("actual_runtime", 0)
            estimated_time = action.estimated_runtime
            if actual_time > 0 and estimated_time > 0:
                time_accuracy = 1.0 - abs(actual_time - estimated_time) / max(actual_time, estimated_time)
                performance_reward += time_accuracy * 0.3
        
        if obs.queue_length < 10:
            efficiency_reward += 0.2
        elif obs.queue_length > 50:
            efficiency_reward -= 0.3
        
        if action.defer_decision:
            if obs.predicted_price_peak_prob > 0.5:
                cost_reward += 0.3
            else:
                cost_reward -= 0.1
        
        if action.selected_backend:
            if obs.predicted_failure_prob > 0.2:
                if action.selected_backend != "quantum":
                    cost_reward += 0.2
                else:
                    cost_reward -= 0.2
        
        all_backends = [a.selected_backend for a in all_actions]
        if len(set(all_backends)) == len(all_backends):
            collaboration_bonus += 0.2
        
        quantum_actions = [a for a in all_actions if a.selected_backend == "quantum"]
        if len(quantum_actions) > 1 and obs.queue_length < 20:
            competition_penalty -= 0.1
        
        total_reward = (
            performance_reward 
            + cost_reward 
            + efficiency_reward 
            + prediction_reward
            + collaboration_bonus 
            + competition_penalty
        )
        
        reward = AgentReward(
            agent_id=agent_id,
            agent_type=agent_type,
            timestamp=time.time(),
            total_reward=total_reward,
            performance_reward=performance_reward,
            cost_reward=cost_reward,
            efficiency_reward=efficiency_reward,
            prediction_reward=prediction_reward,
            collaboration_bonus=collaboration_bonus,
            competition_penalty=competition_penalty,
        )
        
        self._reward_history.append({
            "agent_id": agent_id,
            "total_reward": total_reward,
            "timestamp": time.time(),
        })
        
        return reward
    
    def orchestrate(
        self,
        all_agent_obs: List[AgentObservation],
        metaverse_data: Optional[Dict[str, Any]] = None,
        eee_data: Optional[Dict[str, Any]] = None,
        add_noise: bool = True,
    ) -> Tuple[List[AgentAction], np.ndarray]:
        if not HAS_TORCH or not self.agents:
            return self._heuristic_orchestration(all_agent_obs, metaverse_data, eee_data)
        
        global_obs = self.get_global_observation(all_agent_obs, metaverse_data, eee_data)
        
        all_actions = []
        for i, agent in enumerate(self.agents):
            if i < len(all_agent_obs):
                obs = all_agent_obs[i]
            else:
                obs = all_agent_obs[0] if all_agent_obs else AgentObservation(
                    agent_id="dummy",
                    agent_type=AgentType.ORCHESTRATOR,
                    timestamp=time.time(),
                    local_state=np.zeros(self.obs_dim_per_agent),
                )
            
            action = agent.get_action(obs, add_noise=add_noise)
            all_actions.append(action)
        
        return all_actions, global_obs
    
    def _heuristic_orchestration(
        self,
        all_agent_obs: List[AgentObservation],
        metaverse_data: Optional[Dict[str, Any]] = None,
        eee_data: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[AgentAction], np.ndarray]:
        self.logger.debug("Using heuristic orchestration (PyTorch not available)")
        
        all_actions = []
        global_obs = np.zeros(self.global_obs_dim)
        
        is_peak_hour = eee_data.get("is_peak_hour", False) if eee_data else False
        failure_prob = 0.0
        price_peak_prob = 0.0
        
        if metaverse_data:
            predictions = metaverse_data.get("predictions", {})
            failure_prob = predictions.get("failure_probability", 0.0)
            price_peak_prob = predictions.get("price_peak_probability", 0.0)
        
        for i, obs in enumerate(all_agent_obs):
            if i == 0:
                agent_type = AgentType.CLASSICAL
                resource_allocation = {"cpu": 0.7, "gpu": 0.2, "quantum": 0.1}
                selected_backend = "classical"
            elif i == 1:
                agent_type = AgentType.QUANTUM
                resource_allocation = {"cpu": 0.1, "gpu": 0.2, "quantum": 0.7}
                selected_backend = "quantum"
            else:
                agent_type = AgentType.ORCHESTRATOR
                resource_allocation = {"cpu": 0.4, "gpu": 0.3, "quantum": 0.3}
                selected_backend = "hybrid"
            
            defer_decision = False
            if is_peak_hour or price_peak_prob > 0.5:
                if obs.queue_length < 10:
                    defer_decision = True
                    resource_allocation = {"cpu": 0.0, "gpu": 0.0, "quantum": 0.0}
            
            if failure_prob > 0.3:
                if selected_backend == "quantum":
                    selected_backend = "classical"
                    resource_allocation = {"cpu": 0.8, "gpu": 0.2, "quantum": 0.0}
            
            action = AgentAction(
                agent_id=f"heuristic_{i}",
                agent_type=agent_type,
                timestamp=time.time(),
                task_assignment=np.array([0.5, 0.5]),
                resource_allocation=resource_allocation,
                execution_priority=0.5,
                defer_decision=defer_decision,
                selected_backend=selected_backend,
            )
            all_actions.append(action)
        
        return all_actions, global_obs
    
    def train_step(
        self,
        all_obs: List[AgentObservation],
        all_actions: List[AgentAction],
        all_rewards: List[AgentReward],
        all_next_obs: List[AgentObservation],
        global_obs: np.ndarray,
        next_global_obs: np.ndarray,
        done: bool = False,
    ) -> Dict[str, Any]:
        if not HAS_TORCH or not self.agents:
            return {"status": "no_training", "reason": "PyTorch not available or no agents"}
        
        all_actions_array = np.concatenate([a.to_vector() for a in all_actions])
        next_all_actions_array = all_actions_array.copy()
        
        for i, agent in enumerate(self.agents):
            if i < len(all_obs) and i < len(all_actions) and i < len(all_rewards) and i < len(all_next_obs):
                agent.store_transition(
                    obs=all_obs[i],
                    action=all_actions[i],
                    reward=all_rewards[i],
                    next_obs=all_next_obs[i],
                    global_obs=global_obs,
                    all_actions=all_actions_array,
                    next_global_obs=next_global_obs,
                    next_all_actions=next_all_actions_array,
                    done=done,
                )
        
        training_stats = {}
        for agent in self.agents:
            stats = agent.train_step(self.agents)
            training_stats[agent.agent_id] = stats
        
        self.step_count += 1
        if done:
            for agent in self.agents:
                agent.episode_count += 1
            self.episode_count += 1
        
        return {
            "step_count": self.step_count,
            "episode_count": self.episode_count,
            "training_phase": self.training_phase.value,
            "agent_stats": training_stats,
        }
    
    def predict_equipment_failure(
        self,
        equipment_status: Dict[str, Any],
        energy_data: Optional[Dict[str, Any]] = None,
        load_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.what_if_analyzer.predict_equipment_failure(
            equipment_status=equipment_status,
            energy_data=energy_data,
            load_data=load_data,
        )
    
    def predict_price_peak(
        self,
        current_time: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        return self.what_if_analyzer.predict_price_peak(current_time=current_time)
    
    def create_and_run_scenario(
        self,
        scenario_name: str,
        description: str,
        modified_parameters: Dict[str, Any],
        baseline_obs: AgentObservation,
    ) -> Dict[str, Any]:
        scenario = self.what_if_analyzer.create_what_if_scenario(
            scenario_name=scenario_name,
            description=description,
            modified_parameters=modified_parameters,
        )
        
        result = self.what_if_analyzer.run_scenario_simulation(
            scenario=scenario,
            baseline_obs=baseline_obs,
            agents=self.agents,
        )
        
        return result
    
    def get_statistics(self) -> Dict[str, Any]:
        agent_stats = {}
        for agent in self.agents:
            if hasattr(agent, 'get_statistics'):
                agent_stats[agent.agent_id] = agent.get_statistics()
        
        recent_rewards = list(self._reward_history)[-100:]
        avg_reward = np.mean([r["total_reward"] for r in recent_rewards]) if recent_rewards else 0
        
        return {
            "step_count": self.step_count,
            "episode_count": self.episode_count,
            "training_phase": self.training_phase.value,
            "num_agents": len(self.agents),
            "has_torch": HAS_TORCH,
            "agent_statistics": agent_stats,
            "recent_avg_reward": avg_reward,
            "what_if_statistics": self.what_if_analyzer.get_statistics(),
        }


HAS_MADDPG = HAS_TORCH

__all__ = [
    'AgentType',
    'TrainingPhase',
    'AgentObservation',
    'AgentAction',
    'AgentReward',
    'WhatIfScenario',
    'MADDPGAgent',
    'WhatIfAnalyzer',
    'MADDPGOrchestrationEngine',
    'HAS_TORCH',
    'HAS_MADDPG',
]
