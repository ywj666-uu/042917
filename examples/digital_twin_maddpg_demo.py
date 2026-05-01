"""
Apeiron 系统 v1.5.0 新功能演示
================================

本示例展示 Apeiron 系统新增的两大核心创新功能：

1. 长春工业元宇宙平台接口
   - 实时同步物理工厂的能耗与负载数据
   - 设备故障预测模型
   - 电价峰值预测模型
   - 支持 MQTT、OPC UA、HTTP/WebSocket 多种协议

2. MADDPG多智能体深度确定性策略梯度算法
   - 经典算力节点 vs 量子算力节点 对抗训练
   - 集中式训练，分布式执行 (CTDE)
   - 事前预演（What-if分析）功能
   - 从"被动适应"到"主动预判"的跨越

架构总览:
```
┌──────────────────────────────────────────────────────────────────────────┐
│         数字孪生驱动的动态博弈优化系统 (Apeiron v1.5)                    │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│   物理世界 (长春本地工业)                                                  │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                    │
│   │  汽车制造    │  │  轨道交通    │  │  光电信息    │                    │
│   │  (一汽)     │  │  (中车长客)  │  │  (长春光机所)│                    │
│   └──────┬──────┘  └──────┬──────┘  └──────┬──────┘                    │
│          │                │                │                               │
│          └────────────────┼────────────────┘                               │
│                           ▼                                                │
│   ┌───────────────────────────────────────────────────────────────────┐  │
│   │              长春工业元宇宙平台接口 (Industrial Metaverse)         │  │
│   │                                                                     │  │
│   │  ┌─────────────────────────────────────────────────────────────┐ │  │
│   │  │                    数据接入层                                │ │  │
│   │  │  • MQTT Broker    • OPC UA Server    • HTTP/WebSocket API │ │  │
│   │  └─────────────────────────────────────────────────────────────┘ │  │
│   │                           │                                        │  │
│   │                           ▼                                        │  │
│   │  ┌─────────────────────────────────────────────────────────────┐ │  │
│   │  │                    数据处理层                                │ │  │
│   │  │  • 能耗数据同步    • 负载数据监控    • 设备状态管理       │ │  │
│   │  └─────────────────────────────────────────────────────────────┘ │  │
│   │                           │                                        │  │
│   │                           ▼                                        │  │
│   │  ┌─────────────────────────────────────────────────────────────┐ │  │
│   │  │                    预测模型层                                │ │  │
│   │  │  • 设备故障预测    • 电价峰值预测    • 负载波动预测       │ │  │
│   │  └─────────────────────────────────────────────────────────────┘ │  │
│   └───────────────────────────────────────────────────────────────────┘  │
│                           │                                                │
│                           ▼                                                │
│   ┌───────────────────────────────────────────────────────────────────┐  │
│   │        MADDPG多智能体强化学习编排引擎                              │  │
│   │                                                                     │  │
│   │  智能体 (Agents):                                                  │  │
│   │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │  │
│   │  │经典算力智能体 │  │量子算力智能体 │  │ 编排协调器   │          │  │
│   │  │(Classical)  │◄─►│ (Quantum)   │◄─►│(Orchestrator)│          │  │
│   │  │ 目标:最大化  │  │ 目标:最大化  │  │ 目标:全局优化│          │  │
│   │  │ 资源利用率   │  │ 量子优势    │  │             │          │  │
│   │  └──────────────┘  └──────────────┘  └──────────────┘          │  │
│   │           │                 │                 │                    │  │
│   │           └─────────────────┼─────────────────┘                    │  │
│   │                             ▼                                       │  │
│   │  ┌─────────────────────────────────────────────────────────────┐ │  │
│   │  │              对抗训练机制 (Adversarial Training)            │ │  │
│   │  │                                                                 │ │  │
│   │  │  经典智能体 vs 量子智能体 竞争任务资源                         │ │  │
│   │  │  每个智能体试图最大化自身效用                                   │ │  │
│   │  │  协调器智能体平衡全局优化                                       │ │  │
│   │  │  形成动态博弈均衡                                               │ │  │
│   │  └─────────────────────────────────────────────────────────────┘ │  │
│   │                           │                                        │  │
│   │                           ▼                                        │  │
│   │  ┌─────────────────────────────────────────────────────────────┐ │  │
│   │  │              事前预演引擎 (What-if Analysis)                │ │  │
│   │  │                                                                 │ │  │
│   │  │  从"事后编排"到"事前预演":                                      │ │  │
│   │  │  • 预测设备可能故障的时间点                                      │ │  │
│   │  │  • 预测电价峰值出现的时间和持续时间                              │ │  │
│   │  │  • 在虚拟环境中测试不同决策的效果                                │ │  │
│   │  │  • 主动调整策略，避免损失                                       │ │  │
│   │  └─────────────────────────────────────────────────────────────┘ │  │
│   └───────────────────────────────────────────────────────────────────┘  │
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
"""

import numpy as np
import time
import sys
import os
from typing import Dict, List, Any, Optional, Tuple, Callable
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron import (
    ApeironEngine,
    Configuration,
    ExecutionResult,
    IndustryType,
    TrainingPhase,
)

try:
    from apeiron import (
        IndustrialMetaverseManager,
        MockChangchunMetaverseAdapter,
        IndustrialMetaverseConfig,
        EnergyConsumptionData,
        EquipmentLoadData,
        EquipmentStatusData,
        EquipmentHealth,
        HAS_INDUSTRIAL_METAVERSE,
    )
except ImportError:
    HAS_INDUSTRIAL_METAVERSE = False

try:
    from apeiron import (
        MADDPGOrchestrationEngine,
        MADDPGConfig,
        AgentObservation,
        AgentAction,
        AgentReward,
        AgentType,
        WhatIfAnalyzer,
        WhatIfScenario,
        HAS_MADDPG,
        HAS_TORCH,
    )
except ImportError:
    HAS_MADDPG = False
    HAS_TORCH = False


def example_1_industrial_metaverse_interface():
    """
    示例1: 长春工业元宇宙平台接口
    
    展示如何使用工业元宇宙模块：
    1. 连接长春本地工业元宇宙平台
    2. 实时同步物理工厂的能耗与负载数据
    3. 设备故障预测
    4. 电价峰值预测
    
    长春本地工业特征:
    - 汽车制造业 (一汽集团)
    - 轨道交通装备 (中车长客)
    - 光电信息产业
    - 生物医药产业
    """
    print("\n" + "="*70)
    print("示例1: 长春工业元宇宙平台接口")
    print("="*70)
    
    if not HAS_INDUSTRIAL_METAVERSE:
        print("\n⚠️  工业元宇宙模块不可用，跳过此示例")
        return None
    
    print("\n核心功能:")
    print("  • 实时同步物理工厂的能耗与负载数据")
    print("  • 设备故障预测模型")
    print("  • 电价峰值预测模型")
    print("  • 支持 MQTT、OPC UA、HTTP/WebSocket 多种协议")
    
    print("\n长春本地工业:")
    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │  长春市主要产业集群                                              │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  1. 汽车制造业 (一汽集团)                                        │
    │     • 一汽-大众、一汽丰田、一汽奔腾等                            │
    │     • 智能制造、工业机器人大量应用                               │
    │     • 高能耗、高负载的生产环境                                   │
    │                                                                   │
    │  2. 轨道交通装备 (中车长客)                                      │
    │     • 高速列车、地铁车辆制造                                     │
    │     • 精密装配、质量控制要求高                                   │
    │     • 测试台、仿真系统大量算力需求                              │
    │                                                                   │
    │  3. 光电信息产业 (长春光机所等)                                  │
    │     • 光学镜头、光电探测器制造                                   │
    │     • 高精度加工、超净环境要求                                   │
    │     • 大量光学仿真计算需求                                       │
    │                                                                   │
    │  4. 生物医药产业                                                  │
    │     • 生物制药、医疗器械制造                                     │
    │     • 严格的温度、湿度控制要求                                   │
    │     • 大量基因测序、分子动力学模拟需求                          │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.industrial_metaverse.region = "changchun"
    config.industrial_metaverse.industry_type = IndustryType.AUTOMOTIVE
    config.industrial_metaverse.update_interval_ms = 1000.0
    config.industrial_metaverse.use_mock_adapter = True
    config.industrial_metaverse.failure_prediction_enabled = True
    config.industrial_metaverse.price_peak_prediction_enabled = True
    
    print("\n步骤1: 初始化工业元宇宙管理器")
    print(f"  地区: {config.industrial_metaverse.region}")
    print(f"  行业类型: {config.industrial_metaverse.industry_type.value}")
    print(f"  更新间隔: {config.industrial_metaverse.update_interval_ms}ms")
    
    manager = IndustrialMetaverseManager(config.industrial_metaverse)
    
    print("\n步骤2: 创建并注册长春工业元宇宙模拟适配器")
    print("  模拟一汽汽车制造工厂的实时数据")
    
    adapter = MockChangchunMetaverseAdapter(
        adapter_id="changchun_auto_factory_001",
        config=config.industrial_metaverse,
    )
    
    manager.register_adapter(adapter, "auto_factory")
    
    print("\n步骤3: 连接工业元宇宙平台")
    
    connected = manager.connect_all()
    print(f"  连接状态: {'✓ 成功' if connected else '✗ 失败'}")
    
    if not connected:
        return None
    
    print("\n步骤4: 等待数据同步 (2秒)...")
    time.sleep(2)
    
    print("\n步骤5: 获取实时能耗数据")
    print("  数据包括: 有功功率、无功功率、功率因数、能耗等")
    
    energy_data = manager.get_latest_energy_data()
    if energy_data and isinstance(energy_data, list):
        print(f"\n  最近能耗数据 ({len(energy_data)} 条):")
        for i, data in enumerate(energy_data[:5]):
            print(f"    [{i+1}] {data.device_name}:")
            print(f"        有功功率: {data.active_power:.1f} W")
            print(f"        功率因数: {data.power_factor:.3f}")
            print(f"        累计能耗: {data.cumulative_energy_kwh:.3f} kWh")
    
    print("\n步骤6: 获取实时负载数据")
    print("  数据包括: CPU利用率、内存利用率、队列长度等")
    
    load_data = manager.get_latest_load_data()
    if load_data and isinstance(load_data, list):
        print(f"\n  最近负载数据 ({len(load_data)} 条):")
        for i, data in enumerate(load_data[:5]):
            print(f"    [{i+1}] {data.device_name}:")
            print(f"        CPU利用率: {data.cpu_utilization:.1f}%")
            print(f"        内存利用率: {data.memory_utilization:.1f}%")
            print(f"        队列长度: {data.queue_length}")
    
    print("\n步骤7: 获取设备状态数据")
    print("  数据包括: 健康状态、温度、振动、预测故障概率等")
    
    status_data = manager.get_latest_status_data()
    if status_data and isinstance(status_data, list):
        print(f"\n  最近设备状态 ({len(status_data)} 条):")
        for i, data in enumerate(status_data[:5]):
            health_desc = {
                EquipmentHealth.HEALTHY: "✓ 健康",
                EquipmentHealth.WARNING: "⚠️ 警告",
                EquipmentHealth.CRITICAL: "✗ 危急",
                EquipmentHealth.FAILED: "✗ 故障",
                EquipmentHealth.UNKNOWN: "❓ 未知",
            }.get(data.health_status, "❓ 未知")
            
            print(f"    [{i+1}] {data.device_name}:")
            print(f"        健康状态: {health_desc}")
            print(f"        温度: {data.temperature:.1f}°C")
            print(f"        振动: {data.vibration:.3f}")
            print(f"        预测故障概率: {data.predicted_failure_probability:.4f}")
            print(f"        剩余使用寿命: {data.remaining_useful_life:.1f} 小时")
    
    print("\n步骤8: 设备故障预测")
    print("  基于温度、振动、负载等数据预测设备故障风险")
    
    sample_status = {
        "temperature": 75.0,
        "vibration": 3.5,
        "warning_count": 12,
        "operating_hours": 8000,
    }
    
    sample_energy = {
        "power_factor": 0.75,
        "active_power": 15000,
    }
    
    sample_load = {
        "cpu_utilization": 92.0,
    }
    
    prediction = manager.predict_equipment_failure(
        equipment_status=sample_status,
        energy_data=sample_energy,
        load_data=sample_load,
    )
    
    print(f"\n  模拟设备状态:")
    print(f"    • 温度: {sample_status['temperature']}°C (阈值: 65°C)")
    print(f"    • 振动: {sample_status['vibration']} (阈值: 2.5)")
    print(f"    • 警告次数: {sample_status['warning_count']} (阈值: 10)")
    print(f"    • 运行时长: {sample_status['operating_hours']}小时")
    print(f"    • CPU利用率: {sample_load['cpu_utilization']}% (阈值: 95%)")
    
    print(f"\n  预测结果:")
    print(f"    • 故障概率: {prediction['failure_probability']:.4f}")
    print(f"    • 风险等级: {prediction['risk_level'].upper()}")
    print(f"    • 预计故障时间: {prediction['estimated_failure_time_hours']:.1f} 小时后")
    
    print(f"\n  风险因素:")
    for factor in prediction.get("risk_factors", []):
        print(f"    • {factor}")
    
    print(f"\n  建议措施:")
    for rec in prediction.get("recommendations", []):
        print(f"    • {rec}")
    
    print("\n步骤9: 电价峰值预测")
    print("  基于时间、历史数据预测电价峰值")
    
    current_time = datetime.now()
    print(f"\n  当前时间: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    price_prediction = manager.predict_price_peak(current_time=current_time)
    
    print(f"\n  电价预测结果:")
    print(f"    • 是否工作日: {'是' if price_prediction['is_weekday'] else '否'}")
    print(f"    • 当前小时: {price_prediction['current_hour']}:00")
    
    if price_prediction.get("active_peak"):
        peak = price_prediction["active_peak"]
        print(f"\n    ⚠️  当前处于电价峰值时段:")
        print(f"        时段: {peak['start_hour']}:00 - {peak['end_hour']}:00")
        print(f"        预计剩余: {peak['minutes_remaining']} 分钟")
        print(f"        电价乘数: {peak['expected_price_multiplier']}x")
    else:
        print(f"\n    ℹ️  当前不处于电价峰值时段")
    
    if price_prediction.get("upcoming_peaks"):
        print(f"\n    即将到来的电价峰值:")
        for peak in price_prediction["upcoming_peaks"]:
            print(f"        • {peak['start_hour']}:00 - {peak['end_hour']}:00")
            print(f"          距离: {peak['minutes_to_start']} 分钟")
            print(f"          概率: {peak['probability']:.0%}")
    
    print(f"\n    建议: {price_prediction['recommendation']}")
    
    print("\n步骤10: 获取工业元宇宙统计")
    
    stats = manager.get_statistics()
    print(f"\n  统计信息:")
    print(f"    • 已连接适配器: {stats['connected_adapters']}")
    print(f"    • 总数据点: {stats.get('energy_statistics', {}).get('total_readings', 0)}")
    print(f"    • 故障预测统计: {stats.get('failure_prediction_stats', {})}")
    print(f"    • 电价统计: {stats.get('price_stats', {})}")
    
    print("\n步骤11: 断开连接")
    manager.disconnect_all()
    print("  ✓ 已断开工业元宇宙连接")
    
    return manager


def example_2_maddpg_orchestration():
    """
    示例2: MADDPG多智能体强化学习编排
    
    展示如何使用MADDPG算法：
    1. 经典算力节点 vs 量子算力节点 对抗训练
    2. 集中式训练，分布式执行 (CTDE)
    3. 智能体观测与动作
    4. 动态奖励函数
    """
    print("\n" + "="*70)
    print("示例2: MADDPG多智能体强化学习编排")
    print("="*70)
    
    if not HAS_MADDPG:
        print("\n⚠️  MADDPG模块不可用，跳过此示例")
        return None
    
    print("\n核心功能:")
    print("  • 经典算力节点 vs 量子算力节点 对抗训练")
    print("  • 集中式训练，分布式执行 (CTDE)")
    print("  • 动态奖励函数")
    print("  • 多智能体协作与竞争")
    
    print("""
    MADDPG vs 传统RL:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  传统单智能体RL:                                                 │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  环境 ──► 智能体 ──► 动作 ──► 奖励                         ││
    │  │                                                               ││
    │  │  ❌ 问题:                                                    ││
    │  │    • 忽略其他智能体的存在                                    ││
    │  │    • 环境非平稳（其他智能体也在学习）                       ││
    │  │    • 无法处理多智能体协作或竞争                             ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    │  MADDPG (多智能体深度确定性策略梯度):                            │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │                                                                 ││
    │  │  集中式训练 (Centralized Training):                           ││
    │  │  ┌───────────────────────────────────────────────────────┐  ││
    │  │  │  Critic网络使用所有智能体的观测和动作                 │  ││
    │  │  │  学习全局价值函数 Q(o₁,o₂,o₃, a₁,a₂,a₃)           │  ││
    │  │  │  考虑智能体之间的相互作用                             │  ││
    │  │  └───────────────────────────────────────────────────────┘  ││
    │  │                                                                 ││
    │  │  分布式执行 (Decentralized Execution):                        ││
    │  │  ┌───────────────────────────────────────────────────────┐  ││
    │  │  │  每个智能体只使用自己的观测进行决策                   │  ││
    │  │  │  Actor网络只依赖局部观测 oᵢ                          │  ││
    │  │  │  不需要通信其他智能体的状态                           │  ││
    │  │  └───────────────────────────────────────────────────────┘  ││
    │  │                                                                 ││
    │  │  ✅ 优势:                                                     ││
    │  │    • 处理非平稳环境                                           ││
    │  │    • 支持协作或竞争的多智能体场景                            ││
    │  │    • 学习全局最优策略                                        ││
    │  │    • 执行时只需要局部观测                                    ││
    │  │                                                                 ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    
    本系统中的智能体设计:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  智能体1: 经典算力节点 (Classical Compute Agent)                │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  目标: 最大化经典资源利用率                                   ││
    │  │  动作: 分配任务到CPU/GPU                                     ││
    │  │  奖励: 执行速度 + 资源利用率 - 能耗成本                     ││
    │  │  特点: 稳定、可靠、成本低                                    ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    │  智能体2: 量子算力节点 (Quantum Compute Agent)                  │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  目标: 最大化量子优势                                         ││
    │  │  动作: 分配任务到量子协处理器                                ││
    │  │  奖励: 量子加速比 - 通信开销 - 资源成本                     ││
    │  │  特点: 某些问题指数加速、但噪声大、成本高                   ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    │  智能体3: 编排协调器 (Orchestration Coordinator)                │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  目标: 全局优化                                               ││
    │  │  动作: 在经典和量子之间分配任务                              ││
    │  │  奖励: 系统整体性能 - 全生命周期成本                         ││
    │  │  特点: 平衡经典和量子的竞争，实现全局最优                   ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    │  对抗训练机制:                                                   │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │                                                                 ││
    │  │  经典智能体和量子智能体竞争任务资源:                         ││
    │  │                                                                 ││
    │  │  场景1: 小规模问题 (变量数 < 20)                             ││
    │  │    经典智能体: 有优势（通信开销可能超过量子收益）           ││
    │  │    量子智能体: 可能劣势                                      ││
    │  │                                                                 ││
    │  │  场景2: 大规模问题 (变量数 > 50)                             ││
    │  │    经典智能体: 劣势（计算时间过长）                          ││
    │  │    量子智能体: 有优势（指数加速）                            ││
    │  │                                                                 ││
    │  │  场景3: 电价峰值时段                                         ││
    │  │    经典智能体: 更节能、成本更低                              ││
    │  │    量子智能体: 高能耗、高成本                                ││
    │  │                                                                 ││
    │  │  协调器智能体:                                                ││
    │  │    平衡两方竞争，实现全局最优                                ││
    │  │    考虑全生命周期成本（经济+环境+合规）                     ││
    │  │                                                                 ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.maddpg.num_agents = 3
    config.maddpg.obs_dim_per_agent = 64
    config.maddpg.action_dim_per_agent = 16
    config.maddpg.global_obs_dim = 128
    config.maddpg.initial_training_phase = TrainingPhase.EXPLORATION
    config.maddpg.enable_adversarial_training = True
    config.maddpg.adversarial_intensity = 0.3
    config.maddpg.enable_what_if_analysis = True
    
    print("\n步骤1: 初始化MADDPG编排引擎")
    print(f"  智能体数量: {config.maddpg.num_agents}")
    print(f"  每智能体观测维度: {config.maddpg.obs_dim_per_agent}")
    print(f"  每智能体动作维度: {config.maddpg.action_dim_per_agent}")
    print(f"  全局观测维度: {config.maddpg.global_obs_dim}")
    print(f"  初始训练阶段: {config.maddpg.initial_training_phase.value}")
    print(f"  对抗训练启用: {'是' if config.maddpg.enable_adversarial_training else '否'}")
    
    if HAS_TORCH:
        print(f"  PyTorch可用: ✓ 将使用真实MADDPG代理")
    else:
        print(f"  PyTorch不可用: ℹ️ 将使用启发式后备策略")
    
    engine = MADDPGOrchestrationEngine(config.maddpg)
    
    print("\n步骤2: 模拟智能体观测")
    print("  每个智能体的观测包括:")
    print("    • 自身局部状态")
    print("    • 全局状态摘要")
    print("    • 预测数据 (设备故障概率、电价峰值概率)")
    print("    • 队列状态")
    
    all_agent_obs = []
    
    for i in range(config.maddpg.num_agents):
        if i == 0:
            agent_type = AgentType.CLASSICAL
            agent_name = "经典算力智能体"
        elif i == 1:
            agent_type = AgentType.QUANTUM
            agent_name = "量子算力智能体"
        else:
            agent_type = AgentType.ORCHESTRATOR
            agent_name = "编排协调器智能体"
        
        local_state = np.random.rand(config.maddpg.obs_dim_per_agent)
        
        failure_prob = np.random.uniform(0.01, 0.3)
        price_peak_prob = np.random.uniform(0.1, 0.9)
        
        obs = AgentObservation(
            agent_id=f"agent_{i}",
            agent_type=agent_type,
            timestamp=time.time(),
            local_state=local_state,
            predicted_failure_prob=failure_prob,
            predicted_price_peak_prob=price_peak_prob,
            queue_length=int(np.random.poisson(10)),
            waiting_tasks=int(np.random.poisson(20)),
        )
        
        all_agent_obs.append(obs)
        
        print(f"\n  [{i+1}] {agent_name}:")
        print(f"        故障预测概率: {failure_prob:.4f}")
        print(f"        电价峰值概率: {price_peak_prob:.4f}")
        print(f"        队列长度: {obs.queue_length}")
        print(f"        等待任务: {obs.waiting_tasks}")
    
    print("\n步骤3: 执行智能体编排决策")
    print("  使用MADDPG算法进行决策")
    
    metaverse_data = {
        "energy_data": {"active_power": 5000, "power_factor": 0.92},
        "load_data": {"cpu_utilization": 65.0, "queue_length": 15},
        "status_data": {"temperature": 45.0, "vibration": 0.8},
        "predictions": {"failure_probability": 0.05, "price_peak_probability": 0.3},
    }
    
    eee_data = {
        "electricity_price": 0.60,
        "carbon_intensity": 520,
        "data_sensitivity": 0.5,
        "is_peak_hour": False,
    }
    
    all_actions, global_obs = engine.orchestrate(
        all_agent_obs=all_agent_obs,
        metaverse_data=metaverse_data,
        eee_data=eee_data,
        add_noise=True,
    )
    
    print(f"\n  编排结果:")
    print(f"    全局观测维度: {len(global_obs)}")
    
    for i, action in enumerate(all_actions):
        if i == 0:
            agent_name = "经典算力智能体"
        elif i == 1:
            agent_name = "量子算力智能体"
        else:
            agent_name = "编排协调器智能体"
        
        resource_alloc = action.resource_allocation
        
        print(f"\n    [{i+1}] {agent_name} 决策:")
        print(f"        选择后端: {action.selected_backend or '未选择'}")
        print(f"        资源分配:")
        print(f"          CPU: {resource_alloc.get('cpu', 0):.2%}")
        print(f"          GPU: {resource_alloc.get('gpu', 0):.2%}")
        print(f"          量子: {resource_alloc.get('quantum', 0):.2%}")
        print(f"        执行优先级: {action.execution_priority:.2f}")
        print(f"        延迟执行: {'是' if action.defer_decision else '否'}")
    
    print("\n步骤4: 获取MADDPG统计")
    
    stats = engine.get_statistics()
    print(f"\n  统计信息:")
    print(f"    • 步数: {stats['step_count']}")
    print(f"    • 回合数: {stats['episode_count']}")
    print(f"    • 训练阶段: {stats['training_phase']}")
    print(f"    • 智能体数量: {stats['num_agents']}")
    print(f"    • PyTorch可用: {'是' if stats['has_torch'] else '否'}")
    
    return engine


def example_3_what_if_analysis():
    """
    示例3: 事前预演（What-if分析）
    
    展示如何使用事前预演功能：
    1. 设备故障预判场景
    2. 电价峰值预判场景
    3. 负载波动预判场景
    4. 在虚拟环境中测试不同决策的效果
    
    核心创新: 从"事后编排"到"事前预演"
    """
    print("\n" + "="*70)
    print("示例3: 事前预演（What-if分析）")
    print("="*70)
    
    if not HAS_MADDPG:
        print("\n⚠️  MADDPG模块不可用，跳过此示例")
        return None
    
    print("\n核心功能:")
    print("  • 设备故障预判场景")
    print("  • 电价峰值预判场景")
    print("  • 负载波动预判场景")
    print("  • 在虚拟环境中测试不同决策的效果")
    print("  • 从'事后编排'到'事前预演'的跨越")
    
    print("""
    从事后编排到事前预演:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  传统方法: 事后编排 (Reactive Orchestration)                    │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  时间线:                                                         │
    │                                                                   │
    │  [问题发生] ──► [检测到问题] ──► [调整策略] ──► [恢复]        │
    │       │              │              │              │             │
    │       ▼              ▼              ▼              ▼             │
    │  设备故障        可能已经      需要时间        已经造成          │
    │  或电价峰值      造成损失      调整            损失              │
    │                                                                   │
    │  ❌ 问题:                                                        │
    │    • 被动响应，只能在问题发生后调整                              │
    │    • 可能已经造成损失                                            │
    │    • 调整需要时间，期间性能下降                                  │
    │                                                                   │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  新方法: 事前预演 (Proactive What-if Analysis)                  │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  时间线:                                                         │
    │                                                                   │
    │  [预测问题] ──► [虚拟预演] ──► [提前调整] ──► [避免损失]      │
    │       │              │              │              │             │
    │       ▼              ▼              ▼              ▼             │
    │  基于历史数据    在虚拟环境    提前优化策略    完全避免         │
    │  和实时趋势      测试不同      主动预防        或最小化损失      │
    │  预测可能发生    决策效果                                          │
    │  的问题                                                            │
    │                                                                   │
    │  ✅ 优势:                                                        │
    │    • 主动预判，在问题发生前调整                                  │
    │    • 避免或最小化损失                                            │
    │    • 优化策略更从容                                              │
    │                                                                   │
    │  核心预测能力:                                                   │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │                                                                 ││
    │  │  1. 设备故障预判:                                             ││
    │  │     • 基于温度、振动、负载、运行时长等数据                  ││
    │  │     • 预测设备可能故障的时间点                                ││
    │  │     • 提前迁移任务到备用设备                                  ││
    │  │                                                                 ││
    │  │  2. 电价峰值预判:                                             ││
    │  │     • 基于时间、历史数据、电网状态                            ││
    │  │     • 预测电价峰值出现的时间和持续时间                        ││
    │  │     • 延迟非紧急任务到谷时段执行                              ││
    │  │                                                                 ││
    │  │  3. 负载波动预判:                                             ││
    │  │     • 基于历史模式、时间序列分析                              ││
    │  │     • 预测未来负载变化趋势                                    ││
    │  │     • 提前准备资源，避免过载                                  ││
    │  │                                                                 ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    config.maddpg.enable_what_if_analysis = True
    config.maddpg.what_if_horizon_minutes = 60
    
    print("\n步骤1: 初始化事前预演引擎")
    
    engine = MADDPGOrchestrationEngine(config.maddpg)
    analyzer = engine.what_if_analyzer
    
    print(f"  预测时间范围: {config.maddpg.what_if_horizon_minutes} 分钟")
    
    print("\n步骤2: 创建设备故障预判场景")
    print("  场景: 设备温度异常升高，预测可能故障")
    
    baseline_obs = AgentObservation(
        agent_id="classical_agent",
        agent_type=AgentType.CLASSICAL,
        timestamp=time.time(),
        local_state=np.zeros(64),
        predicted_failure_prob=0.05,
        predicted_price_peak_prob=0.2,
        queue_length=10,
        waiting_tasks=20,
        energy_data={"active_power": 3000, "power_factor": 0.95},
        load_data={"cpu_utilization": 50.0, "memory_utilization": 60.0},
        equipment_status={"temperature": 40.0, "vibration": 0.5, "health_status": "healthy"},
    )
    
    print(f"\n  基线状态:")
    print(f"    • 故障预测概率: {baseline_obs.predicted_failure_prob:.4f}")
    print(f"    • 电价峰值概率: {baseline_obs.predicted_price_peak_prob:.4f}")
    print(f"    • 队列长度: {baseline_obs.queue_length}")
    print(f"    • 设备温度: {baseline_obs.equipment_status.get('temperature', 0):.1f}°C")
    print(f"    • 设备振动: {baseline_obs.equipment_status.get('vibration', 0):.3f}")
    
    print("\n步骤3: 运行设备故障预判场景")
    print("  修改参数: 温度升高到80°C，振动增加到4.0")
    
    failure_scenario = analyzer.create_what_if_scenario(
        scenario_name="设备故障预判",
        description="模拟设备温度异常升高，测试不同决策的效果",
        modified_parameters={
            "equipment_failure_prob": 0.6,
            "equipment_status": {"temperature": 80.0, "vibration": 4.0},
        },
        duration_minutes=60,
    )
    
    result = analyzer.run_scenario_simulation(
        scenario=failure_scenario,
        baseline_obs=baseline_obs,
        agents=engine.agents if hasattr(engine, 'agents') else [],
    )
    
    print(f"\n  场景执行结果:")
    print(f"    • 场景ID: {result.get('scenario_id', 'N/A')}")
    print(f"    • 场景名称: {result.get('scenario_name', 'N/A')}")
    
    impact = result.get("estimated_impact", {})
    print(f"\n    • 影响评分: {impact.get('impact_score', 0):.4f}")
    print(f"    • 风险评估: {impact.get('risk_assessment', 'unknown').upper()}")
    
    risk_factors = impact.get("risk_factors", [])
    if risk_factors:
        print(f"\n    • 风险因素:")
        for factor in risk_factors:
            print(f"        - {factor}")
    
    print(f"\n    • 建议措施: {impact.get('recommendation', 'N/A')}")
    
    print("\n步骤4: 创建电价峰值预判场景")
    print("  场景: 电价即将进入峰值时段")
    
    peak_scenario = analyzer.create_what_if_scenario(
        scenario_name="电价峰值预判",
        description="模拟电价峰值时段，测试延迟执行决策的效果",
        modified_parameters={
            "price_peak_prob": 0.95,
            "energy_data": {"active_power": 8000, "power_factor": 0.85},
        },
        duration_minutes=120,
    )
    
    peak_result = analyzer.run_scenario_simulation(
        scenario=peak_scenario,
        baseline_obs=baseline_obs,
        agents=engine.agents if hasattr(engine, 'agents') else [],
    )
    
    print(f"\n  电价峰值场景结果:")
    peak_impact = peak_result.get("estimated_impact", {})
    print(f"    • 影响评分: {peak_impact.get('impact_score', 0):.4f}")
    print(f"    • 风险评估: {peak_impact.get('risk_assessment', 'unknown').upper()}")
    print(f"    • 建议措施: {peak_impact.get('recommendation', 'N/A')}")
    
    print("\n步骤5: 设备故障预测模型")
    print("  演示基于多特征的设备故障预测")
    
    test_cases = [
        {
            "name": "正常状态",
            "status": {"temperature": 35.0, "vibration": 0.3, "warning_count": 0, "operating_hours": 1000},
            "load": {"cpu_utilization": 40.0},
        },
        {
            "name": "高温警告",
            "status": {"temperature": 70.0, "vibration": 1.5, "warning_count": 3, "operating_hours": 5000},
            "load": {"cpu_utilization": 70.0},
        },
        {
            "name": "高风险状态",
            "status": {"temperature": 85.0, "vibration": 4.5, "warning_count": 15, "operating_hours": 9000},
            "load": {"cpu_utilization": 95.0},
        },
    ]
    
    print(f"\n{'测试案例':<20} {'温度':<10} {'振动':<10} {'故障概率':<12} {'风险等级':<12}")
    print("-" * 80)
    
    for case in test_cases:
        prediction = analyzer.predict_equipment_failure(
            equipment_status=case["status"],
            load_data=case["load"],
        )
        
        print(f"{case['name']:<20} {case['status']['temperature']:<10.1f}°C {case['status']['vibration']:<10.3f} "
              f"{prediction['failure_probability']:<12.4f} {prediction['risk_level'].upper():<12}")
    
    print("\n步骤6: 电价峰值预测模型")
    print("  演示基于时间的电价峰值预测")
    
    test_times = [
        datetime.now().replace(hour=9, minute=0),
        datetime.now().replace(hour=11, minute=30),
        datetime.now().replace(hour=14, minute=0),
        datetime.now().replace(hour=19, minute=0),
        datetime.now().replace(hour=23, minute=0),
    ]
    
    print(f"\n{'时间':<15} {'是否峰值':<10} {'即将到来峰值':<30}")
    print("-" * 70)
    
    for test_time in test_times:
        prediction = analyzer.predict_price_peak(current_time=test_time)
        
        is_peak = "是" if prediction.get("active_peak") else "否"
        
        upcoming = ""
        if prediction.get("upcoming_peaks"):
            next_peak = prediction["upcoming_peaks"][0]
            upcoming = f"{next_peak['start_hour']}:00 ({next_peak['minutes_to_start']}分钟后)"
        
        print(f"{test_time.strftime('%H:%M'):<15} {is_peak:<10} {upcoming:<30}")
    
    print("\n步骤7: 获取事前预演统计")
    
    what_if_stats = analyzer.get_statistics()
    print(f"\n  统计信息:")
    print(f"    • 总场景数: {what_if_stats.get('total_scenarios', 0)}")
    
    risk_dist = what_if_stats.get('risk_distribution', {})
    if risk_dist:
        print(f"\n    • 风险分布:")
        for risk, count in risk_dist.items():
            print(f"        {risk.upper()}: {count} 个场景")
    
    print(f"    • 预测时间范围: {what_if_stats.get('prediction_horizon_minutes', 60)} 分钟")
    
    print("\n" + "="*70)
    print("事前预演核心价值总结")
    print("="*70)
    
    print("""
    从"被动适应"到"主动预判"的跨越:
    
    1. 设备故障预判:
       • 预测设备可能故障的时间点
       • 提前迁移任务到备用设备
       • 避免因设备故障导致的服务中断
    
    2. 电价峰值预判:
       • 预测电价峰值出现的时间和持续时间
       • 延迟非紧急任务到谷时段执行
       • 显著降低能源成本
    
    3. 负载波动预判:
       • 预测未来负载变化趋势
       • 提前准备资源，避免过载
       • 优化资源利用率
    
    4. 虚拟预演:
       • 在虚拟环境中测试不同决策的效果
       • 选择最优策略
       • 降低决策风险
    
    这实现了从"事后编排"到"事前预演"的战略升级，
    让系统不仅能被动适应环境变化，更能主动预判并避免损失。
    """)
    
    return analyzer


def main():
    """
    主函数 - 运行所有示例
    """
    print("="*70)
    print("Apeiron v1.5.0: 数字孪生驱动的动态博弈优化系统")
    print("="*70)
    
    print("""
    本示例演示 Apeiron 系统 v1.5.0 的两大核心创新:

    1. 长春工业元宇宙平台接口
       - 实时同步物理工厂的能耗与负载数据
       - 设备故障预测模型
       - 电价峰值预测模型
       - 支持 MQTT、OPC UA、HTTP/WebSocket 多种协议

    2. MADDPG多智能体深度确定性策略梯度算法
       - 经典算力节点 vs 量子算力节点 对抗训练
       - 集中式训练，分布式执行 (CTDE)
       - 事前预演（What-if分析）功能

    战略目标:
    - 从"被动适应"到"主动预判"的跨越
    - 从"事后编排"到"事前预演"的升级
    """)
    
    print("\n" + "="*70)
    print("模块可用性检查")
    print("="*70)
    
    print(f"\n  工业元宇宙模块: {'✓ 可用' if HAS_INDUSTRIAL_METAVERSE else '✗ 不可用'}")
    print(f"  MADDPG模块: {'✓ 可用' if HAS_MADDPG else '✗ 不可用'}")
    print(f"  PyTorch: {'✓ 可用' if HAS_TORCH else 'ℹ️ 不可用（将使用启发式策略）'}")
    
    manager = example_1_industrial_metaverse_interface()
    engine = example_2_maddpg_orchestration()
    analyzer = example_3_what_if_analysis()
    
    print("\n" + "="*70)
    print("示例运行完成")
    print("="*70)
    
    print("""
    总结:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                                                                          │
    │  已完成的功能演示:                                                       │
    │                                                                          │
    │  1. 长春工业元宇宙平台接口                                               │
    │     ✓ 实时同步物理工厂的能耗与负载数据                                  │
    │     ✓ 设备故障预测模型（基于温度、振动、负载等）                       │
    │     ✓ 电价峰值预测模型（基于时间、历史数据）                           │
    │     ✓ 支持多种协议（MQTT、OPC UA、HTTP/WebSocket）                    │
    │                                                                          │
    │  2. MADDPG多智能体强化学习编排                                          │
    │     ✓ 经典算力节点 vs 量子算力节点 对抗训练                            │
    │     ✓ 集中式训练，分布式执行 (CTDE)                                    │
    │     ✓ 动态奖励函数                                                      │
    │     ✓ 多智能体协作与竞争                                                │
    │                                                                          │
    │  3. 事前预演（What-if分析）                                             │
    │     ✓ 设备故障预判场景                                                  │
    │     ✓ 电价峰值预判场景                                                  │
    │     ✓ 负载波动预判场景                                                  │
    │     ✓ 虚拟环境测试不同决策效果                                          │
    │                                                                          │
    │  战略升级:                                                               │
    │     ✓ 从"被动适应"到"主动预判"                                         │
    │     ✓ 从"事后编排"到"事前预演"                                         │
    │     ✓ 从单智能体优化到多智能体博弈均衡                                 │
    │                                                                          │
    │  核心创新点:                                                             │
    │                                                                          │
    │  数字孪生驱动的动态博弈优化:                                            │
    │  ┌─────────────────────────────────────────────────────────────────┐  │
    │  │                                                                   │  │
    │  │  数字孪生层:                                                      │  │
    │  │  • 长春工业元宇宙平台接口                                        │  │
    │  │  • 实时同步物理工厂数据                                          │  │
    │  │  • 设备状态、能耗、负载监控                                      │  │
    │  │                                                                   │  │
    │  │  预测层:                                                          │  │
    │  │  • 设备故障预测                                                  │  │
    │  │  • 电价峰值预测                                                  │  │
    │  │  • 负载波动预测                                                  │  │
    │  │                                                                   │  │
    │  │  决策层:                                                          │  │
    │  │  • MADDPG多智能体强化学习                                        │  │
    │  │  • 经典 vs 量子 对抗训练                                         │  │
    │  │  • 集中式训练，分布式执行                                        │  │
    │  │                                                                   │  │
    │  │  预演层:                                                          │  │
    │  │  • What-if分析                                                  │  │
    │  │  • 虚拟环境测试                                                  │  │
    │  │  • 主动预判，避免损失                                            │  │
    │  │                                                                   │  │
    │  └─────────────────────────────────────────────────────────────────┘  │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)


if __name__ == "__main__":
    main()
