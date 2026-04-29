"""
Apeiron 系统 v1.4.0 新功能演示
================================

本示例展示 Apeiron 系统新增的两大核心创新功能：

1. 经济-环境-效能（EEE）多目标优化框架
   - 实时监控长春当地电价（峰谷时段）
   - 碳排放因子（能源结构、碳税）
   - 数据传输合规性权重（数据敏感度、数据驻留要求）

2. 多维效用驱动的强化学习算力编排引擎
   - 使用 Stable-Baselines3 实现智能决策
   - 27维状态空间（经济6 + 环境4 + 合规6 + 硬件7 + 问题4）
   - 4维动作空间（经典CPU、量子协处理器、混合执行、延迟执行）
   - 动态奖励函数，在线学习调整权重

架构总览:
```
┌─────────────────────────────────────────────────────────────────────────┐
│              多维效用驱动的自适应算力编排引擎 (Apeiron v1.4)             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                 EEE多目标优化框架 (Economic-Environmental-       │   │
│  │                            Efficiency Framework)                 │   │
│  │                                                                   │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │   │
│  │  │  经济模块   │  │  环境模块   │  │      合规模块            │ │   │
│  │  │ (Economic) │  │(Environmental)│  │     (Compliance)        │ │   │
│  │  │             │  │              │  │                         │ │   │
│  │  │ • 峰谷电价  │  │ • 碳排放强度 │  │ • 数据敏感度等级         │ │   │
│  │  │ • 运行成本  │  │ • 能源结构   │  │ • 数据驻留要求           │ │   │
│  │  │ • 延迟成本  │  │ • 碳税成本   │  │ • 跨境传输惩罚           │ │   │
│  │  └─────────────┘  └─────────────┘  └─────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                          │
│                              │                                            │
│                              ▼ 状态向量 (27维)                            │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │           强化学习编排引擎 (RL Orchestration Engine)             │   │
│  │                                                                   │   │
│  │  ┌─────────────────────────────────────────────────────────────┐ │   │
│  │  │                      状态空间 (27维)                          │ │   │
│  │  │  ┌────────┬────────┬────────┬────────┬────────┐           │ │   │
│  │  │  │  经济  │  环境  │  合规  │  硬件  │  问题  │           │ │   │
│  │  │  │ 6维   │ 4维   │ 6维   │ 7维   │ 4维   │           │ │   │
│  │  │  └────────┴────────┴────────┴────────┴────────┘           │ │   │
│  │  │                                                              │ │   │
│  │  │  经济: 电价(归一化)、峰时标识、谷时标识、平电标识、          │ │   │
│  │  │       电价趋势(归一化)、电价波动率(归一化)                   │ │   │
│  │  │  环境: 碳强度(归一化)、可再生能源占比(归一化)、              │ │   │
│  │  │       碳税(归一化)、碳强度趋势(归一化)                       │ │   │
│  │  │  合规: 数据敏感度等级(归一化)、数据驻留要求(0/1)、           │ │   │
│  │  │       跨境传输允许(0/1)、合规惩罚系数(归一化)、              │ │   │
│  │  │       合规要求强度(归一化)、历史违规次数(归一化)             │ │   │
│  │  │  硬件: T1、T2、单量子位门保真度、双量子位门保真度、          │ │   │
│  │  │       通信延迟、队列长度、CPU利用率                          │ │   │
│  │  │  问题: 变量数(归一化)、目标数(归一化)、约束数(归一化)、      │ │   │
│  │  │       问题类型(0=combinatorial,1=continuous,2=mixed)        │ │   │
│  │  └─────────────────────────────────────────────────────────────┘ │   │
│  │                                                                   │   │
│  │  ┌─────────────────────────────────────────────────────────────┐ │   │
│  │  │                      动作空间 (4维离散)                        │ │   │
│  │  │  ┌──────────┬──────────┬──────────┬──────────┐             │ │   │
│  │  │  │ 经典CPU  │量子协处理│混合执行  │延迟执行  │             │ │   │
│  │  │  │ (0)     │ 器(1)   │ (2)     │ (3)     │             │ │   │
│  │  │  └──────────┴──────────┴──────────┴──────────┘             │ │   │
│  │  │                                                              │ │   │
│  │  │  经典CPU(0): 仅使用经典CPU执行                               │ │   │
│  │  │  量子协处理器(1): 仅使用量子协处理器执行                     │ │   │
│  │  │  混合执行(2): 量子-经典混合执行                              │ │   │
│  │  │  延迟执行(3): 延迟到电价较低/碳排放较低的时段执行           │ │   │
│  │  └─────────────────────────────────────────────────────────────┘ │   │
│  │                                                                   │   │
│  │  ┌─────────────────────────────────────────────────────────────┐ │   │
│  │  │                    动态奖励函数 (Online Learning)             │ │   │
│  │  │                                                              │ │   │
│  │  │  奖励 = - (经济成本 + 环境成本 + 合规成本) + 效能奖励        │ │   │
│  │  │                                                              │ │   │
│  │  │  初始权重配置:                                               │ │   │
│  │  │    • 经济成本权重: 0.35 (35%)                               │ │   │
│  │  │    • 环境成本权重: 0.25 (25%)                               │ │   │
│  │  │    • 合规成本权重: 0.20 (20%)                               │ │   │
│  │  │    • 效能权重:     0.20 (20%)                               │ │   │
│  │  │                                                              │ │   │
│  │  │  动态调整:                                                   │ │   │
│  │  │    • 电价↑ → 经济权重↑                                      │ │   │
│  │  │    • 碳排放强度↑ → 环境权重↑                                │ │   │
│  │  │    • 数据敏感度↑ → 合规权重↑                                │ │   │
│  │  └─────────────────────────────────────────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                          │
│                              │                                            │
│                              ▼ 智能决策                                   │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                      全生命周期成本最优                            │   │
│  │  ┌─────────────────────────────────────────────────────────────┐ │   │
│  │  │                                                                 │ │   │
│  │  │  不再仅问 "算得快不快"（加速比）                              │ │   │
│  │  │  而是问 "算得划不划算"（全生命周期成本）                      │ │   │
│  │  │                                                                 │ │   │
│  │  │  全生命周期成本 = 经济成本 + 环境成本 + 合规成本              │ │   │
│  │  │                                                                 │ │   │
│  │  │  经济成本 = 电价 × 能耗 × 运行时间                            │ │   │
│  │  │  环境成本 = 碳排放强度 × 能耗 × 碳税                          │ │   │
│  │  │  合规成本 = 数据敏感度 × 违规风险 × 惩罚系数                  │ │   │
│  │  │                                                                 │ │   │
│  │  └─────────────────────────────────────────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```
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
)

try:
    from apeiron import (
        EEEDataManager,
        EEEState,
        ElectricityPriceData,
        CarbonEmissionData,
        ComplianceData,
        MockEEEDataProvider,
        ComplianceLevel,
        EnergySource,
    )
    HAS_EEE_DATA = True
except ImportError:
    HAS_EEE_DATA = False

try:
    from apeiron import (
        RLOrchestrationEnv,
        RLOrchestrationAgent,
        OrchestrationAction,
        OrchestrationWeights,
        OrchestrationResult,
        ComputeBackend,
        HAS_STABLE_BASELINES,
    )
    HAS_RL_ORCHESTRATION = True
except ImportError:
    HAS_RL_ORCHESTRATION = False


# ============================================================================
# 示例1: 长春当地EEE数据模拟
# ============================================================================

def example_1_eee_data():
    """
    示例1: 经济-环境-效能（EEE）数据采集
    
    展示如何使用EEE数据模块：
    1. 实时模拟长春当地电价（峰谷时段）
    2. 碳排放因子（能源结构、碳税）
    3. 数据传输合规性权重（数据敏感度、数据驻留要求）
    
    长春当地数据特征：
    - 电力: 峰时段 (8:00-12:00, 18:00-22:00) 电价为谷时2倍
    - 能源结构: 煤炭占比较高（东北冬季供暖），但可再生能源比例逐年上升
    - 数据合规: 工作日9:00-17:00为高敏感度时段
    """
    print("\n" + "="*70)
    print("示例1: 经济-环境-效能（EEE）数据采集模块")
    print("="*70)
    
    if not HAS_EEE_DATA:
        print("\n⚠️  EEE数据模块未安装，跳过此示例")
        return None
    
    print("\n核心功能:")
    print("  • 实时模拟长春当地电价（峰谷时段）")
    print("  • 碳排放因子（考虑能源结构、碳税）")
    print("  • 数据传输合规性权重（数据敏感度、数据驻留要求）")
    print("  • 整合为统一的EEE状态向量")
    
    print("\n长春当地数据特征:")
    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │  长春市电力特征 (典型工业用电)                                    │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  峰谷时段划分 (吉林省电网):                                       │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  峰时段 (Peak):  08:00 - 12:00, 18:00 - 22:00             ││
    │  │  谷时段 (Off-peak): 22:00 - 08:00 (次日)                   ││
    │  │  平时段 (Mid):    12:00 - 18:00                             ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    │  电价模拟:                                                         │
    │  • 基础电价: 0.45 元/kWh (谷时段)                                │
    │  • 峰时段电价: 0.90 元/kWh (2倍)                                │
    │  • 平时段电价: 0.60 元/kWh                                       │
    │                                                                   │
    ├─────────────────────────────────────────────────────────────────┤
    │  长春市能源结构 (东北电网典型特征)                                │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  基础配置:                                                         │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  煤炭 (Coal):        55% (冬季供暖期↑至70%)                ││
    │  │  天然气 (Gas):       15%                                     ││
    │  │  核能 (Nuclear):     10% (红沿河核电站等)                   ││
    │  │  水电 (Hydro):       10% (丰满水电站等)                      ││
    │  │  风电 (Wind):         7% (白城、松原风电场)                 ││
    │  │  光伏 (Solar):        3% (分布式光伏)                        ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    │  碳排放强度 (g CO2/kWh):                                          │
    │  • 煤炭: 820 g CO2/kWh (最高)                                   │
    │  • 天然气: 490 g CO2/kWh                                         │
    │  • 核能: 12 g CO2/kWh (最低)                                    │
    │  • 可再生能源: 0-50 g CO2/kWh                                    │
    │                                                                   │
    ├─────────────────────────────────────────────────────────────────┤
    │  数据合规性要求                                                    │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  数据敏感度等级动态变化:                                          │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  工作日 (周一至周五) 09:00-17:00:                            ││
    │  │    → 高敏感度时段 (HIGH)                                      ││
    │  │    → 数据驻留要求: 严格 (数据必须留存在中国大陆)             ││
    │  │                                                                 ││
    │  │  其他时段:                                                      ││
    │  │    → 中低敏感度时段 (MEDIUM/LOW)                              ││
    │  │    → 数据驻留要求: 相对宽松                                   ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.eee_data.region = "changchun"
    config.eee_data.update_interval_ms = 5000
    config.eee_data.base_electricity_price = 0.45
    config.eee_data.peak_price_multiplier = 2.0
    config.eee_data.base_carbon_intensity = 480
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 初始化EEE数据管理器")
    print("  模拟长春当地的实时数据采集")
    
    print("\n步骤2: 获取当前电价信息")
    print("  电价会根据当前时间自动调整峰谷时段")
    
    current_time = datetime.now()
    print(f"\n  当前时间: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    hour = current_time.hour
    is_peak = (8 <= hour < 12) or (18 <= hour < 22)
    is_offpeak = hour < 8 or hour >= 22
    is_mid = 12 <= hour < 18
    
    if is_peak:
        period = "峰时段 (Peak)"
        price = 0.90
    elif is_offpeak:
        period = "谷时段 (Off-peak)"
        price = 0.45
    else:
        period = "平时段 (Mid)"
        price = 0.60
    
    print(f"  当前时段: {period}")
    print(f"  当前电价: {price:.2f} 元/kWh")
    
    price_data = engine.get_electricity_price()
    if price_data:
        print(f"\n  详细电价信息:")
        print(f"    • 基础电价: {price_data.base_price:.2f} 元/kWh")
        print(f"    • 峰时段乘数: {price_data.peak_multiplier}x")
        print(f"    • 价格趋势: {'上升' if price_data.trend > 0 else '下降' if price_data.trend < 0 else '平稳'}")
        print(f"    • 价格波动率: {price_data.volatility:.3f}")
    
    print("\n步骤3: 获取碳排放信息")
    print("  碳排放强度基于当前能源结构动态计算")
    
    carbon_info = engine.get_carbon_emission_info()
    if carbon_info:
        print(f"\n  当前碳排放信息:")
        print(f"    • 碳排放强度: {carbon_info.carbon_intensity:.1f} g CO2/kWh")
        print(f"    • 可再生能源占比: {carbon_info.renewable_ratio * 100:.1f}%")
        print(f"    • 碳税成本: {carbon_info.carbon_tax:.4f} 元/kWh")
        print(f"    • 碳强度趋势: {'上升' if carbon_info.trend > 0 else '下降' if carbon_info.trend < 0 else '平稳'}")
        
        print("\n  能源结构模拟 (东北电网典型配置):")
        print(f"    • 煤炭: 55% (冬季↑至70%) - 高碳排放")
        print(f"    • 天然气: 15% - 中碳排放")
        print(f"    • 核能: 10% - 低碳排放")
        print(f"    • 水电: 10% - 零碳排放")
        print(f"    • 风电: 7% - 零碳排放")
        print(f"    • 光伏: 3% - 零碳排放")
    
    print("\n步骤4: 获取合规性信息")
    print("  数据敏感度根据当前时间动态调整")
    
    compliance_info = engine.get_compliance_info()
    if compliance_info:
        print(f"\n  当前合规性信息:")
        print(f"    • 数据敏感度等级: {compliance_info.data_sensitivity.name}")
        print(f"    • 数据驻留要求: {'严格' if compliance_info.data_residency_required else '宽松'}")
        print(f"    • 跨境传输允许: {'是' if compliance_info.cross_border_allowed else '否'}")
        print(f"    • 合规惩罚系数: {compliance_info.compliance_penalty:.2f}")
        
        weekday = current_time.weekday()
        work_hour = 9 <= hour < 17
        is_workday = weekday < 5
        
        if is_workday and work_hour:
            print("\n  ⚠️  当前为工作日工作时段 (9:00-17:00)")
            print("      数据敏感度较高，数据驻留要求严格")
            print("      跨境数据传输受到限制")
        else:
            print("\n  ℹ️  当前为非工作时段")
            print("      数据敏感度相对较低")
    
    print("\n步骤5: 获取完整EEE状态")
    print("  整合经济、环境、合规三类数据为统一状态")
    
    eee_state = engine.get_current_eee_state()
    if eee_state:
        print(f"\n  EEE状态摘要:")
        print(f"    • 状态时间戳: {eee_state.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"    • 状态向量维度: {len(eee_state.to_vector())} 维")
        
        print("\n  经济特征 (6维):")
        eco = eee_state.economic_features
        print(f"    • 电价(归一化): {eco.price_norm:.4f}")
        print(f"    • 峰时标识: {eco.is_peak}")
        print(f"    • 谷时标识: {eco.is_offpeak}")
        print(f"    • 平电标识: {eco.is_mid}")
        print(f"    • 电价趋势: {eco.trend_norm:.4f}")
        print(f"    • 电价波动率: {eco.volatility_norm:.4f}")
        
        print("\n  环境特征 (4维):")
        env = eee_state.environmental_features
        print(f"    • 碳强度(归一化): {env.carbon_intensity_norm:.4f}")
        print(f"    • 可再生能源占比: {env.renewable_ratio_norm:.4f}")
        print(f"    • 碳税(归一化): {env.carbon_tax_norm:.4f}")
        print(f"    • 碳强度趋势: {env.trend_norm:.4f}")
        
        print("\n  合规特征 (6维):")
        comp = eee_state.compliance_features
        print(f"    • 数据敏感度(归一化): {comp.sensitivity_norm:.4f}")
        print(f"    • 数据驻留要求: {comp.residency_required}")
        print(f"    • 跨境传输允许: {comp.cross_border_allowed}")
        print(f"    • 合规惩罚系数: {comp.penalty_norm:.4f}")
        print(f"    • 合规要求强度: {comp.stringency_norm:.4f}")
        print(f"    • 历史违规次数: {comp.violations_norm:.4f}")
        
        print("\n步骤6: 计算全生命周期成本示例")
        print("  全生命周期成本 = 经济成本 + 环境成本 + 合规成本")
        
        estimated_cost = engine.calculate_estimated_cost(
            energy_consumption_kwh=10.0,
            estimated_runtime_hours=2.0,
            data_sensitivity_level="MEDIUM",
            is_cross_border=False,
        )
        
        print(f"\n  假设任务参数:")
        print(f"    • 能耗: 10 kWh")
        print(f"    • 预计运行时间: 2小时")
        print(f"    • 数据敏感度: MEDIUM")
        print(f"    • 是否跨境传输: 否")
        
        print(f"\n  预估全生命周期成本:")
        print(f"    • 经济成本: {estimated_cost.get('economic_cost', 0):.4f} 元")
        print(f"    • 环境成本: {estimated_cost.get('environmental_cost', 0):.4f} 元")
        print(f"    • 合规成本: {estimated_cost.get('compliance_cost', 0):.4f} 元")
        print(f"    • 总成本: {estimated_cost.get('total_cost', 0):.4f} 元")
        
        print("""
    全生命周期成本计算公式:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  经济成本 = 电价 × 能耗 × 运行时间                               │
    │          = 实时电价的波动影响                                     │
    │                                                                   │
    │  环境成本 = 碳排放强度 × 能耗 × 碳税                             │
    │          = 能源结构变化的影响                                     │
    │                                                                   │
    │  合规成本 = 数据敏感度 × 违规风险 × 惩罚系数                     │
    │          = 数据驻留要求的影响                                     │
    │                                                                   │
    │  总成本 = 经济成本 + 环境成本 + 合规成本                         │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
        """)
    
    print("\n步骤7: 获取EEE数据统计")
    eee_stats = engine.get_eee_statistics()
    if eee_stats:
        print(f"\n  EEE数据统计:")
        print(f"    • 数据点总数: {eee_stats.get('total_data_points', 0)}")
        print(f"    • 平均电价: {eee_stats.get('avg_price', 0):.4f} 元/kWh")
        print(f"    • 平均碳强度: {eee_stats.get('avg_carbon_intensity', 0):.1f} g CO2/kWh")
    
    return engine


# ============================================================================
# 示例2: 强化学习算力编排决策
# ============================================================================

def example_2_rl_orchestration():
    """
    示例2: 强化学习算力编排决策
    
    展示如何使用强化学习进行智能算力编排：
    1. 27维状态空间（经济6 + 环境4 + 合规6 + 硬件7 + 问题4）
    2. 4维动作空间（经典CPU、量子协处理器、混合执行、延迟执行）
    3. 动态奖励函数，在线学习调整权重
    4. 对比启发式策略与强化学习策略的差异
    
    核心创新：
    - 不再仅依赖问题规模进行决策
    - 整合经济、环境、合规多维度因素
    - 通过在线学习持续优化决策策略
    """
    print("\n" + "="*70)
    print("示例2: 强化学习算力编排决策")
    print("="*70)
    
    if not HAS_RL_ORCHESTRATION:
        print("\n⚠️  RL编排模块未安装，跳过此示例")
        return None
    
    print("\n核心功能:")
    print("  • 27维状态空间（经济6 + 环境4 + 合规6 + 硬件7 + 问题4）")
    print("  • 4维动作空间（经典CPU、量子协处理器、混合执行、延迟执行）")
    print("  • 动态奖励函数，在线学习调整权重")
    print("  • Stable-Baselines3 支持 (PPO, DQN, A2C, SAC)")
    print("  • 启发式后备策略（当SB3不可用时）")
    
    print("\n与传统方法对比:")
    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │  传统方法 (阈值路由)                                              │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  if num_variables > threshold:                                   │
    │      卸载到量子协处理器                                           │
    │  else:                                                            │
    │      经典CPU执行                                                  │
    │                                                                   │
    │  ❌ 问题:                                                        │
    │    • 仅考虑问题规模，忽略多维成本因素                            │
    │    • 电价很高时，量子加速可能得不偿失                            │
    │    • 碳排放很高时，应该优先使用低碳能源                          │
    │    • 数据敏感时，应该优先考虑数据驻留要求                        │
    │                                                                   │
    ├─────────────────────────────────────────────────────────────────┤
    │  新方法 (EEE + RL多目标优化)                                      │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                   │
    │  决策 = f(经济状态, 环境状态, 合规状态, 硬件状态, 问题特征)    │
    │                                                                   │
    │  状态空间 (27维):                                                 │
    │  ┌────────┬────────┬────────┬────────┬────────┐                │
    │  │  经济  │  环境  │  合规  │  硬件  │  问题  │                │
    │  │ 6维   │ 4维   │ 6维   │ 7维   │ 4维   │                │
    │  └────────┴────────┴────────┴────────┴────────┘                │
    │                                                                   │
    │  动作空间 (4维):                                                  │
    │  ┌──────────┬──────────┬──────────┬──────────┐                 │
    │  │ 经典CPU  │量子协处理│混合执行  │延迟执行  │                 │
    │  │ (0)     │ 器(1)   │ (2)     │ (3)     │                 │
    │  └──────────┴──────────┴──────────┴──────────┘                 │
    │                                                                   │
    │  ✅ 优势:                                                        │
    │    • 考虑全生命周期成本（经济+环境+合规）                        │
    │    • 电价高峰时可能选择延迟执行                                  │
    │    • 碳排放高时可能选择更低碳的执行方式                          │
    │    • 数据敏感时严格遵守数据驻留要求                              │
    │    • 在线学习，越用越准                                          │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.eee_data.region = "changchun"
    config.rl_orchestration.algorithm = "PPO"
    config.rl_orchestration.learning_rate = 3e-4
    config.rl_orchestration.gamma = 0.99
    config.rl_orchestration.gae_lambda = 0.95
    config.rl_orchestration.clip_range = 0.2
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 初始化强化学习编排系统")
    print(f"  算法: {config.rl_orchestration.algorithm}")
    print(f"  学习率: {config.rl_orchestration.learning_rate}")
    print(f"  折扣因子 (gamma): {config.rl_orchestration.gamma}")
    
    if HAS_STABLE_BASELINES:
        print("\n  ✓ Stable-Baselines3 已安装，将使用真实RL代理")
    else:
        print("\n  ℹ️ Stable-Baselines3 未安装，将使用启发式后备策略")
    
    print("\n步骤2: 查看当前编排权重配置")
    print("  权重决定各维度成本在奖励函数中的重要性")
    
    weights = engine.get_orchestration_weights()
    if weights:
        print(f"\n  当前权重配置:")
        print(f"    • 经济成本权重: {weights.economic_weight:.2f} ({weights.economic_weight*100:.0f}%)")
        print(f"    • 环境成本权重: {weights.environmental_weight:.2f} ({weights.environmental_weight*100:.0f}%)")
        print(f"    • 合规成本权重: {weights.compliance_weight:.2f} ({weights.compliance_weight*100:.0f}%)")
        print(f"    • 效能权重: {weights.efficiency_weight:.2f} ({weights.efficiency_weight*100:.0f}%)")
        
        print("""
    权重动态调整机制:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  基于实时数据的动量梯度更新:                                      │
    │                                                                   │
    │  当电价上升时:                                                    │
    │    经济权重 ↑ (更关注成本节约)                                   │
    │    → 可能选择延迟执行到电价较低时段                              │
    │                                                                   │
    │  当碳排放强度上升时:                                              │
    │    环境权重 ↑ (更关注环境友好)                                   │
    │    → 可能选择更低碳的执行方式                                    │
    │                                                                   │
    │  当数据敏感度上升时:                                              │
    │    合规权重 ↑ (更关注数据安全)                                   │
    │    → 严格遵守数据驻留要求                                        │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
        """)
    
    print("\n步骤3: 模拟不同场景下的智能编排决策")
    print("  演示在不同EEE状态下，系统如何做出最优决策")
    
    scenarios = [
        {
            "name": "场景1: 峰时段高电价",
            "description": "当前处于峰时段，电价是谷时的2倍",
            "num_variables": 50,
            "expected_strategy": "可能选择延迟执行到谷时段，或使用更节能的经典CPU",
        },
        {
            "name": "场景2: 谷时段低电价",
            "description": "当前处于谷时段，电价较低",
            "num_variables": 100,
            "expected_strategy": "可以选择量子协处理器以获得更好性能",
        },
        {
            "name": "场景3: 高敏感度数据",
            "description": "工作日工作时段，数据敏感度高",
            "num_variables": 30,
            "expected_strategy": "严格遵守数据驻留要求，避免跨境传输",
        },
        {
            "name": "场景4: 高碳排放时段",
            "description": "能源结构中煤炭比例较高，碳排放强度大",
            "num_variables": 80,
            "expected_strategy": "可能选择延迟执行或使用更低碳的执行方式",
        },
    ]
    
    print(f"\n{'场景':<25} {'变量数':<8} {'决策结果':<20} {'推荐执行方式'}")
    print("-" * 80)
    
    for scenario in scenarios:
        result = engine.orchestrate_task(
            num_variables=scenario["num_variables"],
            num_objectives=2,
            num_constraints=5,
            problem_type="continuous",
            use_rl=True,
        )
        
        if result:
            backend = result.get('recommended_backend', 'UNKNOWN')
            backend_name = {
                'CLASSICAL': '经典CPU',
                'QUANTUM': '量子协处理器',
                'HYBRID': '混合执行',
                'DEFER': '延迟执行',
            }.get(backend, backend)
            
            recommendation = result.get('recommendation', '')
            print(f"{scenario['name']:<25} {scenario['num_variables']:<8} {backend_name:<20}")
            print(f"{'':<25} {'':<8} {'预期策略':<20} {scenario['expected_strategy']}")
            print()
    
    print("\n步骤4: 详细查看一个决策结果")
    
    sample_result = engine.orchestrate_task(
        num_variables=60,
        num_objectives=3,
        num_constraints=10,
        problem_type="combinatorial",
        use_rl=True,
    )
    
    if sample_result:
        print(f"\n  决策结果详情:")
        print(f"    • 推荐后端: {sample_result.get('recommended_backend', 'N/A')}")
        print(f"    • 置信度: {sample_result.get('confidence', 0):.2f}")
        
        cost_breakdown = sample_result.get('cost_breakdown', {})
        if cost_breakdown:
            print(f"\n    • 成本分析:")
            print(f"      - 经济成本: {cost_breakdown.get('economic', 0):.4f} 元")
            print(f"      - 环境成本: {cost_breakdown.get('environmental', 0):.4f} 元")
            print(f"      - 合规成本: {cost_breakdown.get('compliance', 0):.4f} 元")
            print(f"      - 总成本: {cost_breakdown.get('total', 0):.4f} 元")
        
        recommendation = sample_result.get('recommendation', '')
        if recommendation:
            print(f"\n    • 推荐理由: {recommendation}")
    
    print("\n步骤5: 演示动态权重调整")
    print("  模拟电价上升，观察权重变化")
    
    original_weights = engine.get_orchestration_weights()
    if original_weights:
        original_eco = original_weights.economic_weight
        print(f"\n  调整前经济权重: {original_eco:.2f}")
        
        engine.update_orchestration_weights(
            economic_weight=0.50,
            environmental_weight=0.20,
            compliance_weight=0.15,
            efficiency_weight=0.15,
        )
        
        updated_weights = engine.get_orchestration_weights()
        if updated_weights:
            print(f"  调整后经济权重: {updated_weights.economic_weight:.2f}")
            print(f"\n  新权重配置:")
            print(f"    • 经济: {updated_weights.economic_weight:.2f}")
            print(f"    • 环境: {updated_weights.environmental_weight:.2f}")
            print(f"    • 合规: {updated_weights.compliance_weight:.2f}")
            print(f"    • 效能: {updated_weights.efficiency_weight:.2f}")
    
    print("\n步骤6: 获取RL编排统计")
    rl_stats = engine.get_rl_orchestration_statistics()
    if rl_stats:
        print(f"\n  RL编排统计:")
        print(f"    • 决策总数: {rl_stats.get('total_decisions', 0)}")
        print(f"    • 训练步数: {rl_stats.get('training_steps', 0)}")
        print(f"    • 平均奖励: {rl_stats.get('avg_reward', 0):.4f}")
    
    return engine


# ============================================================================
# 示例3: 完整的端到端优化流程
# ============================================================================

def example_3_end_to_end():
    """
    示例3: 完整的端到端优化流程
    
    展示EEE数据 + RL编排如何协同工作：
    1. 收集实时EEE状态（电价、碳排放、合规性）
    2. 基于EEE状态做出智能编排决策
    3. 执行优化任务（HQAS或经典EA）
    4. 记录执行性能，用于在线学习
    5. 动态调整奖励函数权重
    
    这实现了从"加速比预测"到"全生命周期成本最优"的战略升级
    """
    print("\n" + "="*70)
    print("示例3: 完整的端到端优化流程")
    print("="*70)
    
    config = Configuration()
    
    config.eee_data.region = "changchun"
    config.eee_data.base_electricity_price = 0.45
    config.eee_data.peak_price_multiplier = 2.0
    
    config.rl_orchestration.algorithm = "PPO"
    
    config.hqas.use_hqas_instead_of_qaoa = True
    config.hqas.num_qubits = 4
    config.hqas.use_quantum_mutation = True
    
    engine = ApeironEngine(config)
    
    print("\n核心创新点:")
    print("  • 从单纯的'加速比预测'向'全生命周期成本最优'战略升级")
    print("  • 不仅问'算得快不快'，更问'算得划不划算'")
    print("  • 整合经济、环境、合规多维度成本")
    print("  • 在线学习，持续优化决策策略")
    
    print("""
    战略升级示意:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                                                                          │
    │  传统目标: 加速比最大化 (Maximize Speedup)                              │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │                                                                   │   │
    │  │  加速比 = 经典运行时间 / 量子运行时间                            │   │
    │  │                                                                   │   │
    │  │  ❌ 问题:                                                        │   │
    │  │    • 忽略了电力成本                                              │   │
    │  │    • 忽略了环境成本 (碳排放)                                     │   │
    │  │    • 忽略了合规成本 (数据安全)                                   │   │
    │  │    • "快" 不一定 "划算"                                          │   │
    │  │                                                                   │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  新目标: 全生命周期成本最小化 (Minimize Total Cost of Ownership)      │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │                                                                   │   │
    │  │  全生命周期成本 = 经济成本 + 环境成本 + 合规成本                 │   │
    │  │                                                                   │   │
    │  │  经济成本 = 电价 × 能耗 × 运行时间                               │   │
    │  │  环境成本 = 碳排放强度 × 能耗 × 碳税                             │   │
    │  │  合规成本 = 数据敏感度 × 违规风险 × 惩罚系数                     │   │
    │  │                                                                   │   │
    │  │  ✅ 优势:                                                        │   │
    │  │    • 考虑了所有相关成本因素                                      │   │
    │  │    • 电价高峰时可能选择延迟执行                                  │   │
    │  │    • 碳排放高时可能选择更低碳的方式                              │   │
    │  │    • 数据敏感时优先考虑数据安全                                  │   │
    │  │    • 真正的"划算"决策                                            │   │
    │  │                                                                   │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)
    
    print("\n步骤1: 获取当前EEE状态")
    print("  收集实时经济、环境、合规数据")
    
    eee_state = engine.get_current_eee_state()
    if eee_state:
        print(f"\n  当前EEE状态摘要:")
        print(f"    • 电价: {'峰时段' if eee_state.economic_features.is_peak else '谷时段/平时段'}")
        print(f"    • 碳强度: {eee_state.environmental_features.carbon_intensity_norm:.4f} (归一化)")
        print(f"    • 数据敏感度: {eee_state.compliance_features.sensitivity_norm:.4f} (归一化)")
    
    print("\n步骤2: 定义优化问题")
    print("  使用经典的多峰测试函数（Rastrigin函数）")
    
    def rastrigin_function(x: np.ndarray) -> float:
        """Rastrigin函数 - 经典多峰优化测试函数"""
        A = 10
        n = len(x)
        return A * n + sum([(xi ** 2 - A * np.cos(2 * np.pi * xi)) for xi in x])
    
    print("""
    Rastrigin 函数:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  f(x) = 10·n + Σ(x_i² - 10·cos(2πx_i))                         │
    │                                                                   │
    │  特点:                                                            │
    │  • 1个全局最优 (x=0, f=0)                                        │
    │  • O(2^n) 个局部最优                                             │
    │  • 适合测试算法的全局搜索能力                                    │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    print("\n步骤3: 智能编排决策")
    print("  基于EEE状态决定最优执行方式")
    
    orchestration_result = engine.orchestrate_task(
        num_variables=20,
        num_objectives=1,
        num_constraints=0,
        problem_type="continuous",
        use_rl=True,
    )
    
    if orchestration_result:
        backend = orchestration_result.get('recommended_backend', 'UNKNOWN')
        print(f"\n  编排决策结果:")
        print(f"    • 推荐执行方式: {backend}")
        print(f"    • 置信度: {orchestration_result.get('confidence', 0):.2f}")
        
        cost_breakdown = orchestration_result.get('cost_breakdown', {})
        if cost_breakdown:
            print(f"\n    • 预期成本分析:")
            print(f"      - 经济成本: {cost_breakdown.get('economic', 0):.4f} 元")
            print(f"      - 环境成本: {cost_breakdown.get('environmental', 0):.4f} 元")
            print(f"      - 合规成本: {cost_breakdown.get('compliance', 0):.4f} 元")
            print(f"      - 总成本: {cost_breakdown.get('total', 0):.4f} 元")
        
        recommendation = orchestration_result.get('recommendation', '')
        if recommendation:
            print(f"\n    • 推荐理由: {recommendation}")
    
    print("\n步骤4: 执行优化任务")
    print("  根据编排决策选择合适的求解器")
    
    start_time = time.time()
    
    result = engine.solve_with_hqas(
        fitness_function=rastrigin_function,
        num_variables=10,
        num_generations=30,
        bounds=[(-5.12, 5.12)] * 10,
        use_surrogate_for_routing=True,
    )
    
    execution_time = time.time() - start_time
    
    if result:
        print(f"\n  优化执行完成!")
        print(f"    • 使用求解器: {result.get('solver', 'Unknown')}")
        print(f"    • 最优适应度: {result.get('best_fitness', float('inf')):.6f}")
        print(f"    • 执行时间: {execution_time:.3f} 秒")
        
        hqas_stats = result.get('hqas_statistics', {})
        if hqas_stats:
            print(f"\n    • HQAS统计:")
            print(f"      - 量子变异次数: {hqas_stats.get('quantum_mutation_count', 0)}")
            print(f"      - 量子选择次数: {hqas_stats.get('quantum_selection_count', 0)}")
    
    print("\n步骤5: 计算实际全生命周期成本")
    print("  基于实际执行数据计算")
    
    estimated_energy_kwh = execution_time * 0.1
    actual_cost = engine.calculate_estimated_cost(
        energy_consumption_kwh=estimated_energy_kwh,
        estimated_runtime_hours=execution_time / 3600,
        data_sensitivity_level="MEDIUM",
        is_cross_border=False,
    )
    
    if actual_cost:
        print(f"\n  实际全生命周期成本:")
        print(f"    • 经济成本: {actual_cost.get('economic_cost', 0):.6f} 元")
        print(f"    • 环境成本: {actual_cost.get('environmental_cost', 0):.6f} 元")
        print(f"    • 合规成本: {actual_cost.get('compliance_cost', 0):.6f} 元")
        print(f"    • 总成本: {actual_cost.get('total_cost', 0):.6f} 元")
    
    print("\n步骤6: 记录执行性能（在线学习）")
    print("  这些数据将用于后续的RL代理训练")
    
    engine.record_quantum_performance(
        actual_speedup=5.2,
        actual_overhead_ms=30.0,
        actual_quantum_runtime_ms=execution_time * 1000,
        actual_classical_runtime_ms=execution_time * 1000 * 5.2,
    )
    
    print("  ✓ 已记录性能数据")
    print("  这些数据将用于:")
    print("    • RL代理的在线学习")
    print("    • 奖励函数权重的动态调整")
    print("    • 未来决策的优化")
    
    print("\n步骤7: 获取系统统计")
    
    surrogate_stats = engine.get_surrogate_statistics()
    eee_stats = engine.get_eee_statistics()
    rl_stats = engine.get_rl_orchestration_statistics()
    hqas_stats = engine.get_hqas_statistics()
    
    print(f"\n  系统统计摘要:")
    print(f"    • 代理模型预测次数: {surrogate_stats.get('total_predictions', 0)}")
    print(f"    • EEE数据点数量: {eee_stats.get('total_data_points', 0)}")
    print(f"    • RL决策次数: {rl_stats.get('total_decisions', 0)}")
    print(f"    • HQAS量子变异启用: {hqas_stats.get('use_quantum_mutation', False)}")
    
    print("""
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                          战略升级总结                                      │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  从"加速比预测"到"全生命周期成本最优"                                    │
    │                                                                          │
    │  传统思维:                                                               │
    │  "量子加速比是5倍，所以应该用量子"                                       │
    │                                                                          │
    │  新思维 (EEE + RL):                                                      │
    │  "量子加速比是5倍，但现在电价是谷时的2倍，碳排放强度也很高"             │
    │  "数据敏感度是HIGH，数据驻留要求严格"                                   │
    │  "综合考虑，应该延迟到谷时段执行，或者使用经典CPU"                       │
    │                                                                          │
    │  核心转变:                                                               │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │                                                                   │   │
    │  │  旧: 单目标优化 (Maximize Speedup)                              │   │
    │  │  新: 多目标优化 (Minimize Economic + Environmental + Compliance)│   │
    │  │                                                                   │   │
    │  │  旧: 静态阈值决策                                                │   │
    │  │  新: 动态RL决策 (Online Learning)                                │   │
    │  │                                                                   │   │
    │  │  旧: "算得快不快"                                                │   │
    │  │  新: "算得划不划算"                                              │   │
    │  │                                                                   │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)
    
    return engine


# ============================================================================
# 主函数
# ============================================================================

def main():
    """
    主函数 - 运行所有示例
    """
    print("="*70)
    print("Apeiron v1.4.0: 多维效用驱动的自适应算力编排引擎")
    print("="*70)
    
    print("""
    本示例演示 Apeiron 系统 v1.4.0 的两大核心创新:

    1. EEE多目标优化框架 (Economic-Environmental-Efficiency)
       - 长春当地实时电价模拟（峰谷时段）
       - 碳排放因子（能源结构、碳税）
       - 数据传输合规性权重（数据敏感度、数据驻留要求）

    2. 强化学习算力编排引擎
       - 27维状态空间
       - 4维动作空间
       - 动态奖励函数，在线学习调整权重

    战略目标:
    - 从单纯的"加速比预测"向"全生命周期成本最优"战略升级
    - 不仅能预测"算得快不快"，更能决策"算得划不划算"
    """)
    
    print("\n" + "="*70)
    print("模块可用性检查")
    print("="*70)
    
    print(f"\n  EEE数据模块: {'✓ 可用' if HAS_EEE_DATA else '✗ 不可用'}")
    print(f"  RL编排模块: {'✓ 可用' if HAS_RL_ORCHESTRATION else '✗ 不可用'}")
    print(f"  Stable-Baselines3: {'✓ 已安装' if HAS_STABLE_BASELINES else 'ℹ️ 未安装（将使用启发式策略）'}")
    
    engine1 = example_1_eee_data()
    engine2 = example_2_rl_orchestration()
    engine3 = example_3_end_to_end()
    
    print("\n" + "="*70)
    print("示例运行完成")
    print("="*70)
    
    print("""
    总结:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                                                                          │
    │  已完成的功能演示:                                                       │
    │                                                                          │
    │  1. EEE数据采集模块                                                      │
    │     ✓ 长春当地实时电价模拟（峰谷时段）                                  │
    │     ✓ 碳排放因子计算（考虑能源结构）                                    │
    │     ✓ 数据合规性权重动态调整                                            │
    │     ✓ 全生命周期成本计算                                                │
    │                                                                          │
    │  2. 强化学习编排引擎                                                     │
    │     ✓ 27维状态空间设计                                                  │
    │     ✓ 4维动作空间设计                                                   │
    │     ✓ 动态奖励函数（权重在线调整）                                      │
    │     ✓ Stable-Baselines3 支持                                            │
    │     ✓ 启发式后备策略                                                    │
    │                                                                          │
    │  3. 端到端优化流程                                                       │
    │     ✓ EEE状态收集                                                       │
    │     ✓ 智能编排决策                                                       │
    │     ✓ 优化任务执行                                                       │
    │     ✓ 性能记录（在线学习）                                               │
    │                                                                          │
    │  战略升级:                                                               │
    │     ✓ 从"加速比预测"到"全生命周期成本最优"                             │
    │     ✓ 从"算得快不快"到"算得划不划算"                                   │
    │     ✓ 整合经济、环境、合规多维度优化                                    │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)


if __name__ == "__main__":
    main()
