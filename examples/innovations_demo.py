"""
Apeiron 系统三大创新点综合示例
================================

本示例展示 Apeiron 系统的三个新增创新功能：

1. 数字孪生实时映射接口 (Digital Twin Real-time Mapping Interface)
   - 与物理世界传感器(IoT)的实时数据流对接
   - 根据实际运行数据动态修正物理模型参数
   - 磨损预测与组件健康状态监控
   - 实现"虚实共生"的实时优化

2. 因果推理约束生成器 (Causal Inference Constraint Generator)
   - 基于大语言模型(LLM)的因果推理
   - 自动检测局部最优和约束冲突
   - 智能生成新约束或改写目标函数
   - 实现设计逻辑的自我进化

3. 量子-经典混合计算加速层 (Quantum-Classical Hybrid Computing Layer)
   - 量子退火和QAOA算法加速组合优化
   - 量子启发式进化算子
   - 自适应任务卸载决策
   - 解决超大规模设计变量的算力瓶颈

架构总览:
```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Apeiron 系统架构                                │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    │
│  │   数字孪生接口   │    │  因果推理模块   │    │   量子计算层    │    │
│  │  Digital Twin   │    │ Causal Reasoning│    │ Quantum Layer   │    │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘    │
│           │                      │                      │              │
│           └──────────────────────┼──────────────────────┘              │
│                                  │                                     │
│                                  ▼                                     │
│                    ┌─────────────────────┐                              │
│                    │   核心优化引擎       │                              │
│                    │  PINN + NSGA-III    │                              │
│                    └─────────────────────┘                              │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```
"""

import numpy as np
import time
import sys
import os
from typing import Dict, List, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron import (
    ApeironEngine,
    Configuration,
    ExecutionResult,
)


# ============================================================================
# 示例1: 数字孪生实时映射接口
# ============================================================================

def example_1_digital_twin():
    """
    示例1: 数字孪生实时映射接口
    
    展示如何配置数字孪生系统，连接传感器数据流，并
    根据实时数据动态修正物理模型参数。
    """
    print("\n" + "="*70)
    print("示例1: 数字孪生实时映射接口 (Digital Twin Interface)")
    print("="*70)
    
    print("\n核心功能:")
    print("  • 与物理世界传感器(IoT)的实时数据流对接")
    print("  • 根据实际运行数据动态修正物理模型参数")
    print("  • 磨损预测与组件健康状态监控")
    print("  • 实现'虚实共生'的实时优化")
    
    print("\n架构示意:")
    print("""
    物理世界 (Physical World)
         │
         ▼ 传感器数据流
    ┌─────────────────────────────────────────┐
    │         数字孪生系统 (Digital Twin)      │
    │  ┌───────────┐  ┌───────────┐           │
    │  │ 数据采集层  │  │ 模型修正层  │           │
    │  │ (MQTT/WS) │  │ (参数更新)  │           │
    │  └───────────┘  └───────────┘           │
    │  ┌───────────┐  ┌───────────┐           │
    │  │ 健康监控   │  │ 磨损预测   │           │
    │  │ (状态评估) │  │ (寿命估算) │           │
    │  └───────────┘  └───────────┘           │
    └─────────────────────────────────────────┘
         │
         ▼ 动态参数更新
    PINN 物理模型 (Physics-informed NN)
    """)
    
    config = Configuration()
    
    config.digital_twin.data_buffer_size = 500
    config.digital_twin.update_interval_ms = 100.0
    config.digital_twin.enable_anomaly_detection = True
    config.digital_twin.wear_estimation_enabled = True
    config.digital_twin.temperature_compensation_enabled = True
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 配置数字孪生系统")
    
    sensor_configs = [
        {
            "adapter_type": "mock",
            "sensor_id": "temp_001",
            "sensor_type": "temperature",
            "base_value": 45.0,
            "noise_std": 2.0,
        },
        {
            "adapter_type": "mock",
            "sensor_id": "vib_001",
            "sensor_type": "vibration",
            "base_value": 0.5,
            "noise_std": 0.1,
        },
        {
            "adapter_type": "mock",
            "sensor_id": "press_001",
            "sensor_type": "pressure",
            "base_value": 101.3,
            "noise_std": 0.5,
        },
    ]
    
    success = engine.setup_digital_twin(
        sensor_configs=sensor_configs,
        auto_connect=True
    )
    
    print(f"  数字孪生配置{'成功' if success else '失败'}")
    print(f"  注册了 {len(sensor_configs)} 个传感器")
    
    print("\n步骤2: 定义组件磨损预测模型")
    engine.digital_twin_manager.register_component(
        component_id="bearing_001",
        initial_life_hours=10000.0,
        wear_rate_factor=1.0,
    )
    engine.digital_twin_manager.register_component(
        component_id="motor_001",
        initial_life_hours=20000.0,
        wear_rate_factor=0.8,
    )
    
    print("  注册了2个组件: bearing_001, motor_001")
    
    print("\n步骤3: 等待传感器数据采集 (3秒)...")
    time.sleep(3)
    
    twin_state = engine.get_digital_twin_state()
    if twin_state:
        print(f"\n数字孪生当前状态:")
        print(f"  时间戳: {twin_state.timestamp}")
        print(f"  健康评分: {twin_state.health_score:.2f}")
        print(f"  传感器读数数量: {len(twin_state.sensor_readings)}")
        
        for sensor_id, reading in twin_state.sensor_readings.items():
            print(f"    - {sensor_id}: {reading.value:.2f} (质量: {reading.quality.value})")
    
    print("\n步骤4: 获取修正后的模型参数 (虚实共生)")
    model_params = engine.get_model_parameters_from_sensors()
    print(f"  修正后的模型参数: {model_params}")
    
    print("\n步骤5: 获取组件健康状态")
    health_status = engine.get_component_health()
    print(f"  组件健康状态:")
    for component_id, health in health_status.items():
        print(f"    - {component_id}: {health*100:.1f}%")
    
    engine.disconnect_digital_twin()
    print("\n数字孪生连接已断开")
    
    return engine


# ============================================================================
# 示例2: 因果推理约束生成器
# ============================================================================

def example_2_causal_reasoning():
    """
    示例2: 因果推理约束生成器
    
    展示如何使用因果推理模块来诊断优化状态，
    并在需要时自动生成干预措施。
    """
    print("\n" + "="*70)
    print("示例2: 因果推理约束生成器 (Causal Inference Engine)")
    print("="*70)
    
    print("\n核心功能:")
    print("  • 基于大语言模型(LLM)的因果推理")
    print("  • 自动检测局部最优和约束冲突")
    print("  • 智能生成新约束或改写目标函数")
    print("  • 实现设计逻辑的自我进化")
    
    print("\n架构示意:")
    print("""
    优化状态 (Optimization Status)
         │
         ▼
    ┌─────────────────────────────────────────┐
    │         因果推理引擎 (Causal Reasoning)   │
    │  ┌─────────────────────────────────────┐  │
    │  │  ┌─────────┐    ┌─────────────────┐  │  │
    │  │  │ 诊断器   │───►│ LLM 接口层      │  │  │
    │  │  │ (状态分析)│    │ (OpenAI/Claude) │  │  │
    │  │  └─────────┘    └─────────────────┘  │  │
    │  │         │                │            │  │
    │  │         ▼                ▼            │  │
    │  │  ┌─────────────────────────────┐      │  │
    │  │  │      干预生成器              │      │  │
    │  │  │ • 添加约束                  │      │  │
    │  │  │ • 放松约束                  │      │  │
    │  │  │ • 改写目标函数              │      │  │
    │  │  │ • 调整权重                  │      │  │
    │  │  └─────────────────────────────┘      │  │
    │  └─────────────────────────────────────┘  │
    └─────────────────────────────────────────┘
         │
         ▼ 干预措施
    优化器调整 (Optimizer Adjustment)
    """)
    
    config = Configuration()
    config.causal_reasoning.llm_provider = "mock"
    config.causal_reasoning.enable_auto_intervention = True
    config.causal_reasoning.intervention_threshold = 0.7
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 初始化因果图")
    
    design_variables = [
        {"name": "thickness", "description": "材料厚度", "domain": (0.01, 0.1)},
        {"name": "diameter", "description": "管径", "domain": (0.05, 0.5)},
        {"name": "pressure", "description": "工作压力", "domain": (1.0, 10.0)},
    ]
    
    objectives = [
        {"name": "cost", "description": "成本最小化"},
        {"name": "efficiency", "description": "效率最大化"},
    ]
    
    constraints = [
        {"name": "stress_limit", "description": "应力上限约束"},
        {"name": "safety_factor", "description": "安全系数约束"},
    ]
    
    engine.setup_causal_reasoning(
        design_variables=design_variables,
        objectives=objectives,
        constraints=constraints,
    )
    
    print(f"  初始化了 {len(design_variables)} 个设计变量")
    print(f"  初始化了 {len(objectives)} 个目标函数")
    print(f"  初始化了 {len(constraints)} 个约束条件")
    
    print("\n步骤2: 模拟正常优化状态 (第10次迭代)")
    interventions = engine.diagnose_and_intervene(
        iteration=10,
        objective_values=[125.5, 0.85],
        constraint_violations={},
        pareto_front_size=15,
        convergence_rate=0.05,
        diversity_score=0.75,
        gradient_magnitude=0.02,
    )
    
    print(f"  当前设计阶段: {engine.get_design_phase()}")
    print(f"  生成的干预措施数量: {len(interventions)}")
    
    print("\n步骤3: 模拟陷入局部最优的状态 (第50次迭代)")
    print("  (梯度极小、多样性低、收敛停滞)")
    interventions = engine.diagnose_and_intervene(
        iteration=50,
        objective_values=[125.499, 0.85001],
        constraint_violations={},
        pareto_front_size=15,
        convergence_rate=0.0001,
        diversity_score=0.15,
        gradient_magnitude=0.00001,
    )
    
    print(f"  当前设计阶段: {engine.get_design_phase()}")
    print(f"  生成的干预措施数量: {len(interventions)}")
    
    for i, intv in enumerate(interventions):
        print(f"\n  干预措施 [{i+1}]:")
        print(f"    类型: {intv.intervention_type.value}")
        print(f"    描述: {intv.description[:80]}...")
        print(f"    推理: {intv.reasoning[:80]}...")
        print(f"    置信度: {intv.confidence:.2f}")
        
        if intv.generated_constraint:
            print(f"    生成约束:")
            print(f"      - 类型: {intv.generated_constraint.constraint_type.value}")
            print(f"      - 表达式: {intv.generated_constraint.expression}")
            print(f"      - 描述: {intv.generated_constraint.description}")
        
        if intv.rewritten_objective:
            print(f"    改写目标:")
            print(f"      - 新表达式: {intv.rewritten_objective.new_expression}")
    
    print("\n步骤4: 获取因果推理统计")
    stats = engine.get_causal_statistics()
    print(f"  LLM调用次数: {stats.get('llm_calls', 0)}")
    print(f"  生成的约束数量: {stats.get('interventions_applied', 0)}")
    
    return engine


# ============================================================================
# 示例3: 量子-经典混合计算加速层
# ============================================================================

def example_3_quantum_acceleration():
    """
    示例3: 量子-经典混合计算加速层
    
    展示如何使用量子计算加速组合优化问题，
    包括量子退火、QAOA算法和量子启发式进化算子。
    """
    print("\n" + "="*70)
    print("示例3: 量子-经典混合计算加速层 (Quantum Computing Layer)")
    print("="*70)
    
    print("\n核心功能:")
    print("  • 量子退火和QAOA算法加速组合优化")
    print("  • 量子启发式进化算子")
    print("  • 自适应任务卸载决策")
    print("  • 解决超大规模设计变量的算力瓶颈")
    
    print("\n架构示意:")
    print("""
    高维优化问题 (High-dimensional Problem)
         │
         ▼
    ┌─────────────────────────────────────────┐
    │         量子加速层 (Quantum Layer)       │
    │  ┌─────────────────────────────────────┐  │
    │  │         任务路由器 (Task Router)     │  │
    │  │  • 维度阈值判断                       │  │
    │  │  • 自适应卸载决策                      │  │
    │  └─────────────────────────────────────┘  │
    │                    │                       │
    │    ┌───────────────┼───────────────┐     │
    │    ▼               ▼               ▼       │
    │  ┌─────────┐  ┌─────────┐  ┌─────────┐  │
    │  │ 量子退火  │  │  QAOA   │  │  VQE    │  │
    │  │ (组合优化)│  │(近似优化)│  │(基态求解)│  │
    │  └─────────┘  └─────────┘  └─────────┘  │
    │    │               │               │       │
    │    └───────────────┼───────────────┘     │
    │                    ▼                       │
    │  ┌─────────────────────────────────────┐  │
    │  │      量子启发式进化算子               │  │
    │  │  • 量子引导变异                       │  │
    │  │  • 量子引导选择                       │  │
    │  │  • 量子加速帕累托搜索                 │  │
    │  └─────────────────────────────────────┘  │
    └─────────────────────────────────────────┘
         │
         ▼ 加速解
    经典优化器 (Classical Optimizer)
    """)
    
    config = Configuration()
    config.quantum_acceleration.backend = "simulator"
    config.quantum_acceleration.offload_strategy = "auto"
    config.quantum_acceleration.dimension_threshold = 5
    config.quantum_acceleration.population_threshold = 50
    config.quantum_acceleration.enable_quantum_mutation = True
    config.quantum_acceleration.quantum_mutation_probability = 0.3
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 检查量子计算后端可用性")
    print(f"  量子后端: {config.quantum_acceleration.backend}")
    print(f"  量子加速启用: {engine.quantum_accelerator.is_enabled() if engine.quantum_accelerator else False}")
    
    stats = engine.get_quantum_statistics()
    print(f"  量子统计: {stats}")
    
    print("\n步骤2: 定义高维优化问题 (10维)")
    
    def objective_function(x: np.ndarray) -> float:
        """Rastrigin 函数 - 经典测试函数"""
        A = 10
        n = len(x)
        return A * n + sum([(xi ** 2 - A * np.cos(2 * np.pi * xi)) for xi in x])
    
    print("""
    目标函数: Rastrigin 函数
    f(x) = A·n + Σ(x_i² - A·cos(2πx_i))
    
    特点:
    • 多峰函数，有大量局部最优
    • 全局最优在 x_i = 0 处，f(x) = 0
    • 适合测试优化算法的全局搜索能力
    """)
    
    print("\n步骤3: 用量子计算求解 (模拟后端)")
    print("  问题维度: 10")
    print("  算法: 量子退火 (Quantum Annealing)")
    
    result = engine.solve_with_quantum(
        objective_function=objective_function,
        problem_size=10,
        algorithm_type="annealing",
        iterations=50,
        num_layers=3,
    )
    
    if result and result.success:
        print(f"\n  ✓ 量子优化成功!")
        print(f"    最优值: {result.optimal_value:.6f}")
        print(f"    最优解: {result.optimal_solution}")
        print(f"    执行时间: {result.execution_time_seconds:.3f} 秒")
        print(f"    后端: {result.backend_used.value}")
    else:
        print(f"\n  ✗ 量子优化失败: {result.error_message if result else '未知错误'}")
    
    print("\n步骤4: 使用量子引导变异算子")
    print("  量子启发式变异利用量子叠加态特性引导搜索方向")
    
    parent = np.random.uniform(0, 1, 8)
    print(f"\n  父代个体: {parent}")
    
    offspring = engine.quantum_guided_mutation(
        parent=parent,
        mutation_rate=0.1
    )
    print(f"  量子引导变异后代: {offspring}")
    print(f"  变异差异: {np.abs(offspring - parent)}")
    
    print("\n步骤5: 使用量子引导选择算子")
    print("  量子振幅放大增加优秀个体的选择概率")
    
    population = [np.random.uniform(0, 1, 5) for _ in range(10)]
    fitnesses = [np.sum(ind ** 2) for ind in population]
    
    selected_indices = engine.quantum_guided_selection(
        population=population,
        fitnesses=fitnesses,
        num_select=3
    )
    print(f"\n  选择了 {len(selected_indices)} 个个体:")
    for idx in selected_indices:
        print(f"    个体 {idx}: fitness={fitnesses[idx]:.4f}")
    
    print("\n步骤6: 获取量子加速统计")
    stats = engine.get_quantum_statistics()
    print(f"  量子加速统计:")
    print(f"    后端: {stats.get('backend', 'N/A')}")
    print(f"    启用: {stats.get('enabled', False)}")
    
    return engine


# ============================================================================
# 示例4: 三大创新点融合演示
# ============================================================================

def example_4_integrated_demo():
    """
    示例4: 三大创新点融合演示
    
    展示三个模块如何协同工作，实现真正的
    "一键式"智能工程设计。
    """
    print("\n" + "="*70)
    print("示例4: 三大创新点融合演示 (Integrated Demo)")
    print("="*70)
    
    print("""
    融合架构示意:
    
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                         Apeiron 智能工程设计系统                          │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  ┌───────────────┐    ┌───────────────┐    ┌───────────────┐         │
    │  │  数字孪生      │    │  因果推理      │    │  量子计算      │         │
    │  │  (虚实共生)   │    │  (自我进化)   │    │  (算力突破)   │         │
    │  └───────┬───────┘    └───────┬───────┘    └───────┬───────┘         │
    │          │                    │                    │                    │
    │          │  传感器数据流       │  局部最优检测       │  高维搜索加速      │
    │          │  模型参数修正       │  约束冲突诊断       │  量子启发算子       │
    │          │  磨损健康监控       │  智能干预生成       │                    │
    │          │                    │                    │                    │
    │          └────────────────────┼────────────────────┘                    │
    │                               │                                         │
    │                               ▼                                         │
    │                    ┌─────────────────────┐                              │
    │                    │   核心优化引擎       │                              │
    │                    │  PINN + NSGA-III    │                              │
    │                    │                     │                              │
    │                    │  硬约束: 物理场方程  │                              │
    │                    │  软约束: 设计目标    │                              │
    │                    │  实时修正: 数字孪生  │                              │
    │                    │  自我进化: 因果推理  │                              │
    │                    │  算力突破: 量子计算  │                              │
    │                    └─────────────────────┘                              │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.digital_twin.update_interval_ms = 100.0
    config.digital_twin.enable_anomaly_detection = True
    
    config.causal_reasoning.llm_provider = "mock"
    config.causal_reasoning.enable_auto_intervention = True
    
    config.quantum_acceleration.backend = "simulator"
    config.quantum_acceleration.dimension_threshold = 10
    
    engine = ApeironEngine(config)
    
    print("\n融合系统初始化完成!")
    
    print("\n步骤1: 配置数字孪生系统")
    sensor_configs = [
        {
            "adapter_type": "mock",
            "sensor_id": "temp_001",
            "sensor_type": "temperature",
            "base_value": 50.0,
        },
        {
            "adapter_type": "mock",
            "sensor_id": "vib_001",
            "sensor_type": "vibration",
            "base_value": 0.8,
        },
    ]
    engine.setup_digital_twin(sensor_configs=sensor_configs)
    
    print("步骤2: 初始化因果推理引擎")
    engine.setup_causal_reasoning(
        design_variables=[
            {"name": "x1", "description": "设计变量1"},
            {"name": "x2", "description": "设计变量2"},
        ],
        objectives=[{"name": "cost", "description": "成本"}],
    )
    
    print("\n步骤3: 运行融合优化循环 (模拟)")
    print("  循环中: 数字孪生 → 因果推理 → 量子计算 → 核心优化")
    
    for iteration in range(5):
        print(f"\n  [迭代 {iteration+1}/5]")
        
        time.sleep(0.2)
        
        twin_state = engine.get_digital_twin_state()
        if twin_state:
            print(f"    数字孪生状态: 健康评分={twin_state.health_score:.2f}")
        
        if iteration == 3:
            print(f"    [因果推理] 检测到潜在优化问题...")
            interventions = engine.diagnose_and_intervene(
                iteration=iteration,
                objective_values=[100.0],
                constraint_violations={},
                gradient_magnitude=0.0001,
                diversity_score=0.1,
            )
            if interventions:
                print(f"    [因果推理] 生成了 {len(interventions)} 个干预措施")
    
    print("\n步骤4: 检查系统状态")
    status = engine.get_component_status()
    
    print(f"\n  模块状态:")
    for module_name, module_status in status.items():
        status_text = module_status.get("status", "unknown")
        print(f"    {module_name}: {status_text}")
    
    engine.disconnect_digital_twin()
    print("\n融合演示完成!")
    
    print("""
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                         三大创新点总结                                    │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  1. 数字孪生实时映射接口 (Digital Twin)                                  │
    │     ✓ 实现物理世界与虚拟模型的双向同步                                    │
    │     ✓ 基于实际运行数据动态修正物理模型参数                                │
    │     ✓ 预测组件磨损和健康状态                                              │
    │                                                                          │
    │  2. 因果推理约束生成器 (Causal Inference)                                │
    │     ✓ 自动诊断优化状态 (局部最优、约束冲突)                               │
    │     ✓ 智能生成干预措施 (添加约束、放松约束、改写目标)                     │
    │     ✓ 实现设计逻辑的自我进化                                              │
    │                                                                          │
    │  3. 量子-经典混合计算加速层 (Quantum Computing)                          │
    │     ✓ 量子退火和QAOA加速组合优化                                          │
    │     ✓ 量子启发式进化算子                                                  │
    │     ✓ 解决超大规模设计变量的算力瓶颈                                      │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)
    
    return engine


def main():
    """主函数: 运行所有示例"""
    
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                        ║
    ║     Apeiron 智能工程设计系统                                            ║
    ║     三大创新点综合演示                                                  ║
    ║                                                                        ║
    ║     版本: 1.2.0                                                        ║
    ║                                                                        ║
    ╚══════════════════════════════════════════════════════════════════════╝
    
    本演示展示 Apeiron 系统的三个新增核心创新功能：
    
    1. 数字孪生实时映射接口 (Digital Twin Interface)
       - 与物理世界传感器(IoT)的实时数据流对接
       - 根据实际运行数据动态修正物理模型参数
       - 实现"虚实共生"的实时优化
    
    2. 因果推理约束生成器 (Causal Inference Engine)
       - 基于大语言模型(LLM)的因果推理
       - 自动检测局部最优和约束冲突
       - 智能生成新约束或改写目标函数
    
    3. 量子-经典混合计算加速层 (Quantum Computing Layer)
       - 量子退火和QAOA算法加速组合优化
       - 量子启发式进化算子
       - 解决超大规模设计变量的算力瓶颈
    """)
    
    example_1_digital_twin()
    example_2_causal_reasoning()
    example_3_quantum_acceleration()
    example_4_integrated_demo()
    
    print("\n" + "="*70)
    print("演示完成!")
    print("="*70)
    
    print("""
    下一步建议:
    
    1. 数字孪生:
       • 安装 paho-mqtt: pip install paho-mqtt
       • 配置真实的 MQTT 代理
       • 连接实际的 IoT 传感器
    
    2. 因果推理:
       • 安装 openai: pip install openai
       • 配置 OpenAI API 密钥
       • 或使用本地 LLM 模型
    
    3. 量子计算:
       • 安装 qiskit: pip install qiskit
       • 或安装 paddle-quantum
       • 申请 IBM Quantum 云服务访问
    
    完整文档: 请参考代码中的 docstring 和注释
    """)


if __name__ == "__main__":
    main()
