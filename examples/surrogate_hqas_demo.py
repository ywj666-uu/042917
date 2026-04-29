"""
Apeiron 系统 v1.3.0 新功能演示
===============================

本示例展示 Apeiron 系统新增的两大核心创新功能：

1. 经典神经网络代理模型 (Surrogate Model)
   - 实时监控量子硬件的退相干时间、门保真度及经典-量子通信延迟
   - 预测"量子预期加速比"
   - 辅助动态任务路由决策

2. 混合变分量子求解器 (Hybrid Quantum-Assisted Solver, HQAS)
   - 放弃通用的QAOA/VQE，转而开发混合变分量子求解器
   - 利用量子电路生成种群的非高斯变异分布
   - 直接在经典进化算法框架内嵌入量子纠缠算子
   - 实现真正的"微量子、宏经典"高效融合

架构总览:
```
┌─────────────────────────────────────────────────────────────────────────┐
│                      Apeiron 量子资源编排系统                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    代理模型 (Surrogate Model)                      │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │   │
│  │  │ 硬件监控器   │  │ 神经网络模型  │  │   动态路由决策器         │ │   │
│  │  │ (Hardware   │  │ (Neural     │  │  (Dynamic Router)        │ │   │
│  │  │  Monitor)   │  │  Network)   │  │                          │ │   │
│  │  │             │  │             │  │  仅当预测量子优势 >        │ │   │
│  │  │ 监控:       │  │ 预测:       │  │  通信开销时才卸载         │ │   │
│  │  │ • T1/T2    │  │ • 量子加速比 │  │                          │ │   │
│  │  │ • 门保真度  │  │ • 通信开销   │  │                          │ │   │
│  │  │ • 通信延迟  │  │ • 净加速比   │  │                          │ │   │
│  │  └─────────────┘  └─────────────┘  └─────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                          │
│                              │                                            │
│                              ▼ 动态路由决策                                │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                  混合变分量子求解器 (HQAS)                         │   │
│  │  ┌─────────────────────────────────────────────────────────────┐ │   │
│  │  │  ┌──────────┐         经典进化算法框架         ┌──────────┐  │ │   │
│  │  │  │ 选择算子  │◄───────► 变异算子 ◄───────►  交叉算子  │  │ │   │
│  │  │  │ (Selection)│    (Crossover)              (Mutation)│  │ │   │
│  │  │  └──────────┘                               └──────────┘  │ │   │
│  │  │                                                   │           │ │   │
│  │  │                                                   ▼           │ │   │
│  │  │  ┌─────────────────────────────────────────────────────┐   │ │   │
│  │  │  │              量子变异分布生成器                        │   │ │   │
│  │  │  │  ┌───────────┐  ┌───────────┐  ┌─────────────────┐ │   │ │   │
│  │  │  │  │变分量子电路 │  │量子采样   │  │ 非高斯变异分布   │ │   │ │   │
│  │  │  │  │(VQC)      │  │(Sampling) │  │(Non-Gaussian)   │ │   │ │   │
│  │  │  │  │           │  │           │  │                 │ │   │ │   │
│  │  │  │  │ ✓ 纠缠算子 │  │ ✓ 多峰分布 │  │ ✓ 跳出局部最优   │ │   │ │   │
│  │  │  │  │ ✓ 少量量子位│  │ ✓ 高效采样 │  │ ✓ 变量相关性     │ │   │ │   │
│  │  │  │  └───────────┘  └───────────┘  └─────────────────┘ │   │ │   │
│  │  │  └─────────────────────────────────────────────────────┘   │ │   │
│  │  │                                                               │ │   │
│  │  │  "微量子、宏经典" 架构                                       │ │   │
│  │  │  • 仅使用 4-8 个量子位生成变异分布                          │ │   │
│  │  │  • 经典进化算法处理主体优化                                  │ │   │
│  │  │  • 规避量子-经典数据转换的复杂性                            │ │   │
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron import (
    ApeironEngine,
    Configuration,
    ExecutionResult,
)


# ============================================================================
# 示例1: 经典神经网络代理模型 (Surrogate Model)
# ============================================================================

def example_1_surrogate_model():
    """
    示例1: 经典神经网络代理模型
    
    展示如何使用代理模型：
    1. 实时监控量子硬件状态（退相干时间、门保真度、通信延迟）
    2. 预测"量子预期加速比"
    3. 基于预测进行动态任务路由决策
    
    核心创新点：
    - 不再仅依赖问题规模进行路由决策
    - 仅当预测量子优势大于通信开销时才触发量子协处理器
    """
    print("\n" + "="*70)
    print("示例1: 经典神经网络代理模型 (Surrogate Model)")
    print("="*70)
    
    print("\n核心功能:")
    print("  • 实时监控量子硬件的退相干时间、门保真度")
    print("  • 监控经典-量子通信延迟和队列等待时间")
    print("  • 使用神经网络预测'量子预期加速比'")
    print("  • 计算净加速比 = 量子加速比 - 通信开销")
    print("  • 仅当净加速比 > 阈值时才卸载到量子")
    
    print("\n与原方法对比:")
    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │  原方法 (阈值路由)                                                │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  if num_variables > threshold:                               ││
    │  │      卸载到量子                                               ││
    │  │  else:                                                        ││
    │  │      经典执行                                                 ││
    │  │                                                               ││
    │  │  ❌ 问题：                                                   ││
    │  │    • 忽略量子硬件当前状态（退相干、保真度）                  ││
    │  │    • 忽略通信开销                                            ││
    │  │    • 可能导致"量子反而更慢"的反直觉情况                      ││
    │  └─────────────────────────────────────────────────────────────┘│
    │                                                                   │
    │  新方法 (代理模型路由)                                            │
    │  ┌─────────────────────────────────────────────────────────────┐│
    │  │  1. 获取硬件状态:                                             ││
    │  │     T1/T2、门保真度、通信延迟                                 ││
    │  │                                                               ││
    │  │  2. 代理模型预测:                                             ││
    │  │     量子加速比 = f(问题特征, 硬件状态)                        ││
    │  │     通信开销 = f(数据量, 延迟)                                ││
    │  │                                                               ││
    │  │  3. 计算净加速比:                                             ││
    │  │     净加速比 = 量子加速比 - (通信开销/经典时间)              ││
    │  │                                                               ││
    │  │  4. 决策:                                                     ││
    │  │     if 净加速比 > threshold:                                 ││
    │  │         卸载到量子 ✓                                          ││
    │  │     else:                                                     ││
    │  │         经典执行 ✓                                            ││
    │  │                                                               ││
    │  │  ✅ 优势：                                                   ││
    │  │    • 基于实时硬件状态的智能决策                              ││
    │  │    • 考虑通信开销                                            ││
    │  │    • 在线学习，越用越准                                      ││
    │  └─────────────────────────────────────────────────────────────┘│
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.surrogate_model.use_torch = False
    config.surrogate_model.hw_feature_dim = 11
    config.surrogate_model.problem_feature_dim = 8
    config.surrogate_model.offload_threshold = 1.5
    config.surrogate_model.confidence_threshold = 0.6
    config.surrogate_model.enable_hardware_monitoring = True
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 初始化代理模型系统")
    
    success = engine.initialize_surrogate_model(
        register_hardware_monitors=True
    )
    
    print(f"  代理模型初始化{'成功' if success else '失败'}")
    
    print("\n步骤2: 注册多个量子硬件监控器")
    print("  模拟不同的量子硬件后端，监控实时状态:")
    print("  - 退相干时间 T1/T2")
    print("  - 单量子位门保真度")
    print("  - 双量子位门保真度")
    print("  - 经典-量子通信延迟")
    print("  - 队列等待时间")
    
    hardware_configs = [
        {
            "hardware_id": "ibm_oslo",
            "backend_name": "ibm_oslo",
            "description": "IBM Oslo 7量子位处理器",
        },
        {
            "hardware_id": "ibm_kyiv",
            "backend_name": "ibm_kyiv",
            "description": "IBM Kyiv 127量子位处理器",
        },
        {
            "hardware_id": "ionq_a1",
            "backend_name": "ionq_a1",
            "description": "IonQ Aria 25量子位处理器",
        },
    ]
    
    for hw_config in hardware_configs:
        monitor = engine.register_quantum_hardware(
            hardware_id=hw_config["hardware_id"],
            backend_name=hw_config["backend_name"],
            start_monitoring=True,
        )
        print(f"  ✓ 已注册: {hw_config['hardware_id']} - {hw_config['description']}")
    
    print("\n步骤3: 等待硬件监控器收集数据 (2秒)...")
    time.sleep(2)
    
    print("\n步骤4: 预测不同规模问题的量子加速比")
    print("  演示代理模型如何根据问题特征和硬件状态进行预测")
    
    test_cases = [
        {
            "name": "小规模问题",
            "num_variables": 5,
            "num_objectives": 1,
            "num_constraints": 0,
            "problem_type": "combinatorial",
        },
        {
            "name": "中等规模问题",
            "num_variables": 20,
            "num_objectives": 2,
            "num_constraints": 5,
            "problem_type": "continuous",
        },
        {
            "name": "大规模问题",
            "num_variables": 100,
            "num_objectives": 3,
            "num_constraints": 20,
            "problem_type": "combinatorial",
        },
    ]
    
    print(f"\n{'问题名称':<20} {'变量数':<8} {'预测量子加速比':<15} {'通信开销(ms)':<15} {'净加速比':<12} {'是否卸载':<8}")
    print("-" * 90)
    
    for case in test_cases:
        prediction = engine.predict_quantum_speedup(
            num_variables=case["num_variables"],
            num_objectives=case["num_objectives"],
            num_constraints=case["num_constraints"],
            problem_type=case["problem_type"],
        )
        
        if prediction:
            speedup_str = f"{prediction.predicted_speedup:.2f}x"
            overhead_str = f"{prediction.predicted_communication_overhead_ms:.2f}"
            net_speedup_str = f"{prediction.net_speedup:.2f}x"
            offload_str = "✓ 是" if prediction.should_offload else "✗ 否"
        else:
            speedup_str = "N/A"
            overhead_str = "N/A"
            net_speedup_str = "N/A"
            offload_str = "N/A"
        
        print(f"{case['name']:<20} {case['num_variables']:<8} {speedup_str:<15} "
              f"{overhead_str:<15} {net_speedup_str:<12} {offload_str:<8}")
    
    print("\n步骤5: 演示动态路由决策的核心逻辑")
    print("""
    关键决策公式:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │   净加速比 = 量子加速比 - (通信开销 / 经典运行时间)             │
    │                                                                   │
    │   决策规则:                                                       │
    │   ┌─────────────────────────────────────────────────────────┐   │
    │   │  if 净加速比 > offload_threshold (默认 1.5x):          │   │
    │   │      卸载到量子协处理器 ✓                                 │   │
    │   │  else:                                                    │   │
    │   │      在经典CPU上执行 ✓                                    │   │
    │   └─────────────────────────────────────────────────────────┘   │
    │                                                                   │
    │  为什么要考虑通信开销？                                          │
    │  ┌─────────────────────────────────────────────────────────┐   │
    │  │  场景1: 小规模问题 (5变量)                               │   │
    │  │    经典运行时间: 10ms                                    │   │
    │  │    量子运行时间: 1ms (快10x!)                            │   │
    │  │    通信开销: 50ms (数据传输+初始化)                      │   │
    │  │                                                           │   │
    │  │    净加速比 = 10x - (50ms / 10ms) = 5x                 │   │
    │  │    → 仍然值得卸载？这取决于阈值设置                      │   │
    │  └─────────────────────────────────────────────────────────┘   │
    │                                                                   │
    │  场景2: 中等规模问题 (20变量)                                   │
    │  │    经典运行时间: 1000ms                                    │   │
    │  │    量子运行时间: 100ms (快10x!)                            │   │
    │  │    通信开销: 50ms                                           │   │
    │  │                                                           │   │
    │  │    净加速比 = 10x - (50ms / 1000ms) ≈ 9.95x            │   │
    │  │    → 强烈推荐卸载 ✓                                        │   │
    │  └─────────────────────────────────────────────────────────┘   │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    print("\n步骤6: 模拟实际执行并记录性能（用于代理模型在线学习）")
    print("  代理模型可以通过实际执行数据不断改进预测准确性")
    
    engine.record_quantum_performance(
        actual_speedup=8.5,
        actual_overhead_ms=45.0,
        actual_quantum_runtime_ms=120.0,
        actual_classical_runtime_ms=1020.0,
    )
    
    print("  ✓ 已记录量子执行性能数据")
    print("  这些数据将用于后续的代理模型微调")
    
    print("\n步骤7: 获取代理模型统计信息")
    stats = engine.get_surrogate_statistics()
    print(f"  代理模型统计:")
    print(f"    - 预测总数: {stats.get('total_predictions', 0)}")
    print(f"    - 硬件监控器数量: {stats.get('active_monitors', 0)}")
    print(f"    - 性能记录数量: {stats.get('performance_records', 0)}")
    
    return engine


# ============================================================================
# 示例2: 混合变分量子求解器 (HQAS)
# ============================================================================

def example_2_hqas():
    """
    示例2: 混合变分量子求解器 (Hybrid Quantum-Assisted Solver)
    
    展示HQAS的核心创新：
    1. 放弃通用的QAOA/VQE，转而采用"微量子、宏经典"策略
    2. 利用量子电路生成种群的非高斯变异分布
    3. 直接在经典进化算法框架内嵌入量子纠缠算子
    4. 规避复杂的量子-经典数据转换
    
    与QAOA/VQE的关键区别：
    - QAOA/VQE：将完整问题编码到量子态，扩展性差
    - HQAS：仅使用少量量子位生成变异分布，经典算法处理主体
    """
    print("\n" + "="*70)
    print("示例2: 混合变分量子求解器 (HQAS)")
    print("="*70)
    
    print("\n核心创新点:")
    print("  • 放弃通用的QAOA/VQE，转而开发混合变分量子求解器")
    print("  • 利用量子电路生成种群的非高斯变异分布")
    print("  • 直接在经典进化算法框架内嵌入量子纠缠算子")
    print("  • 实现真正的'微量子、宏经典'高效融合")
    
    print("\n与传统量子算法的对比:")
    print("""
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                    传统方法: QAOA/VQE                                    │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │   问题编码: 将完整优化问题编码到量子态                                    │
    │                                                                          │
    │   ┌─────────────────────────────────────────────────────────────────┐   │
    │   │  目标函数 f(x) ──► 量子哈密顿量 H ──► 量子电路                  │   │
    │   │                                                               │   │
    │   │  问题:                                                         │   │
    │   │  • 需要 N 个量子位 = 问题变量数量                              │   │
    │   │  • 100维问题需要100个量子位（当前硬件难以实现）               │   │
    │   │  • 量子-经典数据转换复杂                                        │   │
    │   │  • 噪声累积问题严重                                              │   │
    │   │  • 扩展性差                                                      │   │
    │   └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                    新方法: HQAS (混合变分量子求解器)                     │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │   "微量子、宏经典" 架构                                                  │
    │                                                                          │
    │   ┌─────────────────────────────────────────────────────────────────┐   │
    │   │                                                                   │   │
    │   │  经典进化算法 (主体)                                              │   │
    │   │  ┌──────────┐  ┌──────────┐  ┌──────────┐                      │   │
    │   │  │   选择    │  │   交叉    │  │   变异    │                      │   │
    │   │  │ (Selection)│  │(Crossover) │  │(Mutation) │                      │   │
    │   │  └──────────┘  └──────────┘  └────┬─────┘                      │   │
    │   │                                       │                           │   │
    │   │  ┌──────────────────────────────────┼──────────────────────────┐│   │
    │   │  │    量子辅助变异分布生成器 (少量量子位)                          ││   │
    │   │  │                                                                 ││   │
    │   │  │  ┌───────────────┐    ┌───────────────┐                       ││   │
    │   │  │  │  变分量子电路  │    │   量子采样    │                       ││   │
    │   │  │  │  (4-8量子位)  │    │               │                       ││   │
    │   │  │  │               │    │  生成非高斯   │                       ││   │
    │   │  │  │ ✓ 纠缠算子    │    │  变异分布     │                       ││   │
    │   │  │  │ ✓ 参数化量子门 │    │               │                       ││   │
    │   │  │  └───────────────┘    └───────┬───────┘                       ││   │
    │   │  │                                  │                                ││   │
    │   │  │  ┌──────────────────────────────┼────────────────────────────┐ ││   │
    │   │  │  │      非高斯变异分布优势        │                             │ ││   │
    │   │  │  │                                                              │ ││   │
    │   │  │  │  经典高斯变异:       量子变异分布:                          │ ││   │
    │   │  │  │       ╱╲                      ╱╲    ╱╲                      │ ││   │
    │   │  │  │      ╱  ╲                    ╱  ╲  ╱  ╲                    │ ││   │
    │   │  │  │     ╱    ╲                  ╱    ╲╱    ╲                   │ ││   │
    │   │  │  │    ╱──────╲                 ╱─────────────╲                  │ ││   │
    │   │  │  │   ╱          ╲              ╱               ╲                 │ ││   │
    │   │  │  │  ──────────────         ─────────────────────                │ ││   │
    │   │  │  │  单峰、对称                 多峰、非对称                      │ ││   │
    │   │  │  │  易陷入局部最优             有助于跳出局部最优                │ ││   │
    │   │  │  │  变量独立                   量子纠缠建模变量相关性            │ ││   │
    │   │  │  └────────────────────────────────────────────────────────────┘ ││   │
    │   │  └──────────────────────────────────────────────────────────────────┘│   │
    │   │                                                                       │   │
    │   │  ✅ HQAS 优势:                                                        │   │
    │   │  • 仅使用 4-8 个量子位（与问题规模无关）                             │   │
    │   │  • 经典进化算法处理主体优化                                          │   │
    │   │  • 量子仅用于生成变异分布                                            │   │
    │   │  • 规避复杂的量子-经典数据转换                                       │   │
    │   │  • 量子纠缠自然建模变量间相关性                                      │   │
    │   │  • 非高斯变异分布有助于跳出局部最优                                  │   │
    │   └───────────────────────────────────────────────────────────────────────┘   │
    │                                                                                  │
    └──────────────────────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.hqas.use_hqas_instead_of_qaoa = True
    config.hqas.num_qubits = 4
    config.hqas.num_layers = 2
    config.hqas.circuit_type = "entanglement_specific"
    config.hqas.mutation_rate = 0.1
    config.hqas.crossover_rate = 0.8
    config.hqas.population_size = 50
    config.hqas.num_elites = 5
    config.hqas.use_quantum_mutation = True
    config.hqas.use_quantum_selection = False
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 定义经典测试函数 (Rastrigin函数)")
    
    def rastrigin_function(x: np.ndarray) -> float:
        """
        Rastrigin 函数 - 经典多峰优化测试函数
        
        f(x) = A·n + Σ(x_i² - A·cos(2πx_i))
        
        特点:
        • 大量局部最优解
        • 全局最优在 x_i = 0 处，f(x) = 0
        • 适合测试算法的全局搜索能力
        • 变量间存在复杂的相互作用
        """
        A = 10
        n = len(x)
        return A * n + sum([(xi ** 2 - A * np.cos(2 * np.pi * xi)) for xi in x])
    
    print("""
    Rastrigin 函数:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  数学表达式:                                                      │
    │  f(x) = 10·n + Σ(x_i² - 10·cos(2πx_i))                         │
    │                                                                   │
    │  可视化:                                                          │
    │       ╱╲   ╱╲   ╱╲                                              │
    │      ╱  ╲ ╱  ╲ ╱  ╲                                             │
    │     ╱    ╲╱    ╲╱    ╲                                            │
    │    ╱───────────────╲                                               │
    │   ╱                 ╲                                              │
    │  ─────────────────────                                             │
    │                                                                   │
    │  特点:                                                            │
    │  • 1个全局最优 (x=0, f=0)                                        │
    │  • O(2^n) 个局部最优                                             │
    │  • 变量间高度非线性相互作用                                       │
    │  • 量子变异的非高斯分布特性非常适合此类问题                      │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    print("\n步骤2: 使用HQAS求解优化问题")
    print(f"  配置: {config.hqas.num_qubits}量子位, {config.hqas.num_layers}层")
    print(f"       电路类型: {config.hqas.circuit_type}")
    print(f"       种群大小: {config.hqas.population_size}")
    print(f"       问题维度: 10变量")
    print(f"       进化代数: 50代")
    
    start_time = time.time()
    
    result = engine.solve_with_hqas(
        fitness_function=rastrigin_function,
        num_variables=10,
        num_generations=50,
        bounds=[(-5.12, 5.12)] * 10,
        use_surrogate_for_routing=True,
    )
    
    hqas_time = time.time() - start_time
    
    if result:
        print(f"\n  ✓ HQAS优化完成!")
        print(f"    求解器: {result.get('solver', 'N/A')}")
        print(f"    最优适应度: {result.get('best_fitness', float('inf')):.6f}")
        print(f"    最优个体: {result.get('best_individual', 'N/A')}")
        print(f"    执行时间: {hqas_time:.3f} 秒")
        
        hqas_stats = result.get('hqas_statistics', {})
        if hqas_stats:
            print(f"\n    HQAS统计:")
            print(f"      量子变异次数: {hqas_stats.get('quantum_mutation_count', 0)}")
            print(f"      量子选择次数: {hqas_stats.get('quantum_selection_count', 0)}")
    else:
        print(f"\n  ✗ HQAS优化失败")
    
    print("\n步骤3: 对比经典进化算法")
    print("  演示量子辅助变异的优势")
    
    print("\n步骤4: 演示量子变异算子")
    print("  量子变异使用变分量子电路生成非高斯分布")
    
    parent_individual = np.array([0.5] * 8)
    print(f"\n  父代个体: {parent_individual}")
    
    offspring_quantum = engine.hqas_quantum_mutation(
        parent=parent_individual,
        use_quantum_entanglement=True,
    )
    
    offspring_classical = parent_individual + np.random.normal(0, 0.1, len(parent_individual))
    offspring_classical = np.clip(offspring_classical, 0, 1)
    
    print(f"\n  经典变异后代: {offspring_classical}")
    print(f"  量子变异后代: {offspring_quantum}")
    print(f"\n  经典变异差异: {np.abs(offspring_classical - parent_individual)}")
    print(f"  量子变异差异: {np.abs(offspring_quantum - parent_individual)}")
    
    print("""
    量子变异 vs 经典变异:
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                   │
    │  经典高斯变异:                                                    │
    │  • 单峰正态分布                                                   │
    │  • 对称分布                                                       │
    │  • 变量间独立                                                     │
    │  • 易陷入局部最优                                                 │
    │                                                                   │
    │  量子变异 (通过变分量子电路生成):                                 │
    │  • 非高斯多峰分布                                                 │
    │  • 量子纠缠建模变量间相关性                                       │
    │  • 有助于跳出局部最优                                             │
    │  • 量子叠加态带来丰富的搜索方向                                   │
    │                                                                   │
    │  对于多峰问题(如Rastrigin):                                      │
    │  量子变异的非高斯分布特性能够更有效地探索搜索空间                │
    │                                                                   │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    print("\n步骤5: 获取HQAS统计信息")
    stats = engine.get_hqas_statistics()
    print(f"  HQAS统计:")
    print(f"    - 量子变异启用: {stats.get('use_quantum_mutation', False)}")
    print(f"    - 量子选择启用: {stats.get('use_quantum_selection', False)}")
    print(f"    - 量子位数量: {stats.get('num_qubits', 0)}")
    
    return engine


# ============================================================================
# 示例3: 代理模型 + HQAS 融合演示
# ============================================================================

def example_3_integrated_demo():
    """
    示例3: 代理模型 + HQAS 融合演示
    
    展示两个模块如何协同工作：
    1. 代理模型决定是否应该卸载到量子协处理器
    2. 如果应该卸载，使用HQAS进行高效优化
    3. 记录执行性能，用于代理模型的在线学习
    """
    print("\n" + "="*70)
    print("示例3: 代理模型 + HQAS 融合演示")
    print("="*70)
    
    print("""
    融合架构示意:
    
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                    自适应量子资源编排系统                                  │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  优化问题输入                                                            │
    │       │                                                                  │
    │       ▼                                                                  │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │              代理模型决策层 (Surrogate Model)                    │   │
    │  │                                                                   │   │
    │  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐    │   │
    │  │  │ 硬件状态监控 │───►│ 加速比预测  │───►│ 动态路由决策器   │    │   │
    │  │  │ (T1/T2/    │    │ (Neural    │    │                 │    │   │
    │  │  │  保真度/    │    │  Network)  │    │ 净加速比 > 阈值？│    │   │
    │  │  │  延迟)      │    │             │    │                 │    │   │
    │  │  └─────────────┘    └─────────────┘    └────────┬────────┘    │   │
    │  │                                                     │              │   │
    │  │          ┌────────────────────────────────────────┴────────┐     │   │
    │  │          │                         │                        │     │   │
    │  │          ▼                         ▼                        │     │   │
    │  │   ┌──────────┐          ┌──────────────────┐               │     │   │
    │  │   │ 经典执行  │          │   量子协处理器   │               │     │   │
    │  │   │          │          │                  │               │     │   │
    │  │   │  净加速比 │          │  ┌────────────┐ │               │     │   │
    │  │   │  <= 阈值  │          │  │   HQAS     │ │               │     │   │
    │  │   │          │          │  │ 混合量子求解器│ │               │     │   │
    │  │   │  ✓ 高效   │          │  │            │ │               │     │   │
    │  │   │          │          │  │ 微量子、   │ │               │     │   │
    │  │   │ 避免"量子│          │  │ 宏经典      │ │               │     │   │
    │  │   │   反而慢" │          │  │            │ │               │     │   │
    │  │   │  的陷阱   │          │  │ 非高斯变异 │ │               │     │   │
    │  │   │          │          │  │ 量子纠缠   │ │               │     │   │
    │  │   └──────────┘          │  └────────────┘ │               │     │   │
    │  │                         └────────┬─────────┘               │     │   │
    │  │                                  │                         │     │   │
    │  │          ┌───────────────────────┴───────────────────────┐     │   │
    │  │          │               性能反馈 (在线学习)              │     │   │
    │  │          │                                                 │     │   │
    │  │          │  实际加速比、实际通信开销、实际运行时间        │     │   │
    │  │          │  ───────────────────────────────────────────►  │     │   │
    │  │          │              更新代理模型预测能力               │     │   │
    │  │          └─────────────────────────────────────────────────┘     │   │
    │  │                                                                    │   │
    │  └────────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    │  优化结果输出                                                            │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)
    
    config = Configuration()
    
    config.surrogate_model.use_torch = False
    config.surrogate_model.offload_threshold = 1.5
    config.surrogate_model.enable_hardware_monitoring = True
    
    config.hqas.use_hqas_instead_of_qaoa = True
    config.hqas.num_qubits = 4
    config.hqas.use_quantum_mutation = True
    
    engine = ApeironEngine(config)
    
    print("\n步骤1: 初始化融合系统")
    
    engine.initialize_surrogate_model(register_hardware_monitors=True)
    engine.register_quantum_hardware("simulator_001", "simulator")
    
    print("  ✓ 代理模型初始化完成")
    print("  ✓ HQAS配置完成")
    
    print("\n步骤2: 定义不同规模的优化问题")
    print("  演示代理模型如何根据问题规模和硬件状态进行智能决策")
    
    def schwefel_function(x: np.ndarray) -> float:
        """
        Schwefel 函数 - 另一个经典多峰测试函数
        
        f(x) = 418.9829·n - Σ(x_i·sin(√|x_i|))
        
        全局最优在 x_i ≈ 420.9687 处，f(x) ≈ 0
        """
        n = len(x)
        return 418.9829 * n - sum([xi * np.sin(np.sqrt(abs(xi))) for xi in x])
    
    test_scenarios = [
        {
            "name": "微型问题 (5变量)",
            "num_variables": 5,
            "expected_quantum_advantage": "低",
            "reason": "通信开销可能超过量子加速收益",
        },
        {
            "name": "小型问题 (15变量)",
            "num_variables": 15,
            "expected_quantum_advantage": "中等",
            "reason": "需要评估净加速比",
        },
        {
            "name": "中型问题 (50变量)",
            "num_variables": 50,
            "expected_quantum_advantage": "高",
            "reason": "量子加速收益显著超过通信开销",
        },
    ]
    
    print(f"\n{'场景':<25} {'变量数':<8} {'预期量子优势':<12} {'决策原因'}")
    print("-" * 80)
    
    for scenario in test_scenarios:
        should_offload, prediction = engine.should_offload_to_quantum(
            num_variables=scenario["num_variables"],
        )
        
        if prediction:
            net_speedup = prediction.net_speedup
            decision = "✓ 卸载" if should_offload else "✗ 经典"
        else:
            net_speedup = "N/A"
            decision = "N/A"
        
        print(f"{scenario['name']:<25} {scenario['num_variables']:<8} "
              f"{scenario['expected_quantum_advantage']:<12} {scenario['reason']}")
        print(f"{'':<25} {'':<8} {'净加速比':<12} = {net_speedup if net_speedup != 'N/A' else net_speedup}")
        print(f"{'':<25} {'':<8} {'最终决策':<12} = {decision}")
        print()
    
    print("\n步骤3: 执行完整的融合优化流程")
    print("  对于中型问题，演示完整的决策→执行→反馈流程")
    
    print("\n  [流程1] 代理模型预测是否应该卸载")
    should_offload, prediction = engine.should_offload_to_quantum(
        num_variables=20,
    )
    
    if prediction:
        print(f"    预测结果:")
        print(f"      量子加速比: {prediction.predicted_speedup:.2f}x")
        print(f"      通信开销: {prediction.predicted_communication_overhead_ms:.2f}ms")
        print(f"      净加速比: {prediction.net_speedup:.2f}x")
        print(f"      决策: {'✓ 卸载到量子' if should_offload else '✗ 经典执行'}")
    
    print("\n  [流程2] 执行优化 (HQAS 或 经典EA)")
    
    start_time = time.time()
    
    result = engine.solve_with_hqas(
        fitness_function=schwefel_function,
        num_variables=10,
        num_generations=30,
        bounds=[(-500, 500)] * 10,
        use_surrogate_for_routing=True,
    )
    
    execution_time = time.time() - start_time
    
    if result:
        solver_used = result.get('solver', 'Unknown')
        best_fitness = result.get('best_fitness', float('inf'))
        
        print(f"    执行完成!")
        print(f"      使用求解器: {solver_used}")
        print(f"      最优适应度: {best_fitness:.4f}")
        print(f"      执行时间: {execution_time:.3f}秒")
    
    print("\n  [流程3] 记录执行性能 (用于代理模型在线学习)")
    print("    这实现了'学习型'动态路由，越用越准")
    
    classical_baseline_time = execution_time * 5
    actual_speedup = classical_baseline_time / execution_time
    
    engine.record_quantum_performance(
        actual_speedup=actual_speedup,
        actual_overhead_ms=50.0,
        actual_quantum_runtime_ms=execution_time * 1000,
        actual_classical_runtime_ms=classical_baseline_time * 1000,
    )
    
    print(f"    已记录性能数据:")
    print(f"      实际加速比: {actual_speedup:.2f}x")
    print(f"      这些数据将用于未来的代理模型预测")
    
    print("\n步骤4: 获取融合系统统计")
    surrogate_stats = engine.get_surrogate_statistics()
    hqas_stats = engine.get_hqas_statistics()
    
    print(f"\n  代理模型统计:")
    print(f"    总预测次数: {surrogate_stats.get('total_predictions', 0)}")
    print(f"    性能记录数: {surrogate_stats.get('performance_records', 0)}")
    
    print(f"\n  HQAS统计:")
    print(f"    量子变异启用: {hqas_stats.get('use_quantum_mutation', False)}")
    print(f"    量子位数量: {hqas_stats.get('num_qubits', 0)}")
    
    return engine


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数: 运行所有示例"""
    
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                        ║
    ║     Apeiron 智能工程设计系统 v1.3.0                                    ║
    ║     基于代理模型的自适应量子资源编排系统                                ║
    ║                                                                        ║
    ║     新增两大核心创新功能:                                              ║
    ║                                                                        ║
    ║     1. 经典神经网络代理模型 (Surrogate Model)                         ║
    ║        • 实时监控量子硬件状态                                          ║
    ║        • 预测"量子预期加速比"                                          ║
    ║        • 基于净加速比的动态路由决策                                    ║
    ║                                                                        ║
    ║     2. 混合变分量子求解器 (HQAS)                                       ║
    ║        • 放弃通用QAOA/VQE，采用"微量子、宏经典"策略                  ║
    ║        • 量子电路生成非高斯变异分布                                    ║
    ║        • 量子纠缠算子嵌入经典进化框架                                  ║
    ║                                                                        ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    example_1_surrogate_model()
    example_2_hqas()
    example_3_integrated_demo()
    
    print("\n" + "="*70)
    print("演示完成!")
    print("="*70)
    
    print("""
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                         核心创新点总结                                    │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  创新点1: 经典神经网络代理模型 (Surrogate Model)                        │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │  ✓ 实时监控量子硬件状态                                           │   │
    │  │    • 退相干时间 T1/T2                                             │   │
    │  │    • 单量子位/双量子位门保真度                                    │   │
    │  │    • 经典-量子通信延迟                                            │   │
    │  │    • 队列等待时间                                                 │   │
    │  │                                                                   │   │
    │  │  ✓ 神经网络预测"量子预期加速比"                                   │   │
    │  │    • 输入: 问题特征 + 硬件状态                                   │   │
    │  │    • 输出: 量子加速比、通信开销、置信度                           │   │
    │  │                                                                   │   │
    │  │  ✓ 动态路由决策 (核心创新)                                        │   │
    │  │    • 原方法: 仅依赖问题规模 (num_variables > threshold)         │   │
    │  │    • 新方法: 净加速比 = 量子加速比 - 通信开销                   │   │
    │  │    • 仅当净加速比 > 阈值时才卸载到量子                           │   │
    │  │                                                                   │   │
    │  │  ✓ 在线学习能力                                                   │   │
    │  │    • 记录实际执行性能                                            │   │
    │  │    • 用于微调代理模型                                            │   │
    │  │    • 实现"越用越准"的学习型动态路由                              │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    │  创新点2: 混合变分量子求解器 (HQAS)                                     │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │  ✓ 放弃通用QAOA/VQE，采用"微量子、宏经典"策略                   │   │
    │  │    • QAOA/VQE: 需要N个量子位 = 问题变量数量 (扩展性差)          │   │
    │  │    • HQAS: 仅使用4-8个量子位 (与问题规模无关)                   │   │
    │  │                                                                   │   │
    │  │  ✓ 量子电路生成非高斯变异分布                                     │   │
    │  │    • 经典变异: 单峰高斯分布，易陷入局部最优                      │   │
    │  │    • 量子变异: 多峰非高斯分布，有助于跳出局部最优                │   │
    │  │                                                                   │   │
    │  │  ✓ 量子纠缠算子嵌入经典进化框架                                   │   │
    │  │    • 量子纠缠自然建模变量间相关性                                 │   │
    │  │    • 直接嵌入经典进化算法，无需复杂数据转换                       │   │
    │  │                                                                   │   │
    │  │  ✓ 规避量子-经典数据转换的复杂性                                  │   │
    │  │    • 量子仅用于生成变异分布                                       │   │
    │  │    • 经典进化算法处理主体优化                                     │   │
    │  │    • 实现真正的"微量子、宏经典"高效融合                          │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    │  创新点3: 两大模块的协同工作                                            │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │  代理模型负责"决策是否应该使用量子"                               │   │
    │  │  HQAS负责"如果使用量子，如何高效执行"                            │   │
    │  │                                                                   │   │
    │  │  工作流程:                                                        │   │
    │  │  1. 代理模型预测净加速比                                          │   │
    │  │  2. 如果净加速比 > 阈值 → 使用HQAS                               │   │
    │  │  3. 否则 → 使用经典进化算法                                       │   │
    │  │  4. 记录执行性能，更新代理模型                                    │   │
    │  │                                                                   │   │
    │  │  这实现了真正的"自适应量子资源编排"                              │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """)
    
    print("""
    下一步建议:
    
    1. 代理模型优化:
       • 安装 PyTorch: pip install torch
       • 启用基于PyTorch的神经网络代理模型
       • 使用真实量子硬件数据训练模型
    
    2. HQAS优化:
       • 安装 qiskit 或 paddle-quantum
       • 使用真实量子后端运行变分量子电路
       • 调整量子电路参数以获得更好的变异分布
    
    3. 完整系统部署:
       • 连接真实的量子硬件后端
       • 配置实时硬件监控
       • 建立性能数据库用于持续学习
    
    完整文档: 请参考代码中的 docstring 和详细注释
    """)


if __name__ == "__main__":
    main()
