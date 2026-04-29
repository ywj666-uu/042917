"""
PINN + NSGA-III 融合优化示例
====================================

本示例展示如何使用物理信息神经网络(PINN)与多目标进化算法(NSGA-III)
深度融合的架构进行智能工程设计。

核心概念:
    - 硬约束 (Hard Constraints): 物理场方程 (Poisson, Heat, Wave等)
      作为神经网络的损失函数，必须严格满足
    - 软约束 (Soft Constraints): 设计目标 (成本、效率、重量等)
      作为多目标优化目标，可以权衡
    - 梯度引导进化: PINN的梯度信息指导NSGA-III的变异方向
    - 帕累托引导PINN: NSGA-III的解空间引导PINN的训练

架构:
    ┌────────────────────────────────────────────────────────────────┐
    │                    Fusion Cycle (Iterative)                      │
    │                                                                  │
    │  ┌──────────────┐    Gradient Info     ┌──────────────┐         │
    │  │     PINN     │ ──────────────────► │   NSGA-III   │         │
    │  │ (硬约束:物理) │   Gradient-Guided   │ (软约束:设计) │         │
    │  │              │      Mutation       │              │         │
    │  └──────────────┘                      └──────────────┘         │
    │         ▲                                    │                    │
    │         │    Pareto Solutions                │                    │
    │         │    Pareto-Guided Training         │                    │
    │         └────────────────────────────────────┘                    │
    └────────────────────────────────────────────────────────────────┘
"""

import numpy as np
from typing import Dict, Tuple, Any, List
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron import (
    ApeironEngine,
    Configuration,
    ExecutionResult,
)


def cost_function(variables: np.ndarray) -> float:
    """
    设计目标1: 成本最小化 (软约束)
    
    Args:
        variables: 设计变量数组 [d1, d2, d3, ...]
        
    Returns:
        成本值
    """
    base_cost = 100.0
    for i, v in enumerate(variables):
        cost_factor = (v ** 2) * (1 + i * 0.1)
        base_cost += cost_factor
    return base_cost


def efficiency_function(variables: np.ndarray) -> float:
    """
    设计目标2: 效率最大化 (软约束)
    
    注意: NSGA-III默认最小化所有目标，所以这里返回负的效率
    或者将direction设置为'maximize'
    
    Args:
        variables: 设计变量数组
        
    Returns:
        效率值 (返回1-efficiency以便最小化)
    """
    efficiency = 0.0
    for i, v in enumerate(variables):
        w = np.exp(-(v - 0.5) ** 2 / 0.1)
        efficiency += w / len(variables)
    return 1.0 - efficiency


def weight_function(variables: np.ndarray) -> float:
    """
    设计目标3: 重量最小化 (软约束)
    
    Args:
        variables: 设计变量数组
        
    Returns:
        重量值
    """
    weight = 0.0
    for i, v in enumerate(variables):
        volume = v * (1.0 + i * 0.05)
        density = 7.85
        weight += volume * density
    return weight


def example_1_basic_pinn_setup():
    """
    示例1: 基础PINN问题配置
    
    展示如何配置一个泊松方程问题作为硬约束
    """
    print("=" * 70)
    print("示例1: 基础PINN问题配置")
    print("=" * 70)
    
    engine = ApeironEngine()
    
    boundary_conditions = [
        {"type": "dirichlet", "value": 0.0, "region": "x=0"},
        {"type": "dirichlet", "value": 0.0, "region": "x=1"},
        {"type": "dirichlet", "value": 0.0, "region": "y=0"},
        {"type": "dirichlet", "value": 1.0, "region": "y=1"},
    ]
    
    success = engine.setup_pinn_problem(
        pde_type="poisson",
        input_dim=2,
        output_dim=1,
        domain={"x": (0.0, 1.0), "y": (0.0, 1.0)},
        boundary_conditions=boundary_conditions,
        parameters={"diffusion": 1.0},
        source_terms={"f": 0.0},
    )
    
    print(f"\nPINN问题配置{'成功' if success else '失败'}")
    
    status = engine.get_component_status()
    print(f"\n组件状态:")
    print(f"  - PINN+NSGA-III: {status['pinn_nsga3']['status']}")
    print(f"  - 问题已配置: {status['pinn_nsga3']['problem_configured']}")
    
    return engine


def example_2_design_objectives_setup():
    """
    示例2: 设计目标配置 (软约束)
    
    展示如何配置多目标优化目标
    """
    print("\n" + "=" * 70)
    print("示例2: 设计目标配置 (软约束)")
    print("=" * 70)
    
    engine = ApeironEngine()
    
    objectives = [
        {
            "name": "cost",
            "direction": "minimize",
            "weight": 1.0,
            "evaluation_function": cost_function,
        },
        {
            "name": "efficiency",
            "direction": "maximize",
            "weight": 1.5,
            "evaluation_function": efficiency_function,
        },
        {
            "name": "weight",
            "direction": "minimize",
            "weight": 0.8,
            "evaluation_function": weight_function,
        },
    ]
    
    variable_bounds = [
        (0.01, 0.99),
        (0.01, 0.99),
        (0.01, 0.99),
        (0.01, 0.99),
    ]
    
    success = engine.setup_design_objectives(
        objectives=objectives,
        variable_bounds=variable_bounds,
    )
    
    print(f"\n设计目标配置{'成功' if success else '失败'}")
    
    status = engine.get_component_status()
    print(f"\n组件状态:")
    print(f"  - 目标已配置: {status['pinn_nsga3']['objectives_configured']}")
    
    return engine


def example_3_complete_fused_optimization():
    """
    示例3: 完整的融合优化流程
    
    这是核心的"一键式"智能工程设计示例
    """
    print("\n" + "=" * 70)
    print("示例3: 完整的融合优化流程 (PINN + NSGA-III)")
    print("=" * 70)
    
    engine = ApeironEngine()
    
    print("\n步骤1: 配置PINN物理问题 (硬约束)")
    print("  - PDE: 二维泊松方程")
    print("  - 约束: 必须严格满足物理场方程")
    
    boundary_conditions = [
        {"type": "dirichlet", "value": 0.0, "region": "x=0"},
        {"type": "dirichlet", "value": 1.0, "region": "x=1"},
    ]
    
    success_pinn = engine.setup_pinn_problem(
        pde_type="poisson",
        input_dim=2,
        output_dim=1,
        domain={"x": (0.0, 1.0), "y": (0.0, 1.0)},
        boundary_conditions=boundary_conditions,
        parameters={"diffusion": 1.0},
    )
    
    print(f"  PINN配置{'成功' if success_pinn else '失败'}")
    
    print("\n步骤2: 配置设计目标 (软约束)")
    print("  - 目标1: 成本最小化")
    print("  - 目标2: 效率最大化")
    print("  - 目标3: 重量最小化")
    print("  - 约束: 可以在帕累托前沿权衡")
    
    objectives = [
        {
            "name": "cost",
            "direction": "minimize",
            "weight": 1.0,
            "evaluation_function": cost_function,
        },
        {
            "name": "efficiency",
            "direction": "maximize",
            "weight": 1.0,
            "evaluation_function": efficiency_function,
        },
        {
            "name": "weight",
            "direction": "minimize",
            "weight": 1.0,
            "evaluation_function": weight_function,
        },
    ]
    
    variable_bounds = [
        (0.1, 0.9),
        (0.1, 0.9),
        (0.1, 0.9),
    ]
    
    success_obj = engine.setup_design_objectives(
        objectives=objectives,
        variable_bounds=variable_bounds,
    )
    
    print(f"  目标配置{'成功' if success_obj else '失败'}")
    
    if not (success_pinn and success_obj):
        print("\n配置失败，跳过优化")
        return engine
    
    print("\n步骤3: 执行融合优化")
    print("  - 融合周期: 3次")
    print("  - PINN迭代/周期: 50次")
    print("  - NSGA-III代数/周期: 5次")
    print("\n  融合流程:")
    print("    1. PINN训练 (硬约束满足)")
    print("    2. 梯度提取 → 指导NSGA-III变异")
    print("    3. NSGA-III进化 (软约束优化)")
    print("    4. 帕累托前沿 → 指导PINN训练")
    print("    5. 重复...")
    
    def cycle_callback(cycle_idx, cycle_result):
        print(f"\n  [周期 {cycle_idx + 1}/3] 完成:")
        print(f"    - PINN损失: {cycle_result.pinn_loss:.4e}")
        print(f"    - 帕累托大小: {cycle_result.pareto_size}")
    
    result = engine.solve_with_fused_optimization(
        cycles=3,
        pinn_iterations_per_cycle=50,
        nsga3_generations_per_cycle=5,
        callback=cycle_callback,
    )
    
    print("\n" + "-" * 70)
    print("优化结果")
    print("-" * 70)
    
    if result.success:
        print(f"\n✓ 优化成功!")
        
        pareto = result.pareto_front
        if pareto and pareto.size() > 0:
            print(f"\n帕累托前沿包含 {pareto.size()} 个非支配解")
            
            all_objectives = []
            for ind in pareto.individuals[:10]:
                all_objectives.append(ind.objectives)
            
            if all_objectives:
                all_objectives = np.array(all_objectives)
                print(f"\n目标范围 (前10个解):")
                for i, obj_name in enumerate(["cost", "efficiency", "weight"]):
                    if i < all_objectives.shape[1]:
                        min_val = all_objectives[:, i].min()
                        max_val = all_objectives[:, i].max()
                        print(f"  - {obj_name}: [{min_val:.3f}, {max_val:.3f}]")
        
        if result.best_design:
            print(f"\n★ 妥协解 (加权折中):")
            print(f"    设计变量: {result.best_design.variables}")
            print(f"    约束违反: {result.best_design.constraint_violation:.4e}")
            
            if result.design_objectives_values:
                for name, val in result.design_objectives_values.items():
                    print(f"    {name}: {val:.4f}")
        
        print(f"\n总耗时: {result.metadata.get('total_time', 'N/A'):.2f} 秒")
        
    else:
        print(f"\n✗ 优化失败: {result.error_message}")
    
    return engine, result


def example_4_independent_modes():
    """
    示例4: 独立使用PINN或NSGA-III
    """
    print("\n" + "=" * 70)
    print("示例4: 独立使用PINN或NSGA-III")
    print("=" * 70)
    
    engine = ApeironEngine()
    
    print("\nA. PINN-only模式:")
    print("  只使用物理信息神经网络求解偏微分方程")
    print("  用途: 纯物理问题求解、基准测试")
    
    engine.setup_pinn_problem(
        pde_type="heat",
        input_dim=2,
        output_dim=1,
        domain={"x": (0.0, 1.0), "y": (0.0, 1.0)},
        parameters={"diffusivity": 0.1},
    )
    
    print("\nB. NSGA-III-only模式:")
    print("  只使用多目标进化算法优化设计目标")
    print("  用途: 无物理约束的纯设计优化")
    
    engine2 = ApeironEngine()
    engine2.setup_design_objectives(
        objectives=[
            {"name": "f1", "direction": "minimize", "weight": 1.0, "evaluation_function": lambda x: float(x[0])},
            {"name": "f2", "direction": "minimize", "weight": 1.0, "evaluation_function": lambda x: float(1 - x[0])},
        ],
        variable_bounds=[(0.0, 1.0)],
    )
    
    print("\nC. 融合模式 (推荐):")
    print("  PINN + NSGA-III 深度融合")
    print("  优点:")
    print("    1. 物理硬约束严格满足")
    print("    2. 设计软约束多目标权衡")
    print("    3. 梯度信息加速进化搜索")
    print("    4. 帕累托信息引导PINN训练")
    print("  适用: 智能工程设计、结构优化、器件设计等")
    
    return engine


def main():
    """
    主函数: 运行所有示例
    """
    print("\n" + "=" * 70)
    print("Apeiron 系统: PINN + NSGA-III 融合优化")
    print("=" * 70)
    print("\n本演示展示:")
    print("  1. 物理场方程作为硬约束 (PINN)")
    print("  2. 设计目标作为软约束 (NSGA-III多目标优化)")
    print("  3. 梯度引导进化算法")
    print("  4. 帕累托引导PINN训练")
    print("  5. 真正的'一键式'智能工程设计")
    
    example_1_basic_pinn_setup()
    example_2_design_objectives_setup()
    engine3, result3 = example_3_complete_fused_optimization()
    example_4_independent_modes()
    
    print("\n" + "=" * 70)
    print("演示完成!")
    print("=" * 70)
    print("\n下一步:")
    print("  1. 根据具体工程问题定制PDE方程")
    print("  2. 定义合适的设计变量和目标函数")
    print("  3. 调整融合周期和迭代次数")
    print("  4. 分析帕累托前沿选择最优设计")


if __name__ == "__main__":
    main()
