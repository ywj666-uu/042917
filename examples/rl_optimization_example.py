"""
Apeiron System - RL Optimization and Pluggable Constraints Example
================================================================

This example demonstrates the reinforcement learning-based parameter optimization engine
that transforms the system from "passive validation" to "active solving".

Key features demonstrated:
1. RL optimization engine with constraint violation as negative reward
2. ActiveSolver for automatic parameter search
3. Pluggable constraint architecture
4. Custom constraint definition
5. Physics field equations (Poisson, Heat, Wave, Maxwell, Navier-Stokes)
6. Simulation data import (CFD/FEA)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from typing import Dict, Any, List
from dataclasses import dataclass, field

from apeiron import (
    ApeironEngine,
    Configuration,
    RLOptimizerConfig,
    RLOptimizationEngine,
    ActiveSolver,
    RLAlgorithm,
    ConstraintInterface,
    ConstraintResult,
    ConstraintMetadata,
    ConstraintParameter,
    ConstraintCategory,
    ConstraintType,
    register_constraint,
    PoissonEquation,
    HeatEquation,
    WaveEquation,
    MaxwellEquation,
    NavierStokesEquation
)


def example_1_active_solver_basic():
    """Example 1: Basic ActiveSolver usage - From Passive -> Active"""
    print("\n" + "="*70)
    print("Example 1: ActiveSolver - From Passive Validation to Active Solving")
    print("="*70)
    
    print("\nKey Concept:")
    print("  Traditional approach: Generate parameters -> Validate (Passive)")
    print("  New approach:       Define constraints -> RL searches for valid solution (Active)")
    print()
    print("  Constraint violation degree is used as negative reward.")
    print("  The RL agent learns to minimize constraint violations.")
    
    print("\n1.1 Creating RL Optimizer Configuration...")
    rl_config = RLOptimizerConfig(
        algorithm=RLAlgorithm.PPO,
        state_dim=16,
        action_dim=8,
        max_episodes=100,
        max_steps_per_episode=50,
        learning_rate=3e-4,
        gamma=0.99,
        violation_penalty_base=-10.0,
        success_bonus=100.0,
        use_curriculum_learning=True,
        use_prioritized_replay=True
    )
    
    print(f"   Algorithm: {rl_config.algorithm.value}")
    print(f"   State dimension: {rl_config.state_dim}")
    print(f"   Action dimension: {rl_config.action_dim}")
    print(f"   Max episodes: {rl_config.max_episodes}")
    print(f"   Violation penalty: {rl_config.violation_penalty_base}")
    print(f"   Success bonus: {rl_config.success_bonus}")
    
    print("\n1.2 Creating ActiveSolver...")
    solver = ActiveSolver(config=rl_config)
    
    print("\n1.3 Adding built-in constraints...")
    print("   Available constraints:", solver.engine.constraints if hasattr(solver.engine, 'constraints') else 'Empty (will add)')
    
    print("\n   Adding structural_stability constraint...")
    solver.add_constraint("structural_stability", params={"safety_margin": 0.2})
    
    print("   Adding energy_conservation constraint...")
    solver.add_constraint("energy_conservation")
    
    print("   Adding molecular_design constraint...")
    solver.add_constraint("molecular_design", params={"max_molecular_weight": 500.0})
    
    print("\n1.4 Setting up state-to-parameters mapping...")
    def state_to_params(state: np.ndarray) -> Dict[str, Any]:
        return {
            "values": state,
            "observation": state,
            "length": float(abs(state[0]) * 10 + 1),
            "width": float(abs(state[1]) + 0.1),
            "height": float(abs(state[2]) + 0.1),
            "load": float(abs(state[3]) * 10000),
        }
    
    solver.setup(state_to_params=state_to_params)
    
    print("\n1.5 Actively searching for valid solution (this is the 'Active Solving' step)...")
    print("   The RL agent will explore parameter space and learn from constraint violations.")
    print()
    print("   Reward function:")
    print("     - Base reward: Based on constraint satisfaction score (0-1)")
    print("     - Negative feedback: Penalty proportional to constraint violation")
    print("     - Positive feedback: Bonus for satisfying all constraints")
    print()
    print("   Training for 50 episodes (limited for demonstration)...")
    
    solution = solver.solve(max_episodes=50, max_attempts=1)
    
    if solution:
        print(f"\n   ✓ Solution found!")
        print(f"      Episode: {solution.episode}")
        print(f"      Total score: {solution.total_score:.4f}")
        print(f"      All constraints valid: {solution.all_valid}")
        print(f"      Training reward: {solution.training_reward:.2f}")
        print(f"\n      Constraint scores:")
        for name, score in solution.constraint_scores.items():
            print(f"        {name}: {score:.4f}")
    else:
        print("\n   ✗ No valid solution found in limited episodes")
        print("   (In real use, increase max_episodes for better results)")
    
    print("\n1.6 Getting training statistics...")
    stats = solver.get_training_stats()
    if "valid_solutions_found" in str(stats):
        print(f"   Valid solutions found: {stats.get('valid_solutions_found', 0)}")
    
    return solution


@register_constraint("custom_beam_constraint")
class CustomBeamConstraint(ConstraintInterface):
    """
    Example of a custom pluggable constraint.
    This constraint validates beam design parameters for a bridge beam.
    """
    
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="custom_beam_constraint",
            description="Custom beam design constraint for bridge engineering",
            version="1.0.0",
            author="Apeiron System",
            category=ConstraintCategory.STRUCTURAL,
            constraint_type=ConstraintType.INEQUALITY,
            parameters=[
                ConstraintParameter(
                    name="max_length",
                    param_type="float",
                    description="Maximum allowed beam length",
                    default_value=20.0,
                    min_value=1.0,
                    max_value=100.0,
                    unit="meters",
                    required=True
                ),
                ConstraintParameter(
                    name="min_aspect_ratio",
                    param_type="float",
                    description="Minimum height/width ratio",
                    default_value=1.5,
                    min_value=0.5,
                    max_value=10.0
                ),
                ConstraintParameter(
                    name="allowable_stress",
                    param_type="float",
                    description="Maximum allowable stress",
                    default_value=250e6,
                    min_value=0.0,
                    unit="Pa"
                )
            ],
            tags=["beam", "bridge", "structural", "custom"]
        )
    
    def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
        max_length = self._parameters.get("max_length", 20.0)
        min_aspect_ratio = self._parameters.get("min_aspect_ratio", 1.5)
        allowable_stress = self._parameters.get("allowable_stress", 250e6)
        
        violations = []
        score = 1.0
        
        length = params.get("length", 10.0)
        width = params.get("width", 0.5)
        height = params.get("height", 0.8)
        load = params.get("load", 1000.0)
        
        if length > max_length:
            violation = {
                "parameter": "length",
                "value": length,
                "limit": max_length,
                "type": "exceeds_maximum"
            }
            violations.append(violation)
            score *= 0.5
        
        aspect_ratio = height / width if width > 0 else 0
        if aspect_ratio < min_aspect_ratio:
            violation = {
                "parameter": "aspect_ratio",
                "value": aspect_ratio,
                "limit": min_aspect_ratio,
                "type": "below_minimum"
            }
            violations.append(violation)
            score *= 0.7
        
        if width > 0 and height > 0:
            section_modulus = (width * height ** 2) / 6
            bending_stress = (load * length / 4) / (section_modulus + 1e-10)
            
            if bending_stress > allowable_stress:
                violation = {
                    "parameter": "bending_stress",
                    "value": bending_stress,
                    "limit": allowable_stress,
                    "type": "exceeds_maximum"
                }
                violations.append(violation)
                score *= 0.3
        
        valid = len(violations) == 0
        
        return ConstraintResult(
            valid=valid,
            score=score,
            constraint_type=self.name,
            violations=violations,
            details={
                "length": length,
                "width": width,
                "height": height,
                "aspect_ratio": aspect_ratio
            }
        )


def example_2_custom_constraint():
    """Example 2: Custom Pluggable Constraint"""
    print("\n" + "="*70)
    print("Example 2: Custom Pluggable Constraint")
    print("="*70)
    
    print("\nKey Concept:")
    print("  Users can extend the constraint types by inheriting from ConstraintInterface")
    print("  and registering with @register_constraint decorator.")
    print()
    print("  Architecture:")
    print("    ┌─────────────────────────────────────────────────────┐")
    print("    │              Constraint Interface                    │")
    print("    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │")
    print("    │  │   Built-in  │  │   Custom    │  │  External   │  │")
    print("    │  │ Constraints │  │ Constraints │  │    Data     │  │")
    print("    │  │             │  │             │  │  (CFD/FEA)  │  │")
    print("    │  └─────────────┘  └─────────────┘  └─────────────┘  │")
    print("    └─────────────────────────────────────────────────────┘")
    
    print("\n2.1 Using the @register_constraint decorator...")
    print("   CustomBeamConstraint has been registered with name:")
    print("   - Name: custom_beam_constraint")
    print("   - Category: Structural")
    print("   - Parameters: max_length, min_aspect_ratio, allowable_stress")
    
    print("\n2.2 Evaluating custom constraint...")
    constraint = CustomBeamConstraint()
    constraint.initialize({
        "max_length": 15.0,
        "min_aspect_ratio": 1.5,
        "allowable_stress": 250e6
    })
    
    test_params = {
        "length": 12.0,
        "width": 0.4,
        "height": 0.8,
        "load": 5000.0
    }
    
    result = constraint.evaluate(test_params)
    
    print(f"\n   Test parameters:")
    print(f"     Length: {test_params['length']} m")
    print(f"     Width: {test_params['width']} m")
    print(f"     Height: {test_params['height']} m")
    print(f"     Load: {test_params['load']} N")
    
    print(f"\n   Evaluation result:")
    print(f"     Valid: {result.valid}")
    print(f"     Score: {result.score:.4f}")
    print(f"     Violations: {len(result.violations)}")
    
    if result.violations:
        print(f"\n   Violations details:")
        for v in result.violations:
            print(f"     - {v['parameter']}: {v['value']} (limit: {v['limit']})")
    
    print("\n2.3 Accessing constraint metadata...")
    meta = constraint.metadata
    print(f"   Name: {meta.name}")
    print(f"   Description: {meta.description}")
    print(f"   Category: {meta.category.value}")
    print(f"   Parameters: {[p.name for p in meta.parameters]}")
    
    return constraint


def example_3_field_equations():
    """Example 3: Physics Field Equations"""
    print("\n" + "="*70)
    print("Example 3: Physics Field Equations as Constraints")
    print("="*70)
    
    print("\nAvailable field equations:")
    print("  - PoissonEquation: Electrostatics, Gravitation, Heat conduction")
    print("  - HeatEquation: Temperature distribution over time")
    print("  - WaveEquation: Wave propagation (acoustics, electromagnetics)")
    print("  - MaxwellEquation: Electromagnetic field equations")
    print("  - NavierStokesEquation: Fluid dynamics (CFD)")
    
    print("\n3.1 Poisson Equation (for heat conduction...")
    poisson = PoissonEquation()
    print(f"   Name: {poisson.metadata.name}")
    print(f"   Description: {poisson.metadata.description}")
    
    print("\n3.2 Heat Equation...")
    heat = HeatEquation()
    print(f"   Name: {heat.metadata.name}")
    
    print("\n3.3 Wave Equation...")
    wave = WaveEquation()
    print(f"   Name: {wave.metadata.name}")
    
    print("\n3.4 Maxwell Equations...")
    maxwell = MaxwellEquation()
    print(f"   Name: {maxwell.metadata.name}")
    
    print("\n3.5 Navier-Stokes Equations (for CFD)...")
    navier = NavierStokesEquation()
    print(f"   Name: {navier.metadata.name}")
    
    return poisson


def example_4_full_integration_with_engine():
    """Example 4: Full Integration with ApeironEngine"""
    print("\n" + "="*70)
    print("Example 4: Full Integration with ApeironEngine")
    print("="*70)
    
    print("\nKey Concept:")
    print("  The RL engine and ActiveSolver are fully integrated into")
    print("  the main ApeironEngine for seamless use.")
    
    print("\n4.1 Initializing ApeironEngine...")
    config = Configuration()
    
    config.rl_optimizer.max_episodes = 30
    config.rl_optimizer.max_steps_per_episode = 20
    config.rl_optimizer.violation_penalty_scale = 2.0
    
    engine = ApeironEngine(config)
    
    print("\n4.2 Getting component status (includes RL engine)...")
    status = engine.get_component_status()
    for component, info in status.items():
        if "rl" in component.lower() or "solver" in component.lower():
            print(f"   {component}:")
            for key, value in info.items():
                if key != 'config':
                    print(f"     {key}: {value}")
    
    print("\n4.3 Listing available constraints...")
    available = engine.list_available_constraints()
    print(f"   Available constraints: {available}")
    
    print("\n4.4 Getting constraint info...")
    for name in available[:3]:
        info = engine.get_constraint_info(name)
        if info:
            print(f"\n   {name}:")
            print(f"     Description: {info.description}")
            print(f"     Category: {info.category.value}")
            print(f"     Parameters: {[p.name for p in info.parameters]}")
    
    print("\n4.5 Adding constraints to the active solver...")
    engine.add_constraint_to_solver("structural_stability", params={"safety_margin": 0.2})
    engine.add_constraint_to_solver("energy_conservation")
    
    print("\n4.6 Setting up custom state-to-params mapping...")
    def my_state_to_params(state: np.ndarray) -> Dict[str, Any]:
        return {
            "values": state,
            "observation": state,
            "length": float(abs(state[0]) * 10 + 2),
            "width": float(abs(state[1]) * 0.5 + 0.1),
            "height": float(abs(state[2]) * 0.8 + 0.1),
            "load": float(abs(state[3]) * 8000),
        }
    
    engine.setup_active_solver(state_to_params=my_state_to_params)
    
    print("\n4.7 Active solving (passive -> active transformation...")
    print("   The engine will now actively search for valid parameters.")
    
    solution = engine.solve_constraints(max_episodes=30, max_attempts=1)
    
    if solution:
        print(f"\n   ✓ Solution found!")
        print(f"      Score: {solution.total_score:.4f}")
        print(f"      Valid: {solution.all_valid}")
    else:
        print("\n   Limited training - no solution found")
        print("   (Increase max_episodes for better results)")
    
    print("\n4.8 Evaluating specific parameters...")
    test_params = {
        "length": 8.0,
        "width": 0.3,
        "height": 0.6,
        "load": 3000.0
    }
    
    eval_result = engine.evaluate_parameters(test_params)
    print(f"\n   Test parameters: {test_params}")
    print(f"   Valid: {eval_result.get('valid', False)}")
    print(f"   Mean score: {eval_result.get('mean_score', 0.0):.4f}")
    
    if "constraint_results" in eval_result:
        for name, result in eval_result["constraint_results"].items():
            print(f"     {name}: valid={result.get('valid', False)}, score={result.get('score', 0.0):.4f}")
    
    return engine, solution


def example_5_reward_function_design():
    """Example 5: Reward Function Design - Constraint Violation as Negative Feedback"""
    print("\n" + "="*70)
    print("Example 5: Reward Function Design")
    print("="*70)
    
    print("\nKey Concept:")
    print("  The reward function is the core of the RL optimization engine.")
    print("  It uses constraint violation degree as NEGATIVE feedback.")
    print()
    print("  Reward = Base Reward - Penalty * Violation_Degree")
    print()
    print("  Penalty Types:")
    print("    - LINEAR: penalty * violation")
    print("    - QUADRATIC: penalty * violation^2 (steeper punishment)")
    print("    - EXPONENTIAL: penalty * e^violation (very strict)")
    print("    - LOGARITHMIC: penalty * log(violation + 1) (milder)")
    
    print("\n5.1 Reward function components:")
    print("   - Base reward: From constraint satisfaction score (0 to 1)")
    print("   - Violation penalty: Proportional to constraint violation")
    print("   - Success bonus: Large bonus for satisfying all constraints")
    print("   - Step penalty: Small penalty per step to encourage efficiency")
    
    print("\n5.2 Configuration options available in RLOptimizerConfig:")
    print("   - violation_penalty_base: Base penalty value")
    print("   - violation_penalty_scale: Scaling factor")
    print("   - success_bonus: Bonus for valid solution")
    print("   - step_penalty: Penalty per timestep")
    print("   - use_curriculum_learning: Adaptive reward shaping")
    
    print("\n5.3 Curriculum Learning (adaptive reward shaping):")
    print("   The system can start with easier constraints and progressively")
    print("   and increases difficulty as the agent learns.")
    print()
    print("   Benefits:")
    print("   - Faster learning in early stages")
    print("   - Better exploration of parameter space")
    print("   - More stable convergence")
    print("   - Higher chance of finding valid solutions")


def main():
    """Run all RL optimization examples"""
    print("\n" + "#"*70)
    print("#   Apeiron System - RL Optimization & Pluggable Constraints")
    print("#   From Passive Validation to Active Solving")
    print("#"*70)
    
    print("\n" + "-"*70)
    print("Introduction")
    print("-"*70)
    
    print("""
The Apeiron system introduces a paradigm shift in constraint-based design:

TRADITIONAL APPROACH (Passive Validation):
  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
  │  Generate   │ ──▶ │  Validate   │ ──▶ │  Reject if  │
  │ Parameters │     │ Constraints │     │   invalid   │
  └──────────────┘     └──────────────┘     └──────────────┘
       Manual trial          Passive check           No learning

NEW APPROACH (Active Solving with RL):
  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
  │  Define    │ ──▶ │  RL Agent   │ ──▶ │  Actively  │
  │Constraints │     │   Learns    │     │   Search   │
  └──────────────┘     └──────────────┘     └──────────────┘
                              │
                              ▼
                    ┌──────────────┐
                    │ Reward from  │
                    │  Constraint  │
                    │   Violation  │
                    └──────────────┘

Key innovation: Constraint violation degree = Negative reward

  - Each constraint violation gives NEGATIVE feedback
  - RL agent learns to AVOID violations
  - System ACTIVELY searches for valid parameter combinations
  - Transforms: "generate then check" → "learn to satisfy"
""")
    
    print("\n" + "-"*70)
    print("Running Examples")
    print("-"*70)
    
    example_1_active_solver_basic()
    
    example_2_custom_constraint()
    
    example_3_field_equations()
    
    example_4_full_integration_with_engine()
    
    example_5_reward_function_design()
    
    print("\n" + "#"*70)
    print("#   Example Complete")
    print("#"*70)
    
    print("\nSummary of key features demonstrated:")
    print("  ✓ RL Optimization Engine")
    print("    - PPO, DQN, Actor-Critic algorithms")
    print("    - Constraint violation as negative reward")
    print("    - Priority replay buffer")
    print("    - Curriculum learning for adaptive reward shaping")
    print()
    print("  ✓ ActiveSolver (Passive → Active transformation")
    print("    - add_constraint(): Built-in or custom constraints")
    print("    - add_field_equation(): Physics field equations")
    print("    - add_simulation_data(): External CFD/FEA data")
    print("    - solve(): Actively search for valid solutions")
    print()
    print("  ✓ Pluggable Constraint Architecture")
    print("    - ConstraintInterface: Abstract base class")
    print("    - @register_constraint: Decorator for registration")
    print("    - ConstraintRegistry: Central registry for discovery")
    print("    - Adapters: Connect to legacy constraints")
    print()
    print("  ✓ Physics Field Equations")
    print("    - Poisson, Heat, Wave equations")
    print("    - Maxwell (Electromagnetics)")
    print("    - Navier-Stokes (Fluid dynamics/CFD)")
    print()
    print("  ✓ Simulation Data Interfaces")
    print("    - CSV, JSON, CFD, FEA formats")
    print("    - Extensible for custom data formats")


if __name__ == "__main__":
    main()
