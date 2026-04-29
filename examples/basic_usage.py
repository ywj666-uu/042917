"""
Apeiron System - Basic Usage Example
======================================

This example demonstrates the core functionality of the Apeiron adaptive meta-programming system.

Key features demonstrated:
1. Feature distillation from various input types
2. Dynamic neural network topology generation
3. Quantum-inspired parameter optimization
4. High-dimensional latent space exploration
5. Creative code generation
6. Physics constraint validation
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from apeiron import ApeironEngine, Configuration
from apeiron.feature_distillation.distiller import FeatureDistiller, LatentRepresentation
from apeiron.topology.generator import TopologyGenerator, NetworkArchitecture
from apeiron.quantum_optimizer.optimizer import QuantumOptimizer
from apeiron.latent_space.explorer import LatentSpaceExplorer
from apeiron.code_generation.generator import CodeGenerator
from apeiron.physics_constraints.constraints import PhysicsConstraintEngine


def example_1_feature_distillation():
    """Example 1: Feature Distillation from different input types"""
    print("\n" + "="*60)
    print("Example 1: Feature Distillation")
    print("="*60)
    
    config = Configuration()
    distiller = FeatureDistiller(config.feature_distillation)
    
    print("\n1.1 Distilling features from text input...")
    text_input = "Create a neural network for image classification"
    latent_from_text = distiller.distill(text_input)
    print(f"   Input: '{text_input}'")
    print(f"   Latent vector shape: {latent_from_text.vector.shape}")
    print(f"   Reconstruction error: {latent_from_text.metadata['reconstruction_error']:.6f}")
    
    print("\n1.2 Distilling features from numeric input...")
    numeric_input = np.random.randn(128)
    latent_from_numeric = distiller.distill(numeric_input)
    print(f"   Input shape: {numeric_input.shape}")
    print(f"   Latent vector shape: {latent_from_numeric.vector.shape}")
    print(f"   Feature mean: {latent_from_numeric.metadata['raw_feature_mean']:.4f}")
    
    print("\n1.3 Distilling features from mixed dictionary input...")
    dict_input = {
        "description": "Optimization problem with constraints",
        "dimensions": 10,
        "constraints": ["x > 0", "sum(x) = 1"]
    }
    latent_from_dict = distiller.distill(dict_input)
    print(f"   Input: Dictionary with text and numeric data")
    print(f"   Latent vector shape: {latent_from_dict.vector.shape}")
    
    return latent_from_text, latent_from_numeric, latent_from_dict


def example_2_topology_generation(latent_features):
    """Example 2: Dynamic Topology Generation"""
    print("\n" + "="*60)
    print("Example 2: Dynamic Topology Generation")
    print("="*60)
    
    config = Configuration()
    topology_gen = TopologyGenerator(config.topology)
    
    print("\n2.1 Generating architecture for code generation task...")
    architecture = topology_gen.generate(
        latent_features,
        task_type="code_generation",
        num_generations=5
    )
    
    print(f"   Generated {len(architecture)} layers")
    print(f"   Input shape: {architecture.input_shape}")
    print(f"   Output shape: {architecture.output_shape}")
    print(f"   Fitness score: {architecture.fitness:.4f}")
    print(f"   Total parameters: {architecture._calculate_total_params():,}")
    
    print("\n   Layer details:")
    for i, layer in enumerate(architecture.layers):
        print(f"      Layer {i+1}: {layer.layer_type} - {layer.units} units, activation={layer.activation}")
    
    print("\n2.2 Getting evolution statistics...")
    stats = topology_gen.get_population_stats()
    print(f"   Population size: {stats['population_size']}")
    print(f"   Best fitness: {stats['fitness']['max']:.4f}")
    
    return architecture


def example_3_quantum_optimization(latent_features, architecture):
    """Example 3: Quantum-Inspired Optimization"""
    print("\n" + "="*60)
    print("Example 3: Quantum-Inspired Parameter Optimization")
    print("="*60)
    
    config = Configuration()
    optimizer = QuantumOptimizer(config.quantum_optimizer)
    
    print("\n3.1 Running quantum optimization...")
    print(f"   Number of qubits: {config.quantum_optimizer.num_qubits}")
    print(f"   Number of VQC layers: {config.quantum_optimizer.num_layers}")
    print(f"   Using quantum annealing: {config.quantum_optimizer.use_quantum_annealing}")
    
    result = optimizer.optimize(
        latent_features,
        architecture,
        epochs=10
    )
    
    print(f"\n   Optimization result:")
    print(f"   Optimal parameters shape: {result['params'].shape}")
    print(f"   Number of evaluations: {result['metrics']['total_evaluations']}")
    print(f"   Final loss: {result['history'][-1] if result['history'] else 'N/A'}")
    
    print("\n3.2 Getting optimization statistics...")
    stats = optimizer.get_optimization_stats()
    print(f"   Best loss achieved: {stats['best_loss']:.6f}")
    print(f"   VQC parameters: {stats['vqc_info']['num_params']}")
    
    return result


def example_4_latent_space_exploration(optimized_params):
    """Example 4: High-Dimensional Latent Space Exploration"""
    print("\n" + "="*60)
    print("Example 4: High-Dimensional Latent Space Exploration")
    print("="*60)
    
    config = Configuration()
    explorer = LatentSpaceExplorer(config.latent_space)
    
    start_point = np.random.randn(config.latent_space.dimension)
    
    print("\n4.1 Exploring latent space for creative code generation...")
    print(f"   Latent dimension: {config.latent_space.dimension}")
    print(f"   Number of walkers: {config.latent_space.num_walkers}")
    print(f"   Walk steps per walker: {config.latent_space.walk_steps}")
    print(f"   Exploration rate: {config.latent_space.exploration_rate}")
    
    walk_result = explorer.explore(
        start_point,
        optimized_params,
        task_type="code_generation"
    )
    
    print(f"\n   Exploration result:")
    print(f"   Number of explored regions: {len(walk_result.explored_regions)}")
    print(f"   Best path score: {walk_result.metadata['best_score']:.4f}")
    print(f"   Path length: {len(walk_result.path)} points")
    
    print("\n4.2 Refining point with feedback...")
    feedback = {
        "score": 0.8,
        "direction": np.ones(config.latent_space.dimension) * 0.1
    }
    
    refined_point = explorer.refine(walk_result.final_point, feedback, num_iterations=5)
    print(f"   Original point norm: {np.linalg.norm(walk_result.final_point):.4f}")
    print(f"   Refined point norm: {np.linalg.norm(refined_point):.4f}")
    
    return walk_result


def example_5_code_generation(latent_features):
    """Example 5: Creative Code Generation"""
    print("\n" + "="*60)
    print("Example 5: Creative Code Generation")
    print("="*60)
    
    config = Configuration()
    code_gen = CodeGenerator(config.code_generation)
    
    print("\n5.1 Generating function template...")
    function_code = code_gen.generate(
        latent_features,
        task_type="code_generation"
    )
    
    print("\n   Generated function code:")
    print("-" * 50)
    print(function_code)
    print("-" * 50)
    
    print("\n5.2 Generating neural network class...")
    nn_code = code_gen.generate(
        latent_features,
        task_type="neural_network"
    )
    
    print("\n   Generated neural network code:")
    print("-" * 50)
    print(nn_code)
    print("-" * 50)
    
    print("\n5.3 Generating optimization module...")
    opt_code = code_gen.generate(
        latent_features,
        task_type="optimization"
    )
    
    print("\n   Generated optimization code:")
    print("-" * 50)
    print(opt_code)
    print("-" * 50)
    
    print("\n5.4 Getting generation statistics...")
    stats = code_gen.get_generation_stats()
    print(f"   Vocabulary size: {stats['vocab_size']}")
    print(f"   Number of generations: {stats['num_generations']}")
    
    return function_code, nn_code, opt_code


def example_6_physics_constraints():
    """Example 6: Physics Constraint Validation"""
    print("\n" + "="*60)
    print("Example 6: Physics Constraint Validation")
    print("="*60)
    
    config = Configuration()
    physics_engine = PhysicsConstraintEngine(config.physics)
    
    print("\n6.1 Validating structural design...")
    structure = {
        "type": "beam",
        "material": "steel",
        "length": 5.0,
        "width": 0.3,
        "height": 0.5,
        "load": 5000.0,
        "support_type": "simply_supported"
    }
    
    result = physics_engine.validate(structure)
    
    print(f"   Structure: Steel beam ({structure['length']}m x {structure['width']}m x {structure['height']}m)")
    print(f"   Valid: {result['valid']}")
    print(f"   Overall score: {result['overall_score']:.4f}")
    print(f"   Violations: {result['total_violations']}")
    
    print("\n6.2 Validating energy system...")
    energy_system = {
        "type": "heat_engine",
        "kinetic_energy": 100.0,
        "potential_energy": 200.0,
        "thermal_energy": 50.0,
        "initial_energy": 350.0,
        "efficiency": 0.40,
        "temperature_hot": 500.0,
        "temperature_cold": 300.0
    }
    
    energy_result = physics_engine.validate(energy_system)
    
    print(f"   Carnot efficiency limit: {1 - 300/500:.3f}")
    print(f"   System efficiency: {energy_system['efficiency']:.3f}")
    print(f"   Valid: {energy_result['valid']}")
    print(f"   Overall score: {energy_result['overall_score']:.4f}")
    
    print("\n6.3 Validating molecular design...")
    molecule = {
        "atoms": [
            {"element": "C", "position": [0.0, 0.0, 0.0], "formal_charge": 0},
            {"element": "C", "position": [1.54, 0.0, 0.0], "formal_charge": 0},
            {"element": "H", "position": [-0.5, 0.5, 0.5], "formal_charge": 0},
            {"element": "H", "position": [-0.5, -0.5, -0.5], "formal_charge": 0},
            {"element": "H", "position": [2.04, 0.5, 0.5], "formal_charge": 0},
            {"element": "H", "position": [2.04, -0.5, -0.5], "formal_charge": 0},
        ],
        "bonds": [
            {"atom1": 0, "atom2": 1, "order": "single"},
            {"atom1": 0, "atom2": 2, "order": "single"},
            {"atom1": 0, "atom2": 3, "order": "single"},
            {"atom1": 1, "atom2": 4, "order": "single"},
            {"atom1": 1, "atom2": 5, "order": "single"},
        ],
        "molecular_weight": 30.07,
        "logP": 1.0,
        "num_hbd": 0,
        "num_hba": 0,
        "num_rotatable": 1
    }
    
    mol_result = physics_engine.validate(molecule)
    
    print(f"   Molecule: Ethane-like structure")
    print(f"   Molecular weight: {molecule['molecular_weight']}")
    print(f"   Valid: {mol_result['valid']}")
    print(f"   Overall score: {mol_result['overall_score']:.4f}")
    
    print("\n6.4 Getting validation statistics...")
    stats = physics_engine.get_validation_stats()
    print(f"   Active constraints: {stats['active_constraints']}")
    print(f"   Number of validations: {stats['num_validations']}")
    
    return result, energy_result, mol_result


def example_7_full_pipeline():
    """Example 7: Complete Apeiron Pipeline"""
    print("\n" + "="*60)
    print("Example 7: Complete Apeiron Pipeline")
    print("="*60)
    
    print("\n7.1 Initializing Apeiron Engine...")
    config = Configuration()
    engine = ApeironEngine(config)
    
    print("\n7.2 Displaying component status...")
    status = engine.get_component_status()
    for component, info in status.items():
        print(f"   {component}: {info['status']}")
    
    print("\n7.3 Running full processing pipeline...")
    input_data = {
        "task": "Create a neural network optimizer",
        "description": "Need an adaptive optimization module with constraints",
        "dimensions": 10,
        "constraints": ["non-negative", "sum to 1"]
    }
    
    result = engine.process(
        input_data,
        task_type="optimization"
    )
    
    print(f"\n   Pipeline result:")
    print(f"   Success: {result.success}")
    if result.generated_code:
        print(f"   Generated code length: {len(result.generated_code)}")
    if result.network_architecture:
        print(f"   Network layers: {len(result.network_architecture.layers)}")
    if result.optimization_history:
        print(f"   Optimization steps: {len(result.optimization_history)}")
    
    if result.metadata:
        print(f"\n   Performance metrics:")
        for key, value in result.metadata.items():
            if "time" in key:
                print(f"      {key}: {value:.4f}s")
    
    print("\n7.4 Adaptive refinement with feedback...")
    if result.success:
        feedback = {
            "score": 0.7,
            "direction": np.ones(128) * 0.05
        }
        
        refined_result = engine.adaptive_refine(
            result,
            feedback,
            iterations=3
        )
        
        print(f"   Refinement complete")
        if refined_result.generated_code:
            print(f"   Refined code length: {len(refined_result.generated_code)}")
    
    return result


def main():
    """Run all examples"""
    print("\n" + "#"*60)
    print("#   Apeiron System - Demonstration")
    print("#   Adaptive Meta-Programming with Reverse Feature Distillation")
    print("#"*60)
    
    print("\n" + "-"*60)
    print("Running Component Examples")
    print("-"*60)
    
    latent_text, latent_num, latent_dict = example_1_feature_distillation()
    
    architecture = example_2_topology_generation(latent_text)
    
    opt_result = example_3_quantum_optimization(latent_text, architecture)
    
    walk_result = example_4_latent_space_exploration(opt_result)
    
    code_results = example_5_code_generation(latent_text)
    
    physics_results = example_6_physics_constraints()
    
    print("\n" + "-"*60)
    print("Running Full Pipeline Example")
    print("-"*60)
    
    pipeline_result = example_7_full_pipeline()
    
    print("\n" + "#"*60)
    print("#   Demonstration Complete")
    print("#"*60)
    
    print("\nSummary:")
    print(f"  - Feature distillation: Generated {len(latent_text)}D latent vectors")
    print(f"  - Topology generation: Created {len(architecture)} layer network")
    print(f"  - Quantum optimization: Used {opt_result['metrics']['num_qubits']} qubits")
    print(f"  - Latent exploration: Explored {len(walk_result.explored_regions)} regions")
    print(f"  - Code generation: Generated {len(code_results)} code snippets")
    print(f"  - Physics validation: Checked {len(physics_results)} constraint types")


if __name__ == "__main__":
    main()
