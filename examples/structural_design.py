"""
Apeiron System - Structural Design Example
===========================================

This example demonstrates how Apeiron can be used for:
1. Analyzing structural requirements from natural language
2. Generating optimized structural designs
3. Validating against physics constraints (structural stability)
4. Generating implementation code

Use case: Automated bridge design with structural validation
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from apeiron import ApeironEngine, Configuration
from apeiron.feature_distillation.distiller import FeatureDistiller
from apeiron.topology.generator import TopologyGenerator
from apeiron.latent_space.explorer import LatentSpaceExplorer
from apeiron.code_generation.generator import CodeGenerator
from apeiron.physics_constraints.constraints import PhysicsConstraintEngine, StructuralStabilityConstraint


def analyze_structural_requirements(requirements: str) -> dict:
    """
    Analyze structural requirements from natural language
    """
    print("\n" + "="*60)
    print("Step 1: Analyzing Structural Requirements")
    print("="*60)
    
    print(f"\nRequirements: {requirements}")
    
    config = Configuration()
    distiller = FeatureDistiller(config.feature_distillation)
    
    latent_features = distiller.distill(requirements)
    
    print(f"\n   Extracted latent features (shape: {latent_features.vector.shape})")
    print(f"   Feature importance (top 5):")
    
    if latent_features.variance is not None:
        top_indices = np.argsort(latent_features.variance)[-5:][::-1]
        for idx in top_indices:
            print(f"      Dimension {idx}: importance = {latent_features.variance[idx]:.4f}")
    
    return latent_features


def generate_structural_architecture(latent_features: dict) -> dict:
    """
    Generate optimal structural architecture based on features
    """
    print("\n" + "="*60)
    print("Step 2: Generating Structural Architecture")
    print("="*60)
    
    config = Configuration()
    config.topology.population_size = 30
    config.topology.max_layers = 15
    
    topology_gen = TopologyGenerator(config.topology)
    
    architecture = topology_gen.generate(
        latent_features,
        task_type="structural_design",
        num_generations=10
    )
    
    print(f"\n   Generated architecture:")
    print(f"   - Number of structural elements: {len(architecture.layers)}")
    print(f"   - Fitness score: {architecture.fitness:.4f}")
    print(f"   - Input dimensions: {architecture.input_shape}")
    print(f"   - Output dimensions: {architecture.output_shape}")
    
    print("\n   Structural elements:")
    for i, layer in enumerate(architecture.layers):
        print(f"      Element {i+1}: {layer.layer_type} - {layer.units} units")
        print(f"         Activation: {layer.activation}, Dropout: {layer.dropout:.2%}")
    
    evolution_stats = topology_gen.get_evolution_history()
    if evolution_stats:
        print(f"\n   Evolution history (last 5 generations):")
        for gen in evolution_stats[-5:]:
            print(f"      Gen {gen['generation']}: Best fitness = {gen['best_fitness']:.4f}, "
                  f"Mean = {gen['population_mean_fitness']:.4f}")
    
    return architecture


def explore_design_space(latent_features: dict, architecture: dict) -> dict:
    """
    Explore high-dimensional design space for optimal solutions
    """
    print("\n" + "="*60)
    print("Step 3: Exploring Design Space")
    print("="*60)
    
    config = Configuration()
    config.latent_space.walk_steps = 100
    config.latent_space.num_walkers = 20
    config.latent_space.exploration_rate = 0.4
    
    explorer = LatentSpaceExplorer(config.latent_space)
    
    print(f"\n   Exploration parameters:")
    print(f"   - Latent dimension: {config.latent_space.dimension}")
    print(f"   - Number of walkers: {config.latent_space.num_walkers}")
    print(f"   - Steps per walker: {config.latent_space.walk_steps}")
    print(f"   - Exploration rate: {config.latent_space.exploration_rate}")
    
    walk_result = explorer.explore(
        latent_features,
        {"architecture": architecture.to_dict()},
        task_type="structural_design"
    )
    
    print(f"\n   Exploration results:")
    print(f"   - Explored regions: {len(walk_result.explored_regions)}")
    print(f"   - Best path score: {walk_result.metadata['best_score']:.4f}")
    print(f"   - Total steps taken: {len(walk_result.path)}")
    
    if walk_result.explored_regions:
        print(f"\n   Regional analysis (first 5 regions):")
        for i, region in enumerate(walk_result.explored_regions[:5]):
            print(f"      Region {i+1}:")
            print(f"         Curvature: {region['curvature']:.4f}")
            print(f"         Score: {region['score']:.4f}")
            print(f"         Neighborhood mean: {region['neighborhood_mean']:.4f}")
    
    return walk_result


def validate_structural_design(design_candidate: dict) -> dict:
    """
    Validate structural design against physics constraints
    """
    print("\n" + "="*60)
    print("Step 4: Validating Structural Design")
    print("="*60)
    
    config = Configuration()
    config.physics.safety_margin = 0.20
    config.physics.constraint_types = ["structural", "stability"]
    
    physics_engine = PhysicsConstraintEngine(config.physics)
    
    print(f"\n   Validation parameters:")
    print(f"   - Safety margin: {config.physics.safety_margin:.0%}")
    print(f"   - Constraints: {config.physics.constraint_types}")
    
    bridge_design = {
        "type": "bridge_beam",
        "material": "steel",
        "length": 25.0,
        "width": 12.0,
        "height": 2.5,
        "load": 500000.0,
        "support_type": "simply_supported",
        "spans": 3,
        "max_deflection_limit": 25.0 / 360
    }
    
    print(f"\n   Design to validate:")
    print(f"   - Type: {bridge_design['type']}")
    print(f"   - Material: {bridge_design['material']}")
    print(f"   - Dimensions: {bridge_design['length']}m x {bridge_design['width']}m x {bridge_design['height']}m")
    print(f"   - Design load: {bridge_design['load']/1000:.1f} kN")
    
    validation_result = physics_engine.validate(bridge_design)
    
    print(f"\n   Validation results:")
    print(f"   - Overall valid: {validation_result['valid']}")
    print(f"   - Overall score: {validation_result['overall_score']:.4f}")
    print(f"   - Total violations: {validation_result['total_violations']}")
    
    print(f"\n   Constraint details:")
    for constraint_name, result in validation_result['constraint_results'].items():
        status = "PASS" if result['valid'] else "FAIL"
        print(f"      {constraint_name}: {status} (score: {result['score']:.4f})")
    
    if validation_result['violations']:
        print(f"\n   Violations detected:")
        for violation in validation_result['violations']:
            print(f"      - {violation['type']}: {violation['message']}")
            print(f"        Severity: {violation['severity']}")
    
    return validation_result


def generate_implementation_code(latent_features: dict, 
                                validation_result: dict,
                                is_valid: bool) -> str:
    """
    Generate implementation code based on validated design
    """
    print("\n" + "="*60)
    print("Step 5: Generating Implementation Code")
    print("="*60)
    
    config = Configuration()
    
    if is_valid:
        print("\n   Design is valid. Generating structural analysis code...")
        task_type = "data_processing"
    else:
        print("\n   Design needs refinement. Generating optimization code...")
        task_type = "optimization"
    
    code_gen = CodeGenerator(config.code_generation)
    
    code = code_gen.generate(
        latent_features,
        task_type=task_type
    )
    
    print(f"\n   Generated code:")
    print("-" * 60)
    print(code)
    print("-" * 60)
    
    stats = code_gen.get_generation_stats()
    print(f"\n   Code generation stats:")
    print(f"   - Vocabulary size: {stats['vocab_size']}")
    print(f"   - Generations this session: {stats['num_generations']}")
    
    return code


def main():
    """
    Complete structural design workflow
    """
    print("\n" + "#"*60)
    print("#   Apeiron System - Structural Design Workflow")
    print("#   Automated Bridge Design with Physics Validation")
    print("#"*60)
    
    requirements = """
    Design a steel beam bridge with the following requirements:
    - Span length: 25 meters
    - Width: 12 meters
    - Height: 2.5 meters
    - Maximum load: 500 kN
    - Material: Structural steel
    - Support type: Simply supported at both ends
    - Must meet structural stability requirements
    - Safety factor: 1.5
    """
    
    print("\n" + "="*60)
    print("Structural Design Workflow")
    print("="*60)
    
    latent_features = analyze_structural_requirements(requirements)
    
    architecture = generate_structural_architecture(latent_features)
    
    exploration_result = explore_design_space(latent_features, architecture)
    
    validation_result = validate_structural_design(exploration_result.final_point)
    
    code = generate_implementation_code(
        exploration_result.final_point,
        validation_result,
        validation_result['valid']
    )
    
    print("\n" + "#"*60)
    print("#   Workflow Complete")
    print("#"*60)
    
    print("\nSummary:")
    print(f"  1. Requirements analyzed: {len(latent_features.vector)}D latent space")
    print(f"  2. Architecture generated: {len(architecture.layers)} structural elements")
    print(f"  3. Design space explored: {len(exploration_result.explored_regions)} regions")
    print(f"  4. Validation: {'PASSED' if validation_result['valid'] else 'NEEDS REFINEMENT'} "
          f"(score: {validation_result['overall_score']:.2f})")
    print(f"  5. Code generated: {len(code)} characters")
    
    if validation_result['valid']:
        print("\n✓ Design is structurally sound and ready for implementation!")
    else:
        print("\n⚠ Design requires refinement. Use adaptive_refine() with feedback.")


if __name__ == "__main__":
    main()
