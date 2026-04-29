"""
Apeiron System - Drug Design Example
=====================================

This example demonstrates how Apeiron can be used for:
1. Analyzing molecular design requirements
2. Exploring chemical space in high-dimensional latent space
3. Generating candidate molecules with specific properties
4. Validating against molecular physics constraints
5. Generating analysis code for drug discovery

Use case: Automated drug molecule design with ADMET property prediction
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from apeiron import ApeironEngine, Configuration
from apeiron.feature_distillation.distiller import FeatureDistiller
from apeiron.topology.generator import TopologyGenerator
from apeiron.quantum_optimizer.optimizer import QuantumOptimizer
from apeiron.latent_space.explorer import LatentSpaceExplorer
from apeiron.code_generation.generator import CodeGenerator
from apeiron.physics_constraints.constraints import (
    PhysicsConstraintEngine, 
    MolecularDesignConstraint,
    EnergyConstraint
)


def analyze_drug_requirements(target_profile: dict) -> dict:
    """
    Analyze drug design requirements and extract latent features
    """
    print("\n" + "="*60)
    print("Step 1: Analyzing Drug Design Requirements")
    print("="*60)
    
    print("\nTarget Profile:")
    for key, value in target_profile.items():
        print(f"   {key}: {value}")
    
    config = Configuration()
    distiller = FeatureDistiller(config.feature_distillation)
    
    input_data = {
        "target": target_profile.get("target", "unknown"),
        "indication": target_profile.get("indication", "unknown"),
        "molecular_weight_range": target_profile.get("molecular_weight", (200, 500)),
        "logP_range": target_profile.get("logP", (-1, 5)),
        "hbd_max": target_profile.get("hbd_max", 5),
        "hba_max": target_profile.get("hba_max", 10),
        "rotatable_max": target_profile.get("rotatable_max", 10),
        "oral_bioavailability": target_profile.get("oral_bioavailability", "high"),
        "blood_brain_barrier": target_profile.get("bbb", "no")
    }
    
    latent_features = distiller.distill(input_data)
    
    print(f"\n   Extracted latent features (shape: {latent_features.vector.shape})")
    print(f"   Reconstruction error: {latent_features.metadata['reconstruction_error']:.6f}")
    
    if latent_features.variance is not None:
        print(f"\n   Key feature dimensions (by importance):")
        sorted_indices = np.argsort(latent_features.variance)[::-1][:8]
        for idx in sorted_indices:
            importance = latent_features.variance[idx]
            value = latent_features.vector[idx]
            print(f"      Dim {idx}: importance={importance:.4f}, value={value:.4f}")
    
    return latent_features


def generate_molecular_architecture(latent_features: dict) -> dict:
    """
    Generate molecular scaffold architecture
    """
    print("\n" + "="*60)
    print("Step 2: Generating Molecular Architecture")
    print("="*60)
    
    config = Configuration()
    config.topology.population_size = 50
    config.topology.max_layers = 20
    config.topology.layer_types = ["dense", "attention", "lstm"]
    
    topology_gen = TopologyGenerator(config.topology)
    
    print(f"\n   Evolution parameters:")
    print(f"   - Population size: {config.topology.population_size}")
    print(f"   - Max layers: {config.topology.max_layers}")
    print(f"   - Mutation rate: {config.topology.mutation_rate}")
    print(f"   - Crossover rate: {config.topology.crossover_rate}")
    
    architecture = topology_gen.generate(
        latent_features,
        task_type="drug_design",
        num_generations=15
    )
    
    print(f"\n   Generated molecular scaffold architecture:")
    print(f"   - Number of building blocks: {len(architecture.layers)}")
    print(f"   - Fitness score: {architecture.fitness:.4f}")
    print(f"   - Total parameters: {architecture._calculate_total_params():,}")
    
    print("\n   Molecular building blocks:")
    for i, layer in enumerate(architecture.layers):
        print(f"      Block {i+1}: {layer.layer_type}")
        print(f"         Size: {layer.units} units")
        print(f"         Activation: {layer.activation}")
    
    stats = topology_gen.get_population_stats()
    print(f"\n   Population statistics:")
    print(f"   - Best fitness: {stats['fitness']['max']:.4f}")
    print(f"   - Mean fitness: {stats['fitness']['mean']:.4f}")
    print(f"   - Fitness std: {stats['fitness']['std']:.4f}")
    
    return architecture


def quantum_optimize_molecule(latent_features: dict, architecture: dict) -> dict:
    """
    Use quantum-inspired optimization for molecular property optimization
    """
    print("\n" + "="*60)
    print("Step 3: Quantum-Inspired Property Optimization")
    print("="*60)
    
    config = Configuration()
    config.quantum_optimizer.num_qubits = 12
    config.quantum_optimizer.num_layers = 6
    config.quantum_optimizer.temperature = 1.5
    config.quantum_optimizer.use_quantum_annealing = True
    
    optimizer = QuantumOptimizer(config.quantum_optimizer)
    
    print(f"\n   Quantum optimization parameters:")
    print(f"   - Number of qubits: {config.quantum_optimizer.num_qubits}")
    print(f"   - VQC layers: {config.quantum_optimizer.num_layers}")
    print(f"   - Temperature: {config.quantum_optimizer.temperature}")
    print(f"   - Using quantum annealing: {config.quantum_optimizer.use_quantum_annealing}")
    
    result = optimizer.optimize(
        latent_features,
        architecture,
        epochs=20
    )
    
    print(f"\n   Optimization results:")
    print(f"   - Optimal parameters shape: {result['params'].shape}")
    print(f"   - Total evaluations: {result['metrics']['total_evaluations']}")
    
    if result['history']:
        print(f"\n   Loss history (key points):")
        print(f"      Initial loss: {result['history'][0]:.6f}")
        if len(result['history']) > 10:
            print(f"      Mid-point loss: {result['history'][len(result['history'])//2]:.6f}")
        print(f"      Final loss: {result['history'][-1]:.6f}")
        improvement = result['history'][0] - result['history'][-1]
        print(f"      Improvement: {improvement:.6f} ({improvement/result['history'][0]*100:.2f}%)")
    
    stats = optimizer.get_optimization_stats()
    print(f"\n   VQC information:")
    print(f"   - Number of qubits: {stats['vqc_info']['num_qubits']}")
    print(f"   - Number of layers: {stats['vqc_info']['num_layers']}")
    print(f"   - Total parameters: {stats['vqc_info']['num_params']}")
    
    return result


def explore_chemical_space(latent_features: dict, optimized_params: dict) -> dict:
    """
    Explore chemical space using latent space walkers
    """
    print("\n" + "="*60)
    print("Step 4: Exploring Chemical Space")
    print("="*60)
    
    config = Configuration()
    config.latent_space.dimension = 128
    config.latent_space.walk_steps = 150
    config.latent_space.num_walkers = 25
    config.latent_space.exploration_rate = 0.35
    config.latent_space.temperature = 1.2
    
    explorer = LatentSpaceExplorer(config.latent_space)
    
    print(f"\n   Exploration parameters:")
    print(f"   - Latent dimension: {config.latent_space.dimension}")
    print(f"   - Number of walkers: {config.latent_space.num_walkers}")
    print(f"   - Steps per walker: {config.latent_space.walk_steps}")
    print(f"   - Exploration rate: {config.latent_space.exploration_rate}")
    print(f"   - Temperature: {config.latent_space.temperature}")
    
    walk_result = explorer.explore(
        latent_features,
        optimized_params,
        task_type="creative"
    )
    
    print(f"\n   Exploration results:")
    print(f"   - Explored regions: {len(walk_result.explored_regions)}")
    print(f"   - Best path score: {walk_result.metadata['best_score']:.4f}")
    print(f"   - Path length: {len(walk_result.path)} points")
    
    if walk_result.explored_regions:
        print(f"\n   Promising regions (by score):")
        sorted_regions = sorted(
            walk_result.explored_regions, 
            key=lambda x: x['score'], 
            reverse=True
        )[:5]
        
        for i, region in enumerate(sorted_regions):
            print(f"      Region {i+1}:")
            print(f"         Score: {region['score']:.4f}")
            print(f"         Manifold curvature: {region['curvature']:.4f}")
            print(f"         Neighborhood diversity: {region['neighborhood_std']:.4f}")
    
    manifold_stats = explorer.get_manifold_statistics(
        [p for p in walk_result.path.points[-20:]]
    )
    print(f"\n   Manifold statistics (recent points):")
    print(f"   - Curvature mean: {manifold_stats['curvature']['mean']:.4f}")
    print(f"   - Curvature std: {manifold_stats['curvature']['std']:.4f}")
    
    return walk_result


def validate_molecular_candidate(walk_result: dict) -> dict:
    """
    Validate candidate molecule against physics constraints
    """
    print("\n" + "="*60)
    print("Step 5: Validating Molecular Candidate")
    print("="*60)
    
    config = Configuration()
    config.physics.constraint_types = ["stability", "energy"]
    config.physics.safety_margin = 0.15
    
    physics_engine = PhysicsConstraintEngine(config.physics)
    
    candidate_molecule = {
        "atoms": [
            {"element": "C", "position": [0.0, 0.0, 0.0], "formal_charge": 0},
            {"element": "C", "position": [1.40, 0.0, 0.0], "formal_charge": 0},
            {"element": "C", "position": [2.10, 1.21, 0.0], "formal_charge": 0},
            {"element": "C", "position": [1.40, 2.42, 0.0], "formal_charge": 0},
            {"element": "C", "position": [0.0, 2.42, 0.0], "formal_charge": 0},
            {"element": "C", "position": [-0.70, 1.21, 0.0], "formal_charge": 0},
            {"element": "N", "position": [2.80, 0.0, 0.0], "formal_charge": 0},
            {"element": "O", "position": [3.80, 0.0, 0.0], "formal_charge": 0},
            {"element": "H", "position": [-0.5, -0.87, 0.5], "formal_charge": 0},
            {"element": "H", "position": [-0.5, -0.87, -0.5], "formal_charge": 0},
            {"element": "H", "position": [3.00, 3.29, 0.0], "formal_charge": 0},
            {"element": "H", "position": [-1.70, 1.21, 0.0], "formal_charge": 0},
        ],
        "bonds": [
            {"atom1": 0, "atom2": 1, "order": "aromatic"},
            {"atom1": 1, "atom2": 2, "order": "aromatic"},
            {"atom1": 2, "atom2": 3, "order": "aromatic"},
            {"atom1": 3, "atom2": 4, "order": "aromatic"},
            {"atom1": 4, "atom2": 5, "order": "aromatic"},
            {"atom1": 5, "atom2": 0, "order": "aromatic"},
            {"atom1": 1, "atom2": 6, "order": "single"},
            {"atom1": 6, "atom2": 7, "order": "double"},
            {"atom1": 0, "atom2": 8, "order": "single"},
            {"atom1": 0, "atom2": 9, "order": "single"},
            {"atom1": 3, "atom2": 10, "order": "single"},
            {"atom1": 5, "atom2": 11, "order": "single"},
        ],
        "molecular_weight": 147.17,
        "logP": 1.5,
        "num_hbd": 1,
        "num_hba": 2,
        "num_rotatable": 2,
        "aromatic_rings": 1,
        "PSA": 40.5
    }
    
    print(f"\n   Candidate molecule:")
    print(f"   - Type: Substituted aromatic (benzamide-like)")
    print(f"   - Molecular weight: {candidate_molecule['molecular_weight']:.2f} Da")
    print(f"   - logP: {candidate_molecule['logP']:.2f}")
    print(f"   - H-bond donors: {candidate_molecule['num_hbd']}")
    print(f"   - H-bond acceptors: {candidate_molecule['num_hba']}")
    print(f"   - Rotatable bonds: {candidate_molecule['num_rotatable']}")
    print(f"   - Aromatic rings: {candidate_molecule['aromatic_rings']}")
    print(f"   - PSA: {candidate_molecule['PSA']:.1f} Å²")
    
    validation_result = physics_engine.validate(candidate_molecule)
    
    print(f"\n   Validation results:")
    print(f"   - Overall valid: {validation_result['valid']}")
    print(f"   - Overall score: {validation_result['overall_score']:.4f}")
    print(f"   - Total violations: {validation_result['total_violations']}")
    
    print(f"\n   Constraint details:")
    for constraint_name, result in validation_result['constraint_results'].items():
        status = "✓ PASS" if result['valid'] else "✗ FAIL"
        print(f"      {constraint_name}: {status} (score: {result['score']:.4f})")
        
        if result['violations']:
            for violation in result['violations']:
                print(f"         - {violation['type']}: {violation['message']}")
    
    stats = physics_engine.get_validation_stats()
    print(f"\n   Validation statistics:")
    print(f"   - Active constraints: {stats['active_constraints']}")
    print(f"   - Safety margin: {stats['config']['safety_margin']:.0%}")
    
    return validation_result


def generate_drug_discovery_code(latent_features: dict, 
                                 validation_result: dict,
                                 is_valid: bool) -> str:
    """
    Generate drug discovery analysis code
    """
    print("\n" + "="*60)
    print("Step 6: Generating Drug Discovery Code")
    print("="*60)
    
    config = Configuration()
    code_gen = CodeGenerator(config.code_generation)
    
    if is_valid:
        print("\n   Candidate is valid. Generating ADMET analysis code...")
        task_type = "data_processing"
    else:
        print("\n   Candidate needs optimization. Generating lead optimization code...")
        task_type = "optimization"
    
    code = code_gen.generate(
        latent_features,
        task_type=task_type
    )
    
    print(f"\n   Generated code:")
    print("-" * 60)
    print(code)
    print("-" * 60)
    
    return code


def main():
    """
    Complete drug design workflow
    """
    print("\n" + "#"*60)
    print("#   Apeiron System - Drug Discovery Workflow")
    print("#   Automated Molecule Design with ADMET Validation")
    print("#"*60)
    
    target_profile = {
        "target": "GPCR (G-protein coupled receptor)",
        "indication": "Inflammation",
        "molecular_weight": (250, 450),
        "logP": (1.0, 4.0),
        "hbd_max": 5,
        "hba_max": 10,
        "rotatable_max": 10,
        "oral_bioavailability": "high",
        "blood_brain_barrier": "no",
        "metabolic_stability": "high",
        "toxicity_risk": "low"
    }
    
    print("\n" + "="*60)
    print("Drug Discovery Workflow")
    print("="*60)
    
    latent_features = analyze_drug_requirements(target_profile)
    
    architecture = generate_molecular_architecture(latent_features)
    
    optimized_params = quantum_optimize_molecule(latent_features, architecture)
    
    exploration_result = explore_chemical_space(latent_features, optimized_params)
    
    validation_result = validate_molecular_candidate(exploration_result)
    
    code = generate_drug_discovery_code(
        exploration_result.final_point,
        validation_result,
        validation_result['valid']
    )
    
    print("\n" + "#"*60)
    print("#   Drug Discovery Workflow Complete")
    print("#"*60)
    
    print("\nSummary:")
    print(f"  1. Requirements analyzed: {len(latent_features.vector)}D latent space")
    print(f"  2. Architecture generated: {len(architecture.layers)} building blocks")
    print(f"  3. Quantum optimization: {optimized_params['metrics']['num_qubits']} qubits used")
    print(f"  4. Chemical space explored: {len(exploration_result.explored_regions)} regions")
    print(f"  5. Validation: {'PASSED' if validation_result['valid'] else 'NEEDS REFINEMENT'}")
    print(f"     Overall score: {validation_result['overall_score']:.2f}")
    print(f"  6. Analysis code generated: {len(code)} characters")
    
    if validation_result['valid']:
        print("\n✓ Candidate molecule passes all validation checks!")
        print("  Ready for ADMET property prediction and experimental testing.")
    else:
        print("\n⚠ Candidate requires further optimization.")
        print("  Use adaptive_refine() with specific constraint feedback.")


if __name__ == "__main__":
    main()
