import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron.physics_constraints.constraints import (
    PhysicsConstraintEngine,
    ConstraintResult,
    StructuralStabilityConstraint,
    EnergyConstraint,
    MolecularDesignConstraint,
    ConstraintType,
    BaseConstraint
)
from apeiron.core.config import PhysicsConfig, Configuration


class TestConstraintType(unittest.TestCase):
    
    def test_constraint_types(self):
        types = list(ConstraintType)
        
        self.assertEqual(len(types), 6)
        self.assertIn(ConstraintType.STRUCTURAL, types)
        self.assertIn(ConstraintType.ENERGY, types)
        self.assertIn(ConstraintType.MOLECULAR, types)
        
    def test_type_values(self):
        self.assertEqual(ConstraintType.STRUCTURAL.value, "structural")
        self.assertEqual(ConstraintType.ENERGY.value, "energy")
        self.assertEqual(ConstraintType.STABILITY.value, "stability")
        self.assertEqual(ConstraintType.MOLECULAR.value, "molecular")
        self.assertEqual(ConstraintType.GEOMETRIC.value, "geometric")
        self.assertEqual(ConstraintType.MATERIAL.value, "material")


class TestConstraintResult(unittest.TestCase):
    
    def test_initialization(self):
        violations = [
            {"type": "stress_violation", "message": "Stress exceeded"}
        ]
        
        result = ConstraintResult(
            valid=True,
            constraint_type="structural",
            score=0.85,
            violations=violations,
            details={"material": "steel"},
            metadata={"test": True}
        )
        
        self.assertTrue(result.valid)
        self.assertEqual(result.constraint_type, "structural")
        self.assertEqual(result.score, 0.85)
        self.assertEqual(len(result.violations), 1)
        
    def test_to_dict(self):
        result = ConstraintResult(
            valid=False,
            constraint_type="energy",
            score=0.5,
            violations=[{"type": "test"}],
            details={"key": "value"}
        )
        
        result_dict = result.to_dict()
        
        self.assertFalse(result_dict["valid"])
        self.assertEqual(result_dict["score"], 0.5)
        self.assertEqual(result_dict["violation_count"], 1)
        self.assertEqual(result_dict["details"]["key"], "value")


class TestStructuralStabilityConstraint(unittest.TestCase):
    
    def setUp(self):
        self.config = PhysicsConfig()
        self.constraint = StructuralStabilityConstraint(self.config)
        
    def test_initialization(self):
        self.assertIsNotNone(self.constraint.material_properties)
        self.assertIn("steel", self.constraint.material_properties)
        self.assertIn("concrete", self.constraint.material_properties)
        
    def test_material_properties(self):
        steel = self.constraint.material_properties["steel"]
        
        self.assertIn("yield_strength", steel)
        self.assertIn("young_modulus", steel)
        self.assertIn("density", steel)
        
        self.assertGreater(steel["yield_strength"], 0)
        self.assertGreater(steel["young_modulus"], 0)
        
    def test_parse_structure_dict(self):
        structure = {
            "type": "beam",
            "material": "steel",
            "length": 10.0
        }
        
        parsed = self.constraint._parse_structure(structure)
        
        self.assertEqual(parsed["type"], "beam")
        self.assertEqual(parsed["material"], "steel")
        self.assertEqual(parsed["length"], 10.0)
        
    def test_parse_structure_array(self):
        arr = np.array([5.0, 0.3, 0.5, 1000.0])
        parsed = self.constraint._parse_structure(arr)
        
        self.assertIn("length", parsed)
        self.assertIn("width", parsed)
        self.assertIn("height", parsed)
        self.assertIn("load", parsed)
        
    def test_check_stress(self):
        structure = {
            "material": "steel",
            "length": 5.0,
            "width": 0.3,
            "height": 0.5,
            "load": 1000.0
        }
        
        result = self.constraint._check_stress(structure)
        
        self.assertIn("valid", result)
        self.assertIn("score", result)
        self.assertIn("message", result)
        
    def test_check_buckling(self):
        structure = {
            "material": "steel",
            "length": 5.0,
            "width": 0.3,
            "height": 0.5,
            "support_type": "simply_supported"
        }
        
        result = self.constraint._check_buckling(structure)
        
        self.assertIn("valid", result)
        self.assertIn("score", result)
        
    def test_check_deflection(self):
        structure = {
            "material": "steel",
            "length": 5.0,
            "width": 0.3,
            "height": 0.5,
            "load": 1000.0
        }
        
        result = self.constraint._check_deflection(structure)
        
        self.assertIn("valid", result)
        self.assertIn("score", result)
        
    def test_validate(self):
        structure = {
            "type": "beam",
            "material": "steel",
            "length": 5.0,
            "width": 0.3,
            "height": 0.5,
            "load": 5000.0,
            "support_type": "simply_supported"
        }
        
        result = self.constraint.validate(structure)
        
        self.assertIsInstance(result, ConstraintResult)
        self.assertEqual(result.constraint_type, "structural")
        
    def test_get_violation_score(self):
        structure = {"length": 10.0, "width": 0.1, "height": 0.1, "load": 10000.0}
        
        score = self.constraint.get_violation_score(structure)
        
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)


class TestEnergyConstraint(unittest.TestCase):
    
    def setUp(self):
        self.config = PhysicsConfig()
        self.constraint = EnergyConstraint(self.config)
        
    def test_initialization(self):
        self.assertIsNotNone(self.constraint.physical_constants)
        self.assertIn("gravity", self.constraint.physical_constants)
        self.assertIn("speed_of_light", self.constraint.physical_constants)
        
    def test_physical_constants(self):
        constants = self.constraint.physical_constants
        
        self.assertEqual(constants["gravity"], 9.81)
        self.assertEqual(constants["speed_of_light"], 3e8)
        
    def test_parse_energy_system(self):
        system = {
            "type": "heat_engine",
            "kinetic_energy": 100.0,
            "potential_energy": 200.0,
            "thermal_energy": 50.0
        }
        
        parsed = self.constraint._parse_energy_system(system)
        
        self.assertEqual(parsed["type"], "heat_engine")
        self.assertEqual(parsed["kinetic_energy"], 100.0)
        
    def test_check_energy_conservation(self):
        system = {
            "initial_energy": 350.0,
            "kinetic_energy": 100.0,
            "potential_energy": 200.0,
            "thermal_energy": 50.0,
            "work_done": 0.0,
            "heat_loss": 0.0
        }
        
        result = self.constraint._check_energy_conservation(system)
        
        self.assertTrue(result["valid"])
        
    def test_check_entropy(self):
        system = {
            "entropy_initial": 100.0,
            "entropy_final": 150.0
        }
        
        result = self.constraint._check_entropy(system)
        
        self.assertTrue(result["valid"])
        
        system["entropy_final"] = 50.0
        result = self.constraint._check_entropy(system)
        
        self.assertFalse(result["valid"])
        
    def test_check_efficiency(self):
        valid_system = {"efficiency": 0.8}
        result = self.constraint._check_efficiency(valid_system)
        self.assertTrue(result["valid"])
        
        invalid_system = {"efficiency": 1.5}
        result = self.constraint._check_efficiency(invalid_system)
        self.assertFalse(result["valid"])
        
    def test_check_thermodynamic_limits(self):
        system = {
            "temperature_hot": 500.0,
            "temperature_cold": 300.0,
            "efficiency": 0.3
        }
        
        result = self.constraint._check_thermodynamic_limits(system)
        
        self.assertTrue(result["valid"])
        
        system["efficiency"] = 0.5
        result = self.constraint._check_thermodynamic_limits(system)
        
        self.assertFalse(result["valid"])
        
    def test_validate(self):
        system = {
            "type": "mechanical",
            "kinetic_energy": 100.0,
            "potential_energy": 200.0,
            "thermal_energy": 50.0,
            "initial_energy": 350.0,
            "efficiency": 0.40,
            "temperature_hot": 500.0,
            "temperature_cold": 300.0
        }
        
        result = self.constraint.validate(system)
        
        self.assertIsInstance(result, ConstraintResult)
        self.assertEqual(result.constraint_type, "energy")


class TestMolecularDesignConstraint(unittest.TestCase):
    
    def setUp(self):
        self.config = PhysicsConfig()
        self.constraint = MolecularDesignConstraint(self.config)
        
    def test_initialization(self):
        self.assertIsNotNone(self.constraint.element_properties)
        self.assertIsNotNone(self.constraint.bond_lengths)
        self.assertIsNotNone(self.constraint.bond_orders)
        
    def test_element_properties(self):
        elements = ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
        
        for element in elements:
            self.assertIn(element, self.constraint.element_properties)
            
        carbon = self.constraint.element_properties["C"]
        self.assertEqual(carbon["max_bonds"], 4)
        
    def test_bond_lengths(self):
        self.assertIn("C-C", self.constraint.bond_lengths)
        self.assertIn("C=C", self.constraint.bond_lengths)
        self.assertIn("C≡C", self.constraint.bond_lengths)
        self.assertIn("C-H", self.constraint.bond_lengths)
        
        self.assertGreater(self.constraint.bond_lengths["C-C"], self.constraint.bond_lengths["C=C"])
        self.assertGreater(self.constraint.bond_lengths["C=C"], self.constraint.bond_lengths["C≡C"])
        
    def test_parse_molecule(self):
        molecule = {
            "atoms": [{"element": "C", "position": [0.0, 0.0, 0.0]},
            "bonds": [{"atom1": 0, "atom2": 1, "order": "single"}],
            "molecular_weight": 30.07
        }
        
        parsed = self.constraint._parse_molecule(molecule)
        
        self.assertIn("atoms", parsed)
        self.assertIn("bonds", parsed)
        self.assertIn("molecular_weight", parsed)
        
    def test_check_valence_rules(self):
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
            ]
        }
        
        result = self.constraint._check_valence_rules(molecule)
        
        self.assertTrue(result["valid"])
        
    def test_check_geometry(self):
        molecule = {
            "atoms": [
                {"element": "C", "position": [0.0, 0.0, 0.0]},
                {"element": "C", "position": [1.54, 0.0, 0.0]}
            ],
            "bonds": [
                {"atom1": 0, "atom2": 1, "order": "single"}
            ]
        }
        
        result = self.constraint._check_geometry(molecule)
        
        self.assertIn("valid", result)
        
    def test_check_steric_hindrance(self):
        molecule = {
            "atoms": [
                {"element": "C", "position": [0.0, 0.0, 0.0]},
                {"element": "C", "position": [0.5, 0.0, 0.0]}
            ],
            "bonds": []
        }
        
        result = self.constraint._check_steric_hindrance(molecule)
        
        self.assertFalse(result["valid"])
        
    def test_check_molecular_stability(self):
        molecule = {
            "atoms": [
                {"element": "C", "position": [0.0, 0.0, 0.0], "formal_charge": 0}
            ],
            "bonds": []
        }
        
        result = self.constraint._check_molecular_stability(molecule)
        
        self.assertTrue(result["valid"])
        
    def test_check_drug_likeness(self):
        good_molecule = {
            "molecular_weight": 350.0,
            "logP": 2.5,
            "num_hbd": 2,
            "num_hba": 5,
            "num_rotatable": 5
        }
        
        result = self.constraint._check_drug_likeness(good_molecule)
        
        self.assertTrue(result["valid"])
        
        bad_molecule = {
            "molecular_weight": 600.0,
            "logP": 6.0,
            "num_hbd": 10,
            "num_hba": 15,
            "num_rotatable": 15
        }
        
        result = self.constraint._check_drug_likeness(bad_molecule)
        
        self.assertFalse(result["valid"])
        
    def test_validate(self):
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
        
        result = self.constraint.validate(molecule)
        
        self.assertIsInstance(result, ConstraintResult)
        self.assertEqual(result.constraint_type, "molecular")


class TestPhysicsConstraintEngine(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        
    def test_initialization(self):
        engine = PhysicsConstraintEngine(self.config.physics)
        
        self.assertGreater(len(engine.constraints), 0)
        self.assertEqual(len(engine.validation_history), 0)
        
    def test_validate_structural(self):
        engine = PhysicsConstraintEngine(self.config.physics)
        
        structure = {
            "type": "beam",
            "material": "steel",
            "length": 5.0,
            "width": 0.3,
            "height": 0.5,
            "load": 5000.0
        }
        
        result = engine.validate(structure)
        
        self.assertIn("valid", result)
        self.assertIn("overall_score", result)
        self.assertIn("constraint_results", result)
        
    def test_validate_with_custom_constraints(self):
        engine = PhysicsConstraintEngine(self.config.physics)
        
        def custom_constraint(data):
            return True
        
        result = engine.validate({"test": "data", custom_constraints=[custom_constraint])
        
        self.assertIn("valid", result)
        
    def test_add_remove_constraint(self):
        engine = PhysicsConstraintEngine(self.config.physics)
        
        original_count = len(engine.constraints)
        
        new_constraint = StructuralStabilityConstraint(self.config.physics)
        engine.add_constraint("test_constraint", new_constraint)
        
        self.assertEqual(len(engine.constraints), original_count + 1)
        
        engine.remove_constraint("test_constraint")
        
        self.assertEqual(len(engine.constraints), original_count)
        
    def test_get_available_constraints(self):
        engine = PhysicsConstraintEngine(self.config.physics)
        
        constraints = engine.get_available_constraints()
        
        self.assertGreater(len(constraints), 0)
        
    def test_get_validation_stats(self):
        engine = PhysicsConstraintEngine(self.config.physics)
        
        stats = engine.get_validation_stats()
        self.assertEqual(stats["status"], "no_validations")
        
        engine.validate({"test": "data"})
        
        stats = engine.get_validation_stats()
        self.assertEqual(stats["num_validations"], 1)
        
    def test_reset(self):
        engine = PhysicsConstraintEngine(self.config.physics)
        
        engine.validate({"test": "data"})
        self.assertGreater(len(engine.validation_history), 0)
        
        engine.reset()
        
        self.assertEqual(len(engine.validation_history), 0)


if __name__ == "__main__":
    unittest.main()
