import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np
from abc import ABC, abstractmethod
from enum import Enum

from ..core.config import PhysicsConfig
from ..utils.helpers import set_random_seeds


class ConstraintType(Enum):
    STRUCTURAL = "structural"
    ENERGY = "energy"
    STABILITY = "stability"
    MOLECULAR = "molecular"
    GEOMETRIC = "geometric"
    MATERIAL = "material"


@dataclass
class ConstraintResult:
    valid: bool
    constraint_type: str
    score: float
    violations: List[Dict[str, Any]]
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "constraint_type": self.constraint_type,
            "score": self.score,
            "violation_count": len(self.violations),
            "violations": self.violations,
            "details": self.details
        }


class BaseConstraint(ABC):
    def __init__(self, config: PhysicsConfig, name: str):
        self.config = config
        self.name = name
        self.safety_margin = config.safety_margin
        self.max_iterations = config.max_iterations
        self.tolerance = config.tolerance
    
    @abstractmethod
    def validate(self, data: Any) -> ConstraintResult:
        pass
    
    @abstractmethod
    def get_violation_score(self, data: Any) -> float:
        pass
    
    def _apply_safety_margin(self, value: float, margin: Optional[float] = None) -> float:
        margin = margin if margin is not None else self.safety_margin
        return value * (1 - margin)


class StructuralStabilityConstraint(BaseConstraint):
    def __init__(self, config: PhysicsConfig):
        super().__init__(config, "structural_stability")
        
        self.material_properties = {
            "steel": {"yield_strength": 250e6, "young_modulus": 200e9, "density": 7850},
            "concrete": {"yield_strength": 30e6, "young_modulus": 30e9, "density": 2400},
            "aluminum": {"yield_strength": 276e6, "young_modulus": 70e9, "density": 2700},
            "wood": {"yield_strength": 40e6, "young_modulus": 10e9, "density": 600},
            "default": {"yield_strength": 100e6, "young_modulus": 100e9, "density": 5000}
        }
    
    def validate(self, data: Any) -> ConstraintResult:
        structure = self._parse_structure(data)
        
        violations = []
        total_score = 0.0
        
        stress_check = self._check_stress(structure)
        if not stress_check["valid"]:
            violations.append({
                "type": "stress_violation",
                "message": stress_check["message"],
                "severity": stress_check["severity"]
            })
        total_score += stress_check["score"]
        
        buckling_check = self._check_buckling(structure)
        if not buckling_check["valid"]:
            violations.append({
                "type": "buckling_violation",
                "message": buckling_check["message"],
                "severity": buckling_check["severity"]
            })
        total_score += buckling_check["score"]
        
        deflection_check = self._check_deflection(structure)
        if not deflection_check["valid"]:
            violations.append({
                "type": "deflection_violation",
                "message": deflection_check["message"],
                "severity": deflection_check["severity"]
            })
        total_score += deflection_check["score"]
        
        load_check = self._check_load_distribution(structure)
        if not load_check["valid"]:
            violations.append({
                "type": "load_violation",
                "message": load_check["message"],
                "severity": load_check["severity"]
            })
        total_score += load_check["score"]
        
        foundation_check = self._check_foundation(structure)
        if not foundation_check["valid"]:
            violations.append({
                "type": "foundation_violation",
                "message": foundation_check["message"],
                "severity": foundation_check["severity"]
            })
        total_score += foundation_check["score"]
        
        normalized_score = total_score / 5.0
        
        return ConstraintResult(
            valid=len(violations) == 0 or normalized_score > 0.7,
            constraint_type=ConstraintType.STRUCTURAL.value,
            score=normalized_score,
            violations=violations,
            details={
                "structure_type": structure.get("type", "unknown"),
                "material": structure.get("material", "default"),
                "safety_margin_applied": self.safety_margin
            }
        )
    
    def _parse_structure(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            return data
        
        default_structure = {
            "type": "beam",
            "material": "default",
            "length": 10.0,
            "width": 0.5,
            "height": 0.8,
            "load": 1000.0,
            "support_type": "simply_supported"
        }
        
        if isinstance(data, (list, np.ndarray)):
            arr = np.array(data).flatten()
            if len(arr) >= 5:
                default_structure.update({
                    "length": abs(arr[0] * 10),
                    "width": abs(arr[1]) + 0.1,
                    "height": abs(arr[2]) + 0.1,
                    "load": abs(arr[3] * 10000),
                })
        
        return default_structure
    
    def _check_stress(self, structure: Dict[str, Any]) -> Dict[str, Any]:
        material = structure.get("material", "default")
        props = self.material_properties.get(material, self.material_properties["default"])
        
        length = structure.get("length", 10.0)
        width = structure.get("width", 0.5)
        height = structure.get("height", 0.8)
        load = structure.get("load", 1000.0)
        
        I = (width * height ** 3) / 12
        y_max = height / 2
        M_max = load * length / 4
        
        bending_stress = M_max * y_max / I if I > 0 else float('inf')
        
        allowable_stress = self._apply_safety_margin(props["yield_strength"])
        
        stress_ratio = bending_stress / (allowable_stress + 1e-8)
        
        if stress_ratio <= 1.0:
            return {
                "valid": True,
                "score": 1.0,
                "message": f"Stress check passed. Ratio: {stress_ratio:.3f}"
            }
        else:
            severity = "high" if stress_ratio > 1.5 else "medium"
            return {
                "valid": False,
                "score": max(0.0, 1.0 - (stress_ratio - 1.0)),
                "message": f"Stress exceeds allowable limit. Ratio: {stress_ratio:.3f}",
                "severity": severity
            }
    
    def _check_buckling(self, structure: Dict[str, Any]) -> Dict[str, Any]:
        material = structure.get("material", "default")
        props = self.material_properties.get(material, self.material_properties["default"])
        
        length = structure.get("length", 10.0)
        width = structure.get("width", 0.5)
        height = structure.get("height", 0.8)
        
        k_factor = 1.0
        support_type = structure.get("support_type", "simply_supported")
        if support_type == "fixed":
            k_factor = 0.5
        elif support_type == "cantilever":
            k_factor = 2.0
        
        I_min = min((width * height ** 3) / 12, (height * width ** 3) / 12)
        A = width * height
        r_min = np.sqrt(I_min / A) if A > 0 else 0
        
        slenderness_ratio = k_factor * length / (r_min + 1e-8)
        
        E = props["young_modulus"]
        sigma_y = props["yield_strength"]
        
        lambda_c = np.sqrt(2 * np.pi ** 2 * E / sigma_y) if sigma_y > 0 else float('inf')
        
        if slenderness_ratio <= lambda_c:
            F_cr = (0.658 ** (sigma_y * slenderness_ratio ** 2 / (4 * np.pi ** 2 * E))) * sigma_y
        else:
            F_cr = 0.877 * np.pi ** 2 * E / (slenderness_ratio ** 2) if slenderness_ratio > 0 else 0
        
        allowable_critical = self._apply_safety_margin(F_cr)
        
        if F_cr > sigma_y * 0.1:
            buckling_ratio = F_cr / (allowable_critical + 1e-8)
            return {
                "valid": buckling_ratio >= 1.0,
                "score": min(1.0, buckling_ratio),
                "message": f"Buckling check. Critical stress ratio: {buckling_ratio:.3f}"
            }
        else:
            return {
                "valid": True,
                "score": 1.0,
                "message": "Slenderness ratio within safe limits"
            }
    
    def _check_deflection(self, structure: Dict[str, Any]) -> Dict[str, Any]:
        material = structure.get("material", "default")
        props = self.material_properties.get(material, self.material_properties["default"])
        
        length = structure.get("length", 10.0)
        width = structure.get("width", 0.5)
        height = structure.get("height", 0.8)
        load = structure.get("load", 1000.0)
        
        E = props["young_modulus"]
        I = (width * height ** 3) / 12
        
        delta_max = (5 * load * length ** 4) / (384 * E * I) if E * I > 0 else float('inf')
        
        allowable_deflection = length / 360
        
        deflection_ratio = delta_max / (allowable_deflection + 1e-8)
        
        if deflection_ratio <= 1.0:
            return {
                "valid": True,
                "score": 1.0,
                "message": f"Deflection check passed. Ratio: {deflection_ratio:.3f}"
            }
        else:
            severity = "high" if deflection_ratio > 2.0 else "medium"
            return {
                "valid": False,
                "score": max(0.0, 1.0 - (deflection_ratio - 1.0) * 0.5),
                "message": f"Deflection exceeds allowable limit. Ratio: {deflection_ratio:.3f}",
                "severity": severity
            }
    
    def _check_load_distribution(self, structure: Dict[str, Any]) -> Dict[str, Any]:
        load = structure.get("load", 1000.0)
        width = structure.get("width", 0.5)
        height = structure.get("height", 0.8)
        
        area = width * height
        uniform_load = load / (area + 1e-8)
        
        max_uniform_load = 1e6
        
        load_ratio = uniform_load / max_uniform_load
        
        if load_ratio <= 1.0:
            return {
                "valid": True,
                "score": 1.0,
                "message": f"Load distribution check passed. Ratio: {load_ratio:.3f}"
            }
        else:
            return {
                "valid": False,
                "score": max(0.0, 1.0 - (load_ratio - 1.0) * 0.3),
                "message": f"Load concentration too high. Ratio: {load_ratio:.3f}",
                "severity": "medium"
            }
    
    def _check_foundation(self, structure: Dict[str, Any]) -> Dict[str, Any]:
        material = structure.get("material", "default")
        props = self.material_properties.get(material, self.material_properties["default"])
        
        load = structure.get("load", 1000.0)
        width = structure.get("width", 0.5)
        length = structure.get("length", 10.0)
        
        foundation_area = width * length * 1.5
        soil_bearing_capacity = 200e3
        
        bearing_pressure = load / (foundation_area + 1e-8)
        
        allowable_pressure = self._apply_safety_margin(soil_bearing_capacity)
        
        bearing_ratio = bearing_pressure / (allowable_pressure + 1e-8)
        
        if bearing_ratio <= 1.0:
            return {
                "valid": True,
                "score": 1.0,
                "message": f"Foundation check passed. Ratio: {bearing_ratio:.3f}"
            }
        else:
            return {
                "valid": False,
                "score": max(0.0, 1.0 - (bearing_ratio - 1.0) * 0.2),
                "message": f"Bearing pressure exceeds limit. Ratio: {bearing_ratio:.3f}",
                "severity": "high"
            }
    
    def get_violation_score(self, data: Any) -> float:
        result = self.validate(data)
        return 1.0 - result.score


class EnergyConstraint(BaseConstraint):
    def __init__(self, config: PhysicsConfig):
        super().__init__(config, "energy_constraint")
        
        self.physical_constants = {
            "gravity": 9.81,
            "speed_of_light": 3e8,
            "boltzmann_constant": 1.38e-23,
            "electron_charge": 1.6e-19,
            "planck_constant": 6.626e-34
        }
    
    def validate(self, data: Any) -> ConstraintResult:
        energy_system = self._parse_energy_system(data)
        
        violations = []
        total_score = 0.0
        
        conservation_check = self._check_energy_conservation(energy_system)
        if not conservation_check["valid"]:
            violations.append({
                "type": "conservation_violation",
                "message": conservation_check["message"],
                "severity": conservation_check["severity"]
            })
        total_score += conservation_check["score"]
        
        entropy_check = self._check_entropy(energy_system)
        if not entropy_check["valid"]:
            violations.append({
                "type": "entropy_violation",
                "message": entropy_check["message"],
                "severity": entropy_check["severity"]
            })
        total_score += entropy_check["score"]
        
        efficiency_check = self._check_efficiency(energy_system)
        if not efficiency_check["valid"]:
            violations.append({
                "type": "efficiency_violation",
                "message": efficiency_check["message"],
                "severity": efficiency_check["severity"]
            })
        total_score += efficiency_check["score"]
        
        thermodynamic_check = self._check_thermodynamic_limits(energy_system)
        if not thermodynamic_check["valid"]:
            violations.append({
                "type": "thermodynamic_violation",
                "message": thermodynamic_check["message"],
                "severity": thermodynamic_check["severity"]
            })
        total_score += thermodynamic_check["score"]
        
        normalized_score = total_score / 4.0
        
        return ConstraintResult(
            valid=len(violations) == 0 or normalized_score > 0.7,
            constraint_type=ConstraintType.ENERGY.value,
            score=normalized_score,
            violations=violations,
            details={
                "system_type": energy_system.get("type", "unknown"),
                "total_energy": energy_system.get("total_energy", 0.0)
            }
        )
    
    def _parse_energy_system(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            return data
        
        default_system = {
            "type": "mechanical",
            "kinetic_energy": 100.0,
            "potential_energy": 200.0,
            "thermal_energy": 50.0,
            "initial_energy": 350.0,
            "efficiency": 0.85,
            "temperature_hot": 500.0,
            "temperature_cold": 300.0,
            "mass": 10.0,
            "velocity": 10.0,
            "height": 20.0
        }
        
        if isinstance(data, (list, np.ndarray)):
            arr = np.array(data).flatten()
            if len(arr) >= 4:
                default_system.update({
                    "kinetic_energy": abs(arr[0] * 100),
                    "potential_energy": abs(arr[1] * 200),
                    "thermal_energy": abs(arr[2] * 50),
                    "efficiency": np.clip(abs(arr[3]), 0, 1)
                })
        
        return default_system
    
    def _check_energy_conservation(self, system: Dict[str, Any]) -> Dict[str, Any]:
        initial_energy = system.get("initial_energy", 0.0)
        
        kinetic = system.get("kinetic_energy", 0.0)
        potential = system.get("potential_energy", 0.0)
        thermal = system.get("thermal_energy", 0.0)
        work_done = system.get("work_done", 0.0)
        heat_loss = system.get("heat_loss", 0.0)
        
        final_energy = kinetic + potential + thermal
        energy_out = work_done + heat_loss
        
        conservation_error = abs(initial_energy - (final_energy + energy_out))
        
        tolerance = self.tolerance * max(initial_energy, 1.0)
        
        if conservation_error <= tolerance:
            return {
                "valid": True,
                "score": 1.0,
                "message": f"Energy conservation check passed. Error: {conservation_error:.4f}"
            }
        else:
            error_ratio = conservation_error / (tolerance + 1e-8)
            return {
                "valid": False,
                "score": max(0.0, 1.0 - (error_ratio - 1.0) * 0.2),
                "message": f"Energy conservation violated. Error ratio: {error_ratio:.3f}",
                "severity": "high" if error_ratio > 2.0 else "medium"
            }
    
    def _check_entropy(self, system: Dict[str, Any]) -> Dict[str, Any]:
        entropy_initial = system.get("entropy_initial", 0.0)
        entropy_final = system.get("entropy_final", 0.0)
        
        if entropy_final >= entropy_initial - self.tolerance:
            return {
                "valid": True,
                "score": 1.0,
                "message": "Second law of thermodynamics satisfied (entropy non-decreasing)"
            }
        else:
            entropy_decrease = entropy_initial - entropy_final
            return {
                "valid": False,
                "score": max(0.0, 1.0 - entropy_decrease * 100),
                "message": f"Entropy decreased by {entropy_decrease:.4f}, violating second law",
                "severity": "high"
            }
    
    def _check_efficiency(self, system: Dict[str, Any]) -> Dict[str, Any]:
        efficiency = system.get("efficiency", 0.0)
        
        if 0.0 <= efficiency <= 1.0:
            return {
                "valid": True,
                "score": 1.0,
                "message": f"Efficiency within valid range: {efficiency:.4f}"
            }
        else:
            return {
                "valid": False,
                "score": 0.0,
                "message": f"Efficiency {efficiency:.4f} outside valid range [0, 1]",
                "severity": "high"
            }
    
    def _check_thermodynamic_limits(self, system: Dict[str, Any]) -> Dict[str, Any]:
        T_hot = system.get("temperature_hot", 500.0)
        T_cold = system.get("temperature_cold", 300.0)
        actual_efficiency = system.get("efficiency", 0.0)
        
        if T_hot <= T_cold:
            return {
                "valid": False,
                "score": 0.0,
                "message": "Hot reservoir temperature must be greater than cold",
                "severity": "high"
            }
        
        carnot_efficiency = 1.0 - T_cold / T_hot
        
        if actual_efficiency > carnot_efficiency + self.tolerance:
            return {
                "valid": False,
                "score": max(0.0, carnot_efficiency / actual_efficiency),
                "message": f"Efficiency exceeds Carnot limit. Actual: {actual_efficiency:.4f}, Limit: {carnot_efficiency:.4f}",
                "severity": "high"
            }
        
        return {
            "valid": True,
            "score": actual_efficiency / carnot_efficiency if carnot_efficiency > 0 else 1.0,
            "message": f"Within Carnot limit. Efficiency ratio: {actual_efficiency/carnot_efficiency:.4f}"
        }
    
    def get_violation_score(self, data: Any) -> float:
        result = self.validate(data)
        return 1.0 - result.score


class MolecularDesignConstraint(BaseConstraint):
    def __init__(self, config: PhysicsConfig):
        super().__init__(config, "molecular_design")
        
        self.element_properties = {
            "H": {"atomic_number": 1, "max_bonds": 1, "van_der_waals": 1.20, "electronegativity": 2.20},
            "C": {"atomic_number": 6, "max_bonds": 4, "van_der_waals": 1.70, "electronegativity": 2.55},
            "N": {"atomic_number": 7, "max_bonds": 3, "van_der_waals": 1.55, "electronegativity": 3.04},
            "O": {"atomic_number": 8, "max_bonds": 2, "van_der_waals": 1.52, "electronegativity": 3.44},
            "F": {"atomic_number": 9, "max_bonds": 1, "van_der_waals": 1.47, "electronegativity": 3.98},
            "P": {"atomic_number": 15, "max_bonds": 5, "van_der_waals": 1.80, "electronegativity": 2.19},
            "S": {"atomic_number": 16, "max_bonds": 6, "van_der_waals": 1.80, "electronegativity": 2.58},
            "Cl": {"atomic_number": 17, "max_bonds": 1, "van_der_waals": 1.75, "electronegativity": 3.16},
            "Br": {"atomic_number": 35, "max_bonds": 1, "van_der_waals": 1.85, "electronegativity": 2.96},
            "I": {"atomic_number": 53, "max_bonds": 1, "van_der_waals": 1.98, "electronegativity": 2.66},
        }
        
        self.bond_lengths = {
            "C-C": 1.54, "C=C": 1.34, "C≡C": 1.20,
            "C-N": 1.47, "C=N": 1.27, "C≡N": 1.15,
            "C-O": 1.43, "C=O": 1.20,
            "C-H": 1.09, "N-H": 1.01, "O-H": 0.96,
            "C-F": 1.35, "C-Cl": 1.77, "C-Br": 1.94, "C-I": 2.14,
            "N-N": 1.45, "N=N": 1.20, "N≡N": 1.10,
            "O-O": 1.48, "O=O": 1.21,
            "S-O": 1.48, "S=O": 1.43,
            "P-O": 1.63, "P=O": 1.50,
        }
        
        self.bond_orders = {"single": 1, "double": 2, "triple": 3, "aromatic": 1.5}
    
    def validate(self, data: Any) -> ConstraintResult:
        molecule = self._parse_molecule(data)
        
        violations = []
        total_score = 0.0
        
        valence_check = self._check_valence_rules(molecule)
        if not valence_check["valid"]:
            violations.append({
                "type": "valence_violation",
                "message": valence_check["message"],
                "severity": valence_check["severity"]
            })
        total_score += valence_check["score"]
        
        geometry_check = self._check_geometry(molecule)
        if not geometry_check["valid"]:
            violations.append({
                "type": "geometry_violation",
                "message": geometry_check["message"],
                "severity": geometry_check["severity"]
            })
        total_score += geometry_check["score"]
        
        steric_check = self._check_steric_hindrance(molecule)
        if not steric_check["valid"]:
            violations.append({
                "type": "steric_violation",
                "message": steric_check["message"],
                "severity": steric_check["severity"]
            })
        total_score += steric_check["score"]
        
        stability_check = self._check_molecular_stability(molecule)
        if not stability_check["valid"]:
            violations.append({
                "type": "stability_violation",
                "message": stability_check["message"],
                "severity": stability_check["severity"]
            })
        total_score += stability_check["score"]
        
        drug_likeness_check = self._check_drug_likeness(molecule)
        if not drug_likeness_check["valid"]:
            violations.append({
                "type": "drug_likeness_violation",
                "message": drug_likeness_check["message"],
                "severity": drug_likeness_check["severity"]
            })
        total_score += drug_likeness_check["score"]
        
        normalized_score = total_score / 5.0
        
        return ConstraintResult(
            valid=len(violations) == 0 or normalized_score > 0.7,
            constraint_type=ConstraintType.MOLECULAR.value,
            score=normalized_score,
            violations=violations,
            details={
                "molecular_weight": molecule.get("molecular_weight", 0.0),
                "num_atoms": len(molecule.get("atoms", [])),
                "num_bonds": len(molecule.get("bonds", []))
            }
        )
    
    def _parse_molecule(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            return data
        
        default_molecule = {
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
        
        if isinstance(data, (list, np.ndarray)):
            arr = np.array(data).flatten()
            if len(arr) >= 5:
                default_molecule.update({
                    "molecular_weight": abs(arr[0] * 200) + 100,
                    "logP": arr[1] * 5,
                    "num_hbd": int(abs(arr[2] * 5)),
                    "num_hba": int(abs(arr[3] * 10)),
                    "num_rotatable": int(abs(arr[4] * 10))
                })
        
        return default_molecule
    
    def _check_valence_rules(self, molecule: Dict[str, Any]) -> Dict[str, Any]:
        atoms = molecule.get("atoms", [])
        bonds = molecule.get("bonds", [])
        
        bond_counts = [0] * len(atoms)
        
        for bond in bonds:
            atom1 = bond.get("atom1", 0)
            atom2 = bond.get("atom2", 1)
            order = bond.get("order", "single")
            
            bond_order_value = self.bond_orders.get(order, 1)
            
            if atom1 < len(atoms):
                bond_counts[atom1] += bond_order_value
            if atom2 < len(atoms):
                bond_counts[atom2] += bond_order_value
        
        violations = 0
        for i, atom in enumerate(atoms):
            element = atom.get("element", "C")
            formal_charge = atom.get("formal_charge", 0)
            
            props = self.element_properties.get(element, {"max_bonds": 4})
            max_bonds = props["max_bonds"]
            
            actual_bonds = bond_counts[i] - formal_charge
            
            if actual_bonds > max_bonds + self.tolerance:
                violations += 1
        
        if violations == 0:
            return {
                "valid": True,
                "score": 1.0,
                "message": "All atoms satisfy valence rules"
            }
        else:
            violation_ratio = violations / max(len(atoms), 1)
            return {
                "valid": False,
                "score": max(0.0, 1.0 - violation_ratio),
                "message": f"{violations} atoms violate valence rules",
                "severity": "high" if violation_ratio > 0.3 else "medium"
            }
    
    def _check_geometry(self, molecule: Dict[str, Any]) -> Dict[str, Any]:
        atoms = molecule.get("atoms", [])
        bonds = molecule.get("bonds", [])
        
        if len(atoms) < 2:
            return {
                "valid": True,
                "score": 1.0,
                "message": "Single atom, no geometry checks needed"
            }
        
        violations = 0
        
        for bond in bonds:
            atom1_idx = bond.get("atom1", 0)
            atom2_idx = bond.get("atom2", 1)
            order = bond.get("order", "single")
            
            if atom1_idx >= len(atoms) or atom2_idx >= len(atoms):
                continue
            
            atom1 = atoms[atom1_idx]
            atom2 = atoms[atom2_idx]
            
            pos1 = np.array(atom1.get("position", [0, 0, 0]))
            pos2 = np.array(atom2.get("position", [0, 0, 0]))
            
            actual_distance = np.linalg.norm(pos1 - pos2)
            
            key = f"{atom1['element']}-{atom2['element']}"
            if order == "double":
                key = f"{atom1['element']}={atom2['element']}"
            elif order == "triple":
                key = f"{atom1['element']}≡{atom2['element']}"
            
            expected_length = self.bond_lengths.get(key, 1.5)
            
            length_ratio = actual_distance / (expected_length + 1e-8)
            
            if not (0.8 <= length_ratio <= 1.2):
                violations += 1
        
        if violations == 0:
            return {
                "valid": True,
                "score": 1.0,
                "message": "All bond lengths within expected ranges"
            }
        else:
            violation_ratio = violations / max(len(bonds), 1)
            return {
                "valid": False,
                "score": max(0.0, 1.0 - violation_ratio * 0.5),
                "message": f"{violations} bonds have unusual lengths",
                "severity": "medium"
            }
    
    def _check_steric_hindrance(self, molecule: Dict[str, Any]) -> Dict[str, Any]:
        atoms = molecule.get("atoms", [])
        
        if len(atoms) < 2:
            return {
                "valid": True,
                "score": 1.0,
                "message": "No steric issues with single atom"
            }
        
        clashes = 0
        
        for i in range(len(atoms)):
            for j in range(i + 1, len(atoms)):
                atom1 = atoms[i]
                atom2 = atoms[j]
                
                pos1 = np.array(atom1.get("position", [0, 0, 0]))
                pos2 = np.array(atom2.get("position", [0, 0, 0]))
                
                distance = np.linalg.norm(pos1 - pos2)
                
                elem1 = atom1.get("element", "C")
                elem2 = atom2.get("element", "C")
                
                vdw1 = self.element_properties.get(elem1, {"van_der_waals": 1.7})["van_der_waals"]
                vdw2 = self.element_properties.get(elem2, {"van_der_waals": 1.7})["van_der_waals"]
                
                min_allowed = (vdw1 + vdw2) * 0.8
                
                if distance < min_allowed:
                    clashes += 1
        
        if clashes == 0:
            return {
                "valid": True,
                "score": 1.0,
                "message": "No steric clashes detected"
            }
        else:
            clash_ratio = clashes / max(len(atoms) * (len(atoms) - 1) / 2, 1)
            return {
                "valid": False,
                "score": max(0.0, 1.0 - clash_ratio * 2),
                "message": f"{clashes} steric clashes detected",
                "severity": "high" if clash_ratio > 0.1 else "medium"
            }
    
    def _check_molecular_stability(self, molecule: Dict[str, Any]) -> Dict[str, Any]:
        atoms = molecule.get("atoms", [])
        bonds = molecule.get("bonds", [])
        
        stability_score = 1.0
        
        for bond in bonds:
            order = bond.get("order", "single")
            if order == "triple":
                atom1_idx = bond.get("atom1", 0)
                atom2_idx = bond.get("atom2", 1)
                
                if atom1_idx < len(atoms) and atom2_idx < len(atoms):
                    elem1 = atoms[atom1_idx].get("element", "C")
                    elem2 = atoms[atom2_idx].get("element", "C")
                    
                    if elem1 != "C" or elem2 != "C":
                        stability_score *= 0.9
        
        for atom in atoms:
            formal_charge = atom.get("formal_charge", 0)
            if abs(formal_charge) > 1:
                stability_score *= 0.8
            elif abs(formal_charge) == 1:
                stability_score *= 0.95
        
        if stability_score > 0.8:
            return {
                "valid": True,
                "score": stability_score,
                "message": f"Molecule stability score: {stability_score:.3f}"
            }
        else:
            return {
                "valid": False,
                "score": stability_score,
                "message": f"Molecule may be unstable. Score: {stability_score:.3f}",
                "severity": "medium"
            }
    
    def _check_drug_likeness(self, molecule: Dict[str, Any]) -> Dict[str, Any]:
        violations = []
        
        molecular_weight = molecule.get("molecular_weight", 0.0)
        logP = molecule.get("logP", 0.0)
        num_hbd = molecule.get("num_hbd", 0)
        num_hba = molecule.get("num_hba", 0)
        num_rotatable = molecule.get("num_rotatable", 0)
        
        if molecular_weight > 500:
            violations.append(f"Molecular weight ({molecular_weight:.1f}) > 500")
        
        if logP > 5:
            violations.append(f"logP ({logP:.2f}) > 5")
        
        if num_hbd > 5:
            violations.append(f"H-bond donors ({num_hbd}) > 5")
        
        if num_hba > 10:
            violations.append(f"H-bond acceptors ({num_hba}) > 10")
        
        if num_rotatable > 10:
            violations.append(f"Rotatable bonds ({num_rotatable}) > 10")
        
        score = 1.0 - len(violations) * 0.2
        
        if len(violations) == 0:
            return {
                "valid": True,
                "score": 1.0,
                "message": "Passes Lipinski's Rule of 5"
            }
        else:
            return {
                "valid": False,
                "score": max(0.0, score),
                "message": f"Lipinski violations: {'; '.join(violations)}",
                "severity": "medium"
            }
    
    def get_violation_score(self, data: Any) -> float:
        result = self.validate(data)
        return 1.0 - result.score


class PhysicsConstraintEngine:
    def __init__(self, config: PhysicsConfig, logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.physics")
        
        set_random_seeds(42)
        
        self.constraints: Dict[str, BaseConstraint] = {}
        
        for constraint_type in config.constraint_types:
            if constraint_type == "structural":
                self.constraints["structural"] = StructuralStabilityConstraint(config)
            elif constraint_type == "energy":
                self.constraints["energy"] = EnergyConstraint(config)
            elif constraint_type == "stability":
                self.constraints["molecular"] = MolecularDesignConstraint(config)
        
        self.validation_history: List[Dict[str, Any]] = []
        
        self.logger.info(f"Physics constraint engine initialized with constraints: {list(self.constraints.keys())}")
    
    def validate(self, data: Any, 
                custom_constraints: Optional[List[Callable]] = None) -> Dict[str, Any]:
        self.logger.info("Starting physics constraint validation")
        
        results = {}
        all_valid = True
        total_score = 0.0
        all_violations = []
        
        for name, constraint in self.constraints.items():
            self.logger.debug(f"Validating constraint: {name}")
            result = constraint.validate(data)
            results[name] = result
            
            if not result.valid:
                all_valid = False
            
            total_score += result.score
            all_violations.extend(result.violations)
        
        if custom_constraints:
            for i, constraint_fn in enumerate(custom_constraints):
                try:
                    custom_result = constraint_fn(data)
                    if isinstance(custom_result, bool):
                        results[f"custom_{i}"] = ConstraintResult(
                            valid=custom_result,
                            constraint_type="custom",
                            score=1.0 if custom_result else 0.0,
                            violations=[] if custom_result else [{"type": "custom_violation"}]
                        )
                        if not custom_result:
                            all_valid = False
                        total_score += 1.0 if custom_result else 0.0
                except Exception as e:
                    self.logger.warning(f"Custom constraint {i} failed: {e}")
        
        normalized_score = total_score / (len(self.constraints) + (len(custom_constraints) if custom_constraints else 0))
        
        validation_result = {
            "valid": all_valid,
            "overall_score": normalized_score,
            "constraint_results": {k: v.to_dict() for k, v in results.items()},
            "total_violations": len(all_violations),
            "violations": all_violations,
            "safety_margin": self.config.safety_margin
        }
        
        self.validation_history.append({
            "timestamp": np.datetime64('now').astype(str),
            "result": validation_result
        })
        
        self.logger.info(f"Validation complete. Valid: {all_valid}, Score: {normalized_score:.4f}")
        
        return validation_result
    
    def add_constraint(self, name: str, constraint: BaseConstraint) -> None:
        self.constraints[name] = constraint
        self.logger.info(f"Added constraint: {name}")
    
    def remove_constraint(self, name: str) -> None:
        if name in self.constraints:
            del self.constraints[name]
            self.logger.info(f"Removed constraint: {name}")
    
    def get_available_constraints(self) -> List[str]:
        return list(self.constraints.keys())
    
    def get_validation_stats(self) -> Dict[str, Any]:
        if not self.validation_history:
            return {"status": "no_validations"}
        
        recent = self.validation_history[-10:]
        
        scores = [r["result"]["overall_score"] for r in recent]
        valid_rates = [1.0 if r["result"]["valid"] else 0.0 for r in recent]
        
        return {
            "num_validations": len(self.validation_history),
            "active_constraints": list(self.constraints.keys()),
            "recent_scores": {
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "min": float(np.min(scores)),
                "max": float(np.max(scores))
            },
            "recent_valid_rate": float(np.mean(valid_rates)),
            "config": {
                "safety_margin": self.config.safety_margin,
                "max_iterations": self.config.max_iterations,
                "tolerance": self.config.tolerance
            }
        }
    
    def reset(self) -> None:
        self.validation_history = []
        
        self.constraints = {}
        for constraint_type in self.config.constraint_types:
            if constraint_type == "structural":
                self.constraints["structural"] = StructuralStabilityConstraint(self.config)
            elif constraint_type == "energy":
                self.constraints["energy"] = EnergyConstraint(self.config)
            elif constraint_type == "stability":
                self.constraints["molecular"] = MolecularDesignConstraint(self.config)
        
        self.logger.info("Physics constraint engine reset")
