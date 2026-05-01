import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable, TYPE_CHECKING
from dataclasses import dataclass, field
import numpy as np
from copy import deepcopy

from .interfaces import (
    ConstraintInterface,
    ConstraintResult,
    ConstraintMetadata,
    ConstraintParameter,
    ConstraintCategory,
    ConstraintType,
    ConstraintRegistry
)

if TYPE_CHECKING:
    from ..physics_constraints.constraints import (
        StructuralStabilityConstraint as LegacyStructural,
        EnergyConstraint as LegacyEnergy,
        MolecularDesignConstraint as LegacyMolecular
    )


class StructuralConstraintAdapter(ConstraintInterface):
    """
    Adapter for legacy StructuralStabilityConstraint to the new pluggable interface.
    
    This allows the existing structural constraint to be used with the RL optimization engine.
    """
    
    def __init__(self):
        super().__init__()
        self._legacy_constraint: Optional[LegacyStructural] = None
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="structural_stability",
            description="Structural stability constraint for beams, bridges, and buildings",
            version="1.0.0",
            category=ConstraintCategory.STRUCTURAL,
            constraint_type=ConstraintType.INEQUALITY,
            parameters=[
                ConstraintParameter(
                    name="safety_margin",
                    param_type="float",
                    description="Safety margin factor",
                    default_value=0.15,
                    min_value=0.0,
                    max_value=0.5,
                    unit=""
                ),
                ConstraintParameter(
                    name="material",
                    param_type="str",
                    description="Material type",
                    default_value="steel",
                    allowed_values=["steel", "concrete", "aluminum", "wood", "default"]
                )
            ],
            tags=["structural", "stability", "stress", "beam", "bridge"]
        )
        
    def _setup(self) -> None:
        from ..core.config import PhysicsConfig
        from ..physics_constraints.constraints import StructuralStabilityConstraint
        config = PhysicsConfig(
            safety_margin=self._parameters.get("safety_margin", 0.15)
        )
        self._legacy_constraint = StructuralStabilityConstraint(config)
        
    def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
        if self._legacy_constraint is None:
            self._setup()
            
        structure_params = self._params_to_structure(params)
        
        legacy_result = self._legacy_constraint.validate(structure_params)
        
        return ConstraintResult(
            valid=legacy_result.valid,
            score=legacy_result.score,
            constraint_type=self.name,
            violations=legacy_result.violations,
            details=legacy_result.details,
            metadata={
                "structure_type": structure_params.get("type", "unknown"),
                "material": structure_params.get("material", "default")
            }
        )
        
    def _params_to_structure(self, params: Dict[str, Any]) -> Dict[str, Any]:
        structure = {
            "type": "beam",
            "material": self._parameters.get("material", "steel"),
            "length": 10.0,
            "width": 0.5,
            "height": 0.8,
            "load": 1000.0,
            "support_type": "simply_supported"
        }
        
        for key in params:
            if key == "length" or "length" in key.lower():
                structure["length"] = float(params[key])
            elif key == "width" or "width" in key.lower():
                structure["width"] = float(params[key])
            elif key == "height" or "height" in key.lower():
                structure["height"] = float(params[key])
            elif key == "load" or "load" in key.lower():
                structure["load"] = float(params[key])
            elif key == "values":
                values = np.array(params[key])
                if len(values) >= 4:
                    structure["length"] = abs(values[0] * 10)
                    structure["width"] = abs(values[1]) + 0.1
                    structure["height"] = abs(values[2]) + 0.1
                    structure["load"] = abs(values[3] * 10000)
            elif key == "observation":
                values = np.array(params[key])
                if len(values) >= 4:
                    structure["length"] = abs(values[0] * 10)
                    structure["width"] = abs(values[1]) + 0.1
                    structure["height"] = abs(values[2]) + 0.1
                    structure["load"] = abs(values[3] * 10000)
                    
        return structure
        
    def shutdown(self) -> None:
        self._legacy_constraint = None
        super().shutdown()


class EnergyConstraintAdapter(ConstraintInterface):
    """
    Adapter for legacy EnergyConstraint to the new pluggable interface.
    """
    
    def __init__(self):
        super().__init__()
        self._legacy_constraint: Optional[LegacyEnergy] = None
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="energy_conservation",
            description="Energy conservation and thermodynamic constraints",
            version="1.0.0",
            category=ConstraintCategory.ENERGY,
            constraint_type=ConstraintType.EQUALITY,
            parameters=[
                ConstraintParameter(
                    name="safety_margin",
                    param_type="float",
                    description="Safety margin factor",
                    default_value=0.15,
                    min_value=0.0,
                    max_value=0.5
                )
            ],
            tags=["energy", "thermodynamics", "conservation", "entropy"]
        )
        
    def _setup(self) -> None:
        from ..core.config import PhysicsConfig
        from ..physics_constraints.constraints import EnergyConstraint
        config = PhysicsConfig(
            safety_margin=self._parameters.get("safety_margin", 0.15)
        )
        self._legacy_constraint = EnergyConstraint(config)
        
    def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
        if self._legacy_constraint is None:
            self._setup()
            
        energy_system = self._params_to_energy(params)
        
        legacy_result = self._legacy_constraint.validate(energy_system)
        
        return ConstraintResult(
            valid=legacy_result.valid,
            score=legacy_result.score,
            constraint_type=self.name,
            violations=legacy_result.violations,
            details=legacy_result.details
        )
        
    def _params_to_energy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        system = {
            "type": "mechanical",
            "kinetic_energy": 100.0,
            "potential_energy": 200.0,
            "thermal_energy": 50.0,
            "initial_energy": 350.0,
            "efficiency": 0.85,
            "temperature_hot": 500.0,
            "temperature_cold": 300.0
        }
        
        for key in params:
            if "kinetic" in key.lower():
                system["kinetic_energy"] = float(params[key])
            elif "potential" in key.lower():
                system["potential_energy"] = float(params[key])
            elif "thermal" in key.lower():
                system["thermal_energy"] = float(params[key])
            elif "initial" in key.lower():
                system["initial_energy"] = float(params[key])
            elif "efficiency" in key.lower():
                system["efficiency"] = float(params[key])
            elif "temperature_hot" in key.lower() or "temp_hot" in key.lower():
                system["temperature_hot"] = float(params[key])
            elif "temperature_cold" in key.lower() or "temp_cold" in key.lower():
                system["temperature_cold"] = float(params[key])
            elif key == "values":
                values = np.array(params[key])
                if len(values) >= 5:
                    system["kinetic_energy"] = abs(values[0] * 100)
                    system["potential_energy"] = abs(values[1] * 200)
                    system["thermal_energy"] = abs(values[2] * 50)
                    system["temperature_hot"] = abs(values[3] * 100) + 300
                    system["temperature_cold"] = abs(values[4] * 50) + 200
            elif key == "observation":
                values = np.array(params[key])
                if len(values) >= 5:
                    system["kinetic_energy"] = abs(values[0] * 100)
                    system["potential_energy"] = abs(values[1] * 200)
                    system["thermal_energy"] = abs(values[2] * 50)
                    system["temperature_hot"] = abs(values[3] * 100) + 300
                    system["temperature_cold"] = abs(values[4] * 50) + 200
                    
        system["initial_energy"] = (
            system["kinetic_energy"] + 
            system["potential_energy"] + 
            system["thermal_energy"]
        )
        
        return system
        
    def shutdown(self) -> None:
        self._legacy_constraint = None
        super().shutdown()


class MolecularConstraintAdapter(ConstraintInterface):
    """
    Adapter for legacy MolecularDesignConstraint to the new pluggable interface.
    """
    
    def __init__(self):
        super().__init__()
        self._legacy_constraint: Optional[LegacyMolecular] = None
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="molecular_design",
            description="Molecular design constraints for drug discovery",
            version="1.0.0",
            category=ConstraintCategory.MOLECULAR,
            constraint_type=ConstraintType.INEQUALITY,
            parameters=[
                ConstraintParameter(
                    name="safety_margin",
                    param_type="float",
                    description="Safety margin factor",
                    default_value=0.15,
                    min_value=0.0,
                    max_value=0.5
                ),
                ConstraintParameter(
                    name="max_molecular_weight",
                    param_type="float",
                    description="Maximum molecular weight (Lipinski rule)",
                    default_value=500.0,
                    min_value=100.0,
                    unit="Da"
                )
            ],
            tags=["molecular", "drug", "lipinski", "chemistry", "valence"]
        )
        
    def _setup(self) -> None:
        from ..core.config import PhysicsConfig
        from ..physics_constraints.constraints import MolecularDesignConstraint
        config = PhysicsConfig(
            safety_margin=self._parameters.get("safety_margin", 0.15)
        )
        self._legacy_constraint = MolecularDesignConstraint(config)
        
    def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
        if self._legacy_constraint is None:
            self._setup()
            
        molecule = self._params_to_molecule(params)
        
        legacy_result = self._legacy_constraint.validate(molecule)
        
        return ConstraintResult(
            valid=legacy_result.valid,
            score=legacy_result.score,
            constraint_type=self.name,
            violations=legacy_result.violations,
            details=legacy_result.details
        )
        
    def _params_to_molecule(self, params: Dict[str, Any]) -> Dict[str, Any]:
        max_mw = self._parameters.get("max_molecular_weight", 500.0)
        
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
        
        for key in params:
            if "molecular_weight" in key.lower() or "mw" in key.lower():
                molecule["molecular_weight"] = float(params[key])
            elif "logp" in key.lower():
                molecule["logP"] = float(params[key])
            elif "hbd" in key.lower() or "hydrogen_bond_donor" in key.lower():
                molecule["num_hbd"] = int(params[key])
            elif "hba" in key.lower() or "hydrogen_bond_acceptor" in key.lower():
                molecule["num_hba"] = int(params[key])
            elif "rotatable" in key.lower():
                molecule["num_rotatable"] = int(params[key])
            elif key == "values":
                values = np.array(params[key])
                if len(values) >= 5:
                    molecule["molecular_weight"] = abs(values[0] * max_mw)
                    molecule["logP"] = values[1] * 10
                    molecule["num_hbd"] = int(abs(values[2] * 10))
                    molecule["num_hba"] = int(abs(values[3] * 15))
                    molecule["num_rotatable"] = int(abs(values[4] * 15))
            elif key == "observation":
                values = np.array(params[key])
                if len(values) >= 5:
                    molecule["molecular_weight"] = abs(values[0] * max_mw)
                    molecule["logP"] = values[1] * 10
                    molecule["num_hbd"] = int(abs(values[2] * 10))
                    molecule["num_hba"] = int(abs(values[3] * 15))
                    molecule["num_rotatable"] = int(abs(values[4] * 15))
                    
        return molecule
        
    def shutdown(self) -> None:
        self._legacy_constraint = None
        super().shutdown()


ConstraintRegistry.register("structural_stability", StructuralConstraintAdapter)
ConstraintRegistry.register("energy_conservation", EnergyConstraintAdapter)
ConstraintRegistry.register("molecular_design", MolecularConstraintAdapter)
