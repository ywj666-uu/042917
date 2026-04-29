import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable, Type
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
import numpy as np
import json
import csv
from copy import deepcopy
from pathlib import Path

from .interfaces import (
    ConstraintInterface,
    ConstraintResult,
    ConstraintMetadata,
    ConstraintParameter,
    ConstraintCategory,
    ConstraintType,
    ConstraintRegistry
)


class SimulationDataType(Enum):
    CFD = "cfd"
    FEA = "fea"
    THERMAL = "thermal"
    STRUCTURAL = "structural"
    ELECTROMAGNETIC = "electromagnetic"
    GENERAL = "general"


@dataclass
class SimulationDataPoint:
    coordinates: np.ndarray
    values: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    time: Optional[float] = None
    error_estimate: Optional[float] = None


@dataclass
class SimulationDataset:
    data_type: SimulationDataType
    points: List[SimulationDataPoint]
    grid: Optional[np.ndarray] = None
    timesteps: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __len__(self) -> int:
        return len(self.points)
        
    def to_numpy(self) -> Tuple[np.ndarray, np.ndarray]:
        coords = np.array([p.coordinates for p in self.points])
        values = np.array([p.values for p in self.points])
        return coords, values
        
    def get_at_time(self, time: float) -> List[SimulationDataPoint]:
        return [p for p in self.points if p.time == time]
        
    def get_at_coordinate(self, coord: np.ndarray, tolerance: float = 1e-6) -> Optional[SimulationDataPoint]:
        for point in self.points:
            if np.linalg.norm(point.coordinates - coord) < tolerance:
                return point
        return None


class SimulationDataInterface(ConstraintInterface, ABC):
    """
    Abstract base class for simulation data import interfaces.
    
    Users can inherit from this class to create custom data importers
    for their specific simulation formats (CFD, FEA, etc.).
    
    Example:
        class MyCFDImporter(SimulationDataInterface):
            def __init__(self):
                super().__init__()
                self.data_type = SimulationDataType.CFD
                
            def load_from_file(self, filepath: str) -> SimulationDataset:
                # Implement custom file loading logic
                pass
    """
    
    def __init__(self):
        super().__init__()
        self._dataset: Optional[SimulationDataset] = None
        self._reference_values: Optional[Dict[str, float]] = None
        self._tolerance: float = 1e-6
        
    @property
    @abstractmethod
    def data_type(self) -> SimulationDataType:
        """Return the type of simulation data"""
        pass
        
    @abstractmethod
    def load_from_file(self, filepath: str) -> SimulationDataset:
        """
        Load simulation data from a file.
        
        Args:
            filepath: Path to the simulation data file
            
        Returns:
            SimulationDataset containing the loaded data
        """
        pass
        
    @abstractmethod
    def validate_against_data(self, 
                              candidate_values: np.ndarray,
                              coordinates: np.ndarray) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Validate candidate values against loaded simulation data.
        
        Args:
            candidate_values: Values to validate
            coordinates: Coordinates of the candidate values
            
        Returns:
            Tuple of (score, violations)
        """
        pass
        
    def load_dataset(self, dataset: SimulationDataset) -> None:
        """Load a dataset directly"""
        self._dataset = dataset
        self.logger.info(f"Loaded dataset with {len(dataset)} points")
        
    def get_dataset(self) -> Optional[SimulationDataset]:
        return self._dataset
        
    def set_reference_values(self, values: Dict[str, float]) -> None:
        """Set reference values for validation"""
        self._reference_values = values.copy()
        
    def set_tolerance(self, tolerance: float) -> None:
        self._tolerance = tolerance
        
    def interpolate_at(self, coordinates: np.ndarray) -> Optional[np.ndarray]:
        """
        Interpolate simulation data at given coordinates.
        
        Uses nearest neighbor or linear interpolation depending on availability.
        """
        if self._dataset is None:
            return None
            
        data_coords, data_values = self._dataset.to_numpy()
        
        if len(data_coords) == 0:
            return None
            
        distances = np.linalg.norm(data_coords - coordinates, axis=1)
        nearest_idx = np.argmin(distances)
        
        return data_values[nearest_idx].copy()
        
    def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
        """
        Evaluate the constraint by comparing against loaded simulation data.
        """
        if self._dataset is None:
            raise ValueError("No simulation data loaded. Call load_from_file() or load_dataset() first.")
            
        if "values" in params:
            candidate_values = np.array(params["values"])
        elif "field_values" in params:
            candidate_values = np.array(params["field_values"])
        else:
            candidate_values = np.array([])
            
        coordinates = params.get("coordinates", None)
        if coordinates is None:
            if len(candidate_values) > 0:
                coordinates = np.linspace(0, 1, len(candidate_values))
            else:
                return ConstraintResult(
                    valid=False,
                    score=0.0,
                    constraint_type=self.name,
                    violations=[{"type": "no_data", "message": "No values to validate"}]
                )
                
        score, violations = self.validate_against_data(candidate_values, coordinates)
        
        tolerance = params.get("tolerance", self._tolerance)
        valid = all(v.get("deviation", 0) < tolerance for v in violations) if violations else True
        
        return ConstraintResult(
            valid=valid,
            score=float(score),
            constraint_type=self.name,
            violations=violations,
            details={
                "data_type": self.data_type.value,
                "num_data_points": len(self._dataset) if self._dataset else 0,
                "tolerance": tolerance,
                "dataset_metadata": self._dataset.metadata if self._dataset else {}
            }
        )


class CSVDataInterface(SimulationDataInterface):
    """
    Data interface for CSV files.
    
    Expected format:
    - First row: header with column names
    - First N columns: coordinates (x, y, z, etc.)
    - Remaining columns: field values
    """
    
    def __init__(self):
        super().__init__()
        self._coord_columns: List[str] = ["x", "y", "z"]
        self._value_columns: Optional[List[str]] = None
        self._delimiter: str = ","
        self._has_header: bool = True
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="csv_data_interface",
            description="Import and validate against CSV simulation data",
            version="1.0.0",
            category=ConstraintCategory.CUSTOM,
            constraint_type=ConstraintType.INEQUALITY,
            parameters=[
                ConstraintParameter(
                    name="coord_columns",
                    param_type="list",
                    description="Column names for coordinates",
                    default_value=["x", "y", "z"]
                ),
                ConstraintParameter(
                    name="value_columns",
                    param_type="list",
                    description="Column names for values (all if None)",
                    default_value=None
                ),
                ConstraintParameter(
                    name="delimiter",
                    param_type="str",
                    description="CSV delimiter",
                    default_value=","
                ),
                ConstraintParameter(
                    name="tolerance",
                    param_type="float",
                    description="Validation tolerance",
                    default_value=1e-6
                )
            ],
            tags=["csv", "data", "import", "tabular"]
        )
        
    @property
    def data_type(self) -> SimulationDataType:
        return SimulationDataType.GENERAL
        
    def _setup(self) -> None:
        self._coord_columns = self._parameters.get("coord_columns", ["x", "y", "z"])
        self._value_columns = self._parameters.get("value_columns")
        self._delimiter = self._parameters.get("delimiter", ",")
        self._tolerance = self._parameters.get("tolerance", 1e-6)
        
    def load_from_file(self, filepath: str) -> SimulationDataset:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
            
        points: List[SimulationDataPoint] = []
        grid_data: List[np.ndarray] = []
        
        with open(filepath, 'r', newline='') as f:
            reader = csv.reader(f, delimiter=self._delimiter)
            
            headers = None
            if self._has_header:
                headers = next(reader)
                
            coord_indices = []
            value_indices = []
            
            if headers:
                for i, col in enumerate(headers):
                    if col in self._coord_columns:
                        coord_indices.append(i)
                    elif self._value_columns is None or col in self._value_columns:
                        value_indices.append(i)
            else:
                coord_indices = list(range(min(3, len(self._coord_columns))))
                value_indices = list(range(len(self._coord_columns), len(self._coord_columns) + 10))
                
            for row_idx, row in enumerate(reader):
                try:
                    coords = np.array([float(row[i]) for i in coord_indices if i < len(row)])
                    values = np.array([float(row[i]) for i in value_indices if i < len(row)])
                    
                    if len(coords) > 0 and len(values) > 0:
                        grid_data.append(coords)
                        points.append(SimulationDataPoint(
                            coordinates=coords,
                            values=values,
                            metadata={"row": row_idx}
                        ))
                except (ValueError, IndexError):
                    continue
                    
        grid = np.array(grid_data) if grid_data else None
        
        dataset = SimulationDataset(
            data_type=self.data_type,
            points=points,
            grid=grid,
            metadata={
                "source": str(filepath),
                "num_columns": len(headers) if headers else 0,
                "coord_columns": [headers[i] for i in coord_indices] if headers else coord_indices,
                "value_columns": [headers[i] for i in value_indices] if headers else value_indices
            }
        )
        
        self._dataset = dataset
        self.logger.info(f"Loaded {len(points)} data points from {filepath}")
        
        return dataset
        
    def validate_against_data(self,
                              candidate_values: np.ndarray,
                              coordinates: np.ndarray) -> Tuple[float, List[Dict[str, Any]]]:
        if self._dataset is None or len(self._dataset) == 0:
            return 0.0, [{"type": "no_data", "message": "No reference data loaded"}]
            
        violations: List[Dict[str, Any]] = []
        total_score = 0.0
        
        data_coords, data_values = self._dataset.to_numpy()
        
        for i, (coord, candidate) in enumerate(zip(coordinates, candidate_values)):
            distances = np.linalg.norm(data_coords - coord, axis=1)
            nearest_idx = np.argmin(distances)
            
            reference = data_values[nearest_idx]
            
            if len(reference) > 0:
                ref_val = reference[0] if len(reference) == 1 else np.mean(reference)
                deviation = abs(candidate - ref_val)
                
                if deviation > self._tolerance:
                    violations.append({
                        "type": "value_deviation",
                        "message": f"Value deviates from reference at coordinate {coord}",
                        "coordinate": coord.tolist(),
                        "candidate_value": float(candidate),
                        "reference_value": float(ref_val),
                        "deviation": float(deviation),
                        "nearest_data_index": int(nearest_idx)
                    })
                
                score = 1.0 / (1.0 + deviation)
                total_score += score
                
        mean_score = total_score / len(coordinates) if len(coordinates) > 0 else 0.0
        
        return mean_score, violations


class JSONDataInterface(SimulationDataInterface):
    """
    Data interface for JSON files.
    
    Expected format:
    {
        "metadata": {...},
        "data": [
            {"coordinates": [x, y, z], "values": [v1, v2, ...]},
            ...
        ]
    }
    """
    
    def __init__(self):
        super().__init__()
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="json_data_interface",
            description="Import and validate against JSON simulation data",
            version="1.0.0",
            category=ConstraintCategory.CUSTOM,
            constraint_type=ConstraintType.INEQUALITY,
            parameters=[
                ConstraintParameter(
                    name="tolerance",
                    param_type="float",
                    description="Validation tolerance",
                    default_value=1e-6
                )
            ],
            tags=["json", "data", "import", "structured"]
        )
        
    @property
    def data_type(self) -> SimulationDataType:
        return SimulationDataType.GENERAL
        
    def load_from_file(self, filepath: str) -> SimulationDataset:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
            
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        points: List[SimulationDataPoint] = []
        grid_data: List[np.ndarray] = []
        timesteps: List[float] = []
        
        metadata = data.get("metadata", {})
        data_items = data.get("data", [])
        
        for item in data_items:
            coords = np.array(item.get("coordinates", item.get("coord", [])))
            values = np.array(item.get("values", item.get("value", [])))
            time = item.get("time", None)
            
            if time is not None and time not in timesteps:
                timesteps.append(time)
                
            if len(coords) > 0:
                grid_data.append(coords)
                points.append(SimulationDataPoint(
                    coordinates=coords,
                    values=values,
                    time=time,
                    metadata=item.get("metadata", {})
                ))
                
        grid = np.array(grid_data) if grid_data else None
        timesteps = sorted(timesteps) if timesteps else None
        
        dataset = SimulationDataset(
            data_type=self.data_type,
            points=points,
            grid=grid,
            timesteps=timesteps,
            metadata={
                "source": str(filepath),
                **metadata
            }
        )
        
        self._dataset = dataset
        self.logger.info(f"Loaded {len(points)} data points from {filepath}")
        
        return dataset
        
    def validate_against_data(self,
                              candidate_values: np.ndarray,
                              coordinates: np.ndarray) -> Tuple[float, List[Dict[str, Any]]]:
        if self._dataset is None or len(self._dataset) == 0:
            return 0.0, [{"type": "no_data", "message": "No reference data loaded"}]
            
        violations: List[Dict[str, Any]] = []
        total_score = 0.0
        
        data_coords, data_values = self._dataset.to_numpy()
        
        for i, (coord, candidate) in enumerate(zip(coordinates, candidate_values)):
            distances = np.linalg.norm(data_coords - coord, axis=1)
            nearest_idx = np.argmin(distances)
            
            reference = data_values[nearest_idx]
            
            if len(reference) > 0:
                ref_val = reference[0] if len(reference) == 1 else np.mean(reference)
                deviation = abs(candidate - ref_val)
                
                if deviation > self._tolerance:
                    violations.append({
                        "type": "value_deviation",
                        "coordinate": coord.tolist(),
                        "candidate_value": float(candidate),
                        "reference_value": float(ref_val),
                        "deviation": float(deviation)
                    })
                
                score = 1.0 / (1.0 + deviation)
                total_score += score
                
        mean_score = total_score / len(coordinates) if len(coordinates) > 0 else 0.0
        
        return mean_score, violations


class CFDDataInterface(SimulationDataInterface):
    """
    Data interface for Computational Fluid Dynamics (CFD) data.
    
    Supports common CFD formats and provides specialized validation
    for fluid flow quantities.
    """
    
    def __init__(self):
        super().__init__()
        self._flow_quantities: Dict[str, Dict[str, Any]] = {
            "velocity": {"min": 0.0, "max": None, "unit": "m/s"},
            "pressure": {"min": 0.0, "max": None, "unit": "Pa"},
            "density": {"min": 0.0, "max": None, "unit": "kg/m³"},
            "temperature": {"min": 0.0, "max": None, "unit": "K"},
            "turbulence_kinetic_energy": {"min": 0.0, "max": None, "unit": "m²/s²"},
            "turbulence_dissipation": {"min": 0.0, "max": None, "unit": "m²/s³"}
        }
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="cfd_data_interface",
            description="Import and validate against CFD simulation data",
            version="1.0.0",
            category=ConstraintCategory.FLUID,
            constraint_type=ConstraintType.INEQUALITY,
            parameters=[
                ConstraintParameter(
                    name="tolerance",
                    param_type="float",
                    description="Validation tolerance",
                    default_value=1e-3
                ),
                ConstraintParameter(
                    name="reynolds_number",
                    param_type="float",
                    description="Flow Reynolds number",
                    default_value=None
                ),
                ConstraintParameter(
                    name="mach_number",
                    param_type="float",
                    description="Flow Mach number",
                    default_value=None
                )
            ],
            tags=["cfd", "fluid", "flow", "aerodynamics"]
        )
        
    @property
    def data_type(self) -> SimulationDataType:
        return SimulationDataType.CFD
        
    def load_from_file(self, filepath: str) -> SimulationDataset:
        ext = Path(filepath).suffix.lower()
        
        if ext == '.csv':
            csv_interface = CSVDataInterface()
            dataset = csv_interface.load_from_file(filepath)
            dataset.data_type = SimulationDataType.CFD
            self._dataset = dataset
            return dataset
        elif ext == '.json':
            json_interface = JSONDataInterface()
            dataset = json_interface.load_from_file(filepath)
            dataset.data_type = SimulationDataType.CFD
            self._dataset = dataset
            return dataset
        else:
            raise ValueError(f"Unsupported CFD file format: {ext}")
            
    def validate_against_data(self,
                              candidate_values: np.ndarray,
                              coordinates: np.ndarray) -> Tuple[float, List[Dict[str, Any]]]:
        base_score, violations = super().validate_against_data(candidate_values, coordinates)
        
        for value in candidate_values:
            if value < 0:
                violations.append({
                    "type": "physical_constraint_violation",
                    "message": f"Negative value ({value}) detected for physical quantity",
                    "value": float(value)
                })
                
        return base_score, violations


class FEADataInterface(SimulationDataInterface):
    """
    Data interface for Finite Element Analysis (FEA) data.
    
    Supports common FEA formats and provides specialized validation
    for structural quantities.
    """
    
    def __init__(self):
        super().__init__()
        self._structural_quantities: Dict[str, Dict[str, Any]] = {
            "displacement": {"min": None, "max": None, "unit": "m"},
            "stress": {"min": None, "max": None, "unit": "Pa"},
            "strain": {"min": None, "max": None, "unit": ""},
            "reaction_force": {"min": None, "max": None, "unit": "N"},
            "von_mises_stress": {"min": 0.0, "max": None, "unit": "Pa"}
        }
        
    @property
    def metadata(self) -> ConstraintMetadata:
        return ConstraintMetadata(
            name="fea_data_interface",
            description="Import and validate against FEA simulation data",
            version="1.0.0",
            category=ConstraintCategory.STRUCTURAL,
            constraint_type=ConstraintType.INEQUALITY,
            parameters=[
                ConstraintParameter(
                    name="tolerance",
                    param_type="float",
                    description="Validation tolerance",
                    default_value=1e-3
                ),
                ConstraintParameter(
                    name="yield_stress",
                    param_type="float",
                    description="Material yield stress for validation",
                    default_value=None
                ),
                ConstraintParameter(
                    name="youngs_modulus",
                    param_type="float",
                    description="Material Young's modulus",
                    default_value=None
                )
            ],
            tags=["fea", "structural", "stress", "finite_element"]
        )
        
    @property
    def data_type(self) -> SimulationDataType:
        return SimulationDataType.FEA
        
    def load_from_file(self, filepath: str) -> SimulationDataset:
        ext = Path(filepath).suffix.lower()
        
        if ext == '.csv':
            csv_interface = CSVDataInterface()
            dataset = csv_interface.load_from_file(filepath)
            dataset.data_type = SimulationDataType.FEA
            self._dataset = dataset
            return dataset
        elif ext == '.json':
            json_interface = JSONDataInterface()
            dataset = json_interface.load_from_file(filepath)
            dataset.data_type = SimulationDataType.FEA
            self._dataset = dataset
            return dataset
        else:
            raise ValueError(f"Unsupported FEA file format: {ext}")
            
    def validate_against_data(self,
                              candidate_values: np.ndarray,
                              coordinates: np.ndarray) -> Tuple[float, List[Dict[str, Any]]]:
        base_score, violations = super().validate_against_data(candidate_values, coordinates)
        
        yield_stress = self._parameters.get("yield_stress")
        if yield_stress is not None:
            for value in candidate_values:
                if abs(value) > yield_stress:
                    violations.append({
                        "type": "yield_violation",
                        "message": f"Stress ({value} Pa) exceeds yield stress ({yield_stress} Pa)",
                        "stress": float(value),
                        "yield_stress": float(yield_stress),
                        "ratio": float(abs(value) / yield_stress)
                    })
                    
        return base_score, violations


class SimulationDataRegistry:
    """
    Registry for simulation data interfaces.
    """
    
    _interfaces: Dict[str, Type[SimulationDataInterface]] = {}
    
    @classmethod
    def register(cls, name: str, interface_class: Type[SimulationDataInterface]) -> None:
        cls._interfaces[name] = interface_class
        
    @classmethod
    def get(cls, name: str) -> Type[SimulationDataInterface]:
        if name not in cls._interfaces:
            raise ValueError(f"Unknown data interface: {name}")
        return cls._interfaces[name]
        
    @classmethod
    def list_all(cls) -> List[str]:
        return list(cls._interfaces.keys())


SimulationDataRegistry.register("csv", CSVDataInterface)
SimulationDataRegistry.register("json", JSONDataInterface)
SimulationDataRegistry.register("cfd", CFDDataInterface)
SimulationDataRegistry.register("fea", FEADataInterface)

ConstraintRegistry.register("csv_data", CSVDataInterface)
ConstraintRegistry.register("json_data", JSONDataInterface)
ConstraintRegistry.register("cfd_data", CFDDataInterface)
ConstraintRegistry.register("fea_data", FEADataInterface)
