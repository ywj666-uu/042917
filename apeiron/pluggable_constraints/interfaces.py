import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable, Type
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
import numpy as np
from copy import deepcopy


class ConstraintType(Enum):
    EQUALITY = "equality"
    INEQUALITY = "inequality"
    BOUNDARY = "boundary"
    INITIAL = "initial"
    INTEGRAL = "integral"
    DIFFERENTIAL = "differential"


class ConstraintCategory(Enum):
    STRUCTURAL = "structural"
    ENERGY = "energy"
    MOLECULAR = "molecular"
    THERMAL = "thermal"
    FLUID = "fluid"
    ELECTROMAGNETIC = "electromagnetic"
    GEOMETRIC = "geometric"
    MATERIAL = "material"
    CUSTOM = "custom"


@dataclass
class ConstraintParameter:
    name: str
    param_type: str
    description: str = ""
    default_value: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[List[Any]] = None
    required: bool = False
    unit: str = ""
    
    def validate(self, value: Any) -> Tuple[bool, Optional[str]]:
        if self.required and value is None:
            return False, f"Parameter '{self.name}' is required"
            
        if self.allowed_values is not None:
            if value not in self.allowed_values:
                return False, f"Parameter '{self.name}' must be one of {self.allowed_values}"
                
        if self.min_value is not None and isinstance(value, (int, float)):
            if value < self.min_value:
                return False, f"Parameter '{self.name}' must be >= {self.min_value}"
                
        if self.max_value is not None and isinstance(value, (int, float)):
            if value > self.max_value:
                return False, f"Parameter '{self.name}' must be <= {self.max_value}"
                
        return True, None


@dataclass
class ConstraintMetadata:
    name: str
    description: str = ""
    version: str = "1.0.0"
    author: str = ""
    category: ConstraintCategory = ConstraintCategory.CUSTOM
    constraint_type: ConstraintType = ConstraintType.INEQUALITY
    parameters: List[ConstraintParameter] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    documentation_url: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "category": self.category.value,
            "constraint_type": self.constraint_type.value,
            "parameters": [
                {
                    "name": p.name,
                    "type": p.param_type,
                    "description": p.description,
                    "default": p.default_value,
                    "required": p.required,
                    "unit": p.unit
                }
                for p in self.parameters
            ],
            "tags": self.tags,
            "documentation_url": self.documentation_url
        }


@dataclass
class ConstraintResult:
    valid: bool
    score: float
    constraint_type: str
    violations: List[Dict[str, Any]] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "score": self.score,
            "constraint_type": self.constraint_type,
            "violation_count": len(self.violations),
            "violations": self.violations,
            "details": self.details,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConstraintResult":
        return cls(
            valid=data["valid"],
            score=data["score"],
            constraint_type=data["constraint_type"],
            violations=data.get("violations", []),
            details=data.get("details", {}),
            metadata=data.get("metadata", {})
        )


class ConstraintInterface(ABC):
    """
    Abstract base class for all pluggable constraints.
    
    Users should inherit from this class to implement custom constraints.
    
    Example:
        class MyCustomConstraint(ConstraintInterface):
            def __init__(self):
                super().__init__()
                self.metadata = ConstraintMetadata(
                    name="my_constraint",
                    description="My custom constraint",
                    category=ConstraintCategory.CUSTOM
                )
            
            def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
                value = params.get("value", 0)
                valid = value > 0
                score = 1.0 if valid else 0.0
                return ConstraintResult(valid=valid, score=score, constraint_type=self.name)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(f"apeiron.constraint.{self.__class__.__name__}")
        self._parameters: Dict[str, Any] = {}
        self._initialized = False
        self._evaluation_count = 0
        
    @property
    @abstractmethod
    def metadata(self) -> ConstraintMetadata:
        """
        Return the metadata for this constraint.
        Must be implemented by subclasses.
        """
        pass
    
    @property
    def name(self) -> str:
        return self.metadata.name
    
    @property
    def category(self) -> ConstraintCategory:
        return self.metadata.category
    
    @property
    def constraint_type(self) -> ConstraintType:
        return self.metadata.constraint_type
    
    def initialize(self, params: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize the constraint with optional parameters.
        
        Args:
            params: Dictionary of parameter values
        """
        self._validate_parameters(params or {})
        
        for param in self.metadata.parameters:
            if param.name in (params or {}):
                self._parameters[param.name] = params[param.name]
            elif param.default_value is not None:
                self._parameters[param.name] = param.default_value
        
        self._setup()
        self._initialized = True
        self.logger.info(f"Constraint '{self.name}' initialized")
        
    def _validate_parameters(self, params: Dict[str, Any]) -> None:
        for param_def in self.metadata.parameters:
            if param_def.name in params:
                valid, error = param_def.validate(params[param_def.name])
                if not valid:
                    raise ValueError(f"Invalid parameter '{param_def.name}': {error}")
                    
    def _setup(self) -> None:
        """
        Override this method for custom initialization logic.
        """
        pass
        
    @abstractmethod
    def evaluate(self, params: Dict[str, Any]) -> ConstraintResult:
        """
        Evaluate the constraint against the given parameters.
        
        Args:
            params: Dictionary of parameters to evaluate
            
        Returns:
            ConstraintResult containing validity, score, and violations
        """
        pass
        
    def evaluate_batch(self, params_list: List[Dict[str, Any]]) -> List[ConstraintResult]:
        """
        Evaluate the constraint against a batch of parameters.
        
        Args:
            params_list: List of parameter dictionaries
            
        Returns:
            List of ConstraintResult objects
        """
        return [self.evaluate(params) for params in params_list]
        
    def get_parameter(self, name: str) -> Any:
        return self._parameters.get(name)
        
    def set_parameter(self, name: str, value: Any) -> None:
        if name not in [p.name for p in self.metadata.parameters]:
            raise ValueError(f"Unknown parameter: {name}")
            
        for param_def in self.metadata.parameters:
            if param_def.name == name:
                valid, error = param_def.validate(value)
                if not valid:
                    raise ValueError(f"Invalid parameter value: {error}")
                break
                
        self._parameters[name] = value
        self.logger.info(f"Updated parameter '{name}' = {value}")
        
    def get_parameters(self) -> Dict[str, Any]:
        return deepcopy(self._parameters)
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "parameters": self._parameters,
            "initialized": self._initialized,
            "evaluation_count": self._evaluation_count
        }
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConstraintInterface":
        constraint = cls()
        constraint._parameters = deepcopy(data.get("parameters", {}))
        constraint._initialized = data.get("initialized", False)
        constraint._evaluation_count = data.get("evaluation_count", 0)
        return constraint
        
    def shutdown(self) -> None:
        """
        Clean up resources used by the constraint.
        Override for custom cleanup.
        """
        self.logger.info(f"Constraint '{self.name}' shut down")


class ConstraintRegistry:
    """
    Registry for managing pluggable constraints.
    
    Users can register custom constraints that will be automatically
    available to the RL optimization engine.
    """
    
    _instance: Optional["ConstraintRegistry"] = None
    _constraints: Dict[str, Type[ConstraintInterface]] = {}
    _instances: Dict[str, ConstraintInterface] = {}
    
    @classmethod
    def _ensure_instance(cls) -> None:
        """Ensure the singleton instance is created."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.logger = logging.getLogger("apeiron.constraint.registry")
    
    def __new__(cls) -> "ConstraintRegistry":
        cls._ensure_instance()
        return cls._instance
        
    @classmethod
    def register(cls, name: str, constraint_class: Type[ConstraintInterface]) -> None:
        """
        Register a constraint class.
        
        Args:
            name: Name to register the constraint under
            constraint_class: The constraint class to register
        """
        cls._constraints[name] = constraint_class
        cls._ensure_instance()
        cls._instance.logger.info(f"Registered constraint: {name}")
        
    @classmethod
    def register_instance(cls, name: str, constraint: ConstraintInterface) -> None:
        """
        Register a constraint instance.
        
        Args:
            name: Name to register the constraint under
            constraint: The constraint instance to register
        """
        cls._instances[name] = constraint
        cls._ensure_instance()
        cls._instance.logger.info(f"Registered constraint instance: {name}")
        
    @classmethod
    def get(cls, name: str, params: Optional[Dict[str, Any]] = None) -> ConstraintInterface:
        """
        Get a constraint instance by name.
        
        Args:
            name: Name of the constraint
            params: Optional parameters for initialization
            
        Returns:
            ConstraintInterface instance
        """
        if name in cls._instances:
            return cls._instances[name]
            
        if name in cls._constraints:
            constraint = cls._constraints[name]()
            if params:
                constraint.initialize(params)
            return constraint
            
        raise ValueError(f"Unknown constraint: {name}")
        
    @classmethod
    def get_all(cls) -> Dict[str, Type[ConstraintInterface]]:
        return cls._constraints.copy()
        
    @classmethod
    def get_instances(cls) -> Dict[str, ConstraintInterface]:
        return cls._instances.copy()
        
    @classmethod
    def list_all(cls) -> List[str]:
        return list(cls._constraints.keys()) + list(cls._instances.keys())
        
    @classmethod
    def unregister(cls, name: str) -> None:
        if name in cls._constraints:
            del cls._constraints[name]
        if name in cls._instances:
            cls._instances[name].shutdown()
            del cls._instances[name]
        cls._ensure_instance()
        cls._instance.logger.info(f"Unregistered constraint: {name}")
        
    @classmethod
    def clear(cls) -> None:
        for name in list(cls._instances.keys()):
            cls._instances[name].shutdown()
        cls._constraints.clear()
        cls._instances.clear()
        cls._ensure_instance()
        cls._instance.logger.info("Constraint registry cleared")


def register_constraint(name: Optional[str] = None) -> Callable:
    """
    Decorator to register a constraint class.
    
    Example:
        @register_constraint("my_constraint")
        class MyConstraint(ConstraintInterface):
            pass
    """
    def decorator(cls: Type[ConstraintInterface]) -> Type[ConstraintInterface]:
        constraint_name = name if name else cls.__name__
        ConstraintRegistry.register(constraint_name, cls)
        return cls
    return decorator
