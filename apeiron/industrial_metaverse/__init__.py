"""
长春工业元宇宙平台接口 (Changchun Industrial Metaverse Interface)
=====================================================================

本模块提供与长春本地工业元宇宙平台的实时数据对接功能，
实现物理工厂与数字孪生的"虚实共生"。
"""

import logging
from typing import (
    Any, Dict, List, Optional, Tuple, Union, Callable,
    Protocol, runtime_checkable
)
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
import json
import asyncio
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime, timedelta
import numpy as np
import warnings

try:
    import paho.mqtt.client as mqtt
    HAS_MQTT = True
except ImportError:
    HAS_MQTT = False

try:
    import websockets
    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False

try:
    from opcua import Client, ua
    HAS_OPCUA = True
except ImportError:
    HAS_OPCUA = False

try:
    import aiohttp
    HAS_AIOHTTP = True
except ImportError:
    HAS_AIOHTTP = False


class IndustryType(Enum):
    AUTOMOTIVE = "automotive"
    RAILWAY = "railway"
    OPTOELECTRONIC = "optoelectronic"
    BIOMEDICAL = "biomedical"
    AGRICULTURE = "agriculture"
    GENERAL = "general"


class DataCategory(Enum):
    ENERGY_CONSUMPTION = "energy_consumption"
    EQUIPMENT_LOAD = "equipment_load"
    EQUIPMENT_STATUS = "equipment_status"
    ENVIRONMENT = "environment"
    PRODUCTION = "production"
    QUALITY = "quality"


class EquipmentHealth(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    FAILED = "failed"
    UNKNOWN = "unknown"


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class EnergyConsumptionData:
    timestamp: float
    device_id: str
    device_name: str
    active_power: float
    reactive_power: float
    apparent_power: float
    voltage: float
    current: float
    power_factor: float
    energy_consumed_kwh: float
    cumulative_energy_kwh: float
    peak_demand_kw: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        return np.array([
            self.active_power,
            self.reactive_power,
            self.apparent_power,
            self.voltage / 1000.0,
            self.current / 100.0,
            self.power_factor,
            self.energy_consumed_kwh,
            self.peak_demand_kw,
        ])


@dataclass
class EquipmentLoadData:
    timestamp: float
    device_id: str
    device_name: str
    cpu_utilization: float
    memory_utilization: float
    disk_utilization: float
    network_utilization: float
    gpu_utilization: float
    quantum_gate_fidelity: float
    quantum_coherence_time: float
    queue_length: int
    task_count: int
    processing_rate: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        return np.array([
            self.cpu_utilization / 100.0,
            self.memory_utilization / 100.0,
            self.disk_utilization / 100.0,
            self.network_utilization / 100.0,
            self.gpu_utilization / 100.0,
            self.quantum_gate_fidelity if self.quantum_gate_fidelity > 0 else 0.99,
            min(self.quantum_coherence_time / 1000.0, 1.0) if self.quantum_coherence_time > 0 else 1.0,
            min(self.queue_length / 100.0, 1.0),
            min(self.task_count / 1000.0, 1.0),
            min(self.processing_rate / 1000.0, 1.0),
        ])


@dataclass
class EquipmentStatusData:
    timestamp: float
    device_id: str
    device_name: str
    health_status: EquipmentHealth
    temperature: float
    vibration: float
    noise_level: float
    operating_hours: float
    error_code: Optional[str]
    warning_count: int
    last_maintenance_date: Optional[float]
    predicted_failure_probability: float
    remaining_useful_life: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        health_map = {
            EquipmentHealth.HEALTHY: 1.0,
            EquipmentHealth.WARNING: 0.7,
            EquipmentHealth.CRITICAL: 0.3,
            EquipmentHealth.FAILED: 0.0,
            EquipmentHealth.UNKNOWN: 0.5,
        }
        return np.array([
            health_map.get(self.health_status, 0.5),
            self.temperature / 100.0,
            self.vibration / 10.0,
            self.noise_level / 100.0,
            min(self.operating_hours / 10000.0, 1.0),
            1.0 if self.error_code is None else 0.0,
            min(self.warning_count / 100.0, 1.0),
            self.predicted_failure_probability,
            min(self.remaining_useful_life / 1000.0, 1.0),
        ])


@dataclass
class IndustrialMetaverseConfig:
    platform_name: str = "changchun_industrial_metaverse"
    region: str = "changchun"
    industry_type: IndustryType = IndustryType.AUTOMOTIVE
    
    update_interval_ms: float = 1000.0
    data_buffer_size: int = 10000
    enable_real_time_sync: bool = True
    enable_prediction: bool = True
    
    mqtt_broker: Optional[str] = None
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "industrial/"
    mqtt_username: Optional[str] = None
    mqtt_password: Optional[str] = None
    
    opcua_endpoint: Optional[str] = None
    opcua_username: Optional[str] = None
    opcua_password: Optional[str] = None
    
    http_api_endpoint: Optional[str] = None
    http_api_token: Optional[str] = None
    
    websocket_endpoint: Optional[str] = None
    
    energy_monitoring_enabled: bool = True
    load_monitoring_enabled: bool = True
    equipment_health_enabled: bool = True
    environment_monitoring_enabled: bool = True
    
    anomaly_detection_enabled: bool = True
    anomaly_threshold_std: float = 3.0
    
    prediction_horizon_minutes: int = 60
    failure_prediction_enabled: bool = True
    price_peak_prediction_enabled: bool = True
    
    logging_enabled: bool = True
    persist_to_disk: bool = False
    persistence_path: str = "./industrial_metaverse_data"


class BaseMetaverseAdapter(ABC):
    def __init__(
        self,
        adapter_id: str,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.adapter_id = adapter_id
        self.config = config
        self.logger = logger or logging.getLogger(f"Metaverse.{adapter_id}")
        self._connected = False
        self._reading_count = 0
        self._error_count = 0
        self._lock = threading.Lock()
    
    @abstractmethod
    def connect(self) -> bool:
        pass
    
    @abstractmethod
    def disconnect(self) -> bool:
        pass
    
    @abstractmethod
    def read_energy_data(self) -> Optional[EnergyConsumptionData]:
        pass
    
    @abstractmethod
    def read_load_data(self) -> Optional[EquipmentLoadData]:
        pass
    
    @abstractmethod
    def read_status_data(self) -> Optional[EquipmentStatusData]:
        pass
    
    def is_connected(self) -> bool:
        return self._connected
    
    def _create_energy_data(
        self,
        device_id: str,
        device_name: str,
        active_power: float,
        reactive_power: float = 0.0,
        voltage: float = 380.0,
        current: float = 0.0,
        energy_consumed: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EnergyConsumptionData:
        apparent_power = np.sqrt(active_power**2 + reactive_power**2)
        power_factor = active_power / apparent_power if apparent_power > 0 else 1.0
        
        return EnergyConsumptionData(
            timestamp=time.time(),
            device_id=device_id,
            device_name=device_name,
            active_power=active_power,
            reactive_power=reactive_power,
            apparent_power=apparent_power,
            voltage=voltage,
            current=current,
            power_factor=power_factor,
            energy_consumed_kwh=energy_consumed,
            cumulative_energy_kwh=energy_consumed,
            peak_demand_kw=active_power / 1000.0,
            metadata=metadata or {},
        )
    
    def _create_load_data(
        self,
        device_id: str,
        device_name: str,
        cpu_util: float = 0.0,
        memory_util: float = 0.0,
        gpu_util: float = 0.0,
        queue_length: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EquipmentLoadData:
        return EquipmentLoadData(
            timestamp=time.time(),
            device_id=device_id,
            device_name=device_name,
            cpu_utilization=cpu_util,
            memory_utilization=memory_util,
            disk_utilization=0.0,
            network_utilization=0.0,
            gpu_utilization=gpu_util,
            quantum_gate_fidelity=0.99,
            quantum_coherence_time=100.0,
            queue_length=queue_length,
            task_count=queue_length * 2,
            processing_rate=100.0,
            metadata=metadata or {},
        )
    
    def _create_status_data(
        self,
        device_id: str,
        device_name: str,
        health: EquipmentHealth = EquipmentHealth.HEALTHY,
        temperature: float = 25.0,
        vibration: float = 0.0,
        failure_prob: float = 0.0,
        rul: float = 1000.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EquipmentStatusData:
        return EquipmentStatusData(
            timestamp=time.time(),
            device_id=device_id,
            device_name=device_name,
            health_status=health,
            temperature=temperature,
            vibration=vibration,
            noise_level=40.0,
            operating_hours=1000.0,
            error_code=None,
            warning_count=0,
            last_maintenance_date=time.time() - 86400 * 30,
            predicted_failure_probability=failure_prob,
            remaining_useful_life=rul,
            metadata=metadata or {},
        )


class MockChangchunMetaverseAdapter(BaseMetaverseAdapter):
    def __init__(
        self,
        adapter_id: str,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(adapter_id, config, logger)
        
        self._energy_buffer: deque = deque(maxlen=100)
        self._load_buffer: deque = deque(maxlen=100)
        self._status_buffer: deque = deque(maxlen=100)
        
        self._step_count = 0
        self._base_energy_consumption = 500.0
        self._base_cpu_utilization = 30.0
        self._base_temperature = 25.0
        
        self._polling_thread: Optional[threading.Thread] = None
        self._running = False
        
        self._device_names = {
            IndustryType.AUTOMOTIVE: [
                "冲压生产线_001", "焊接机器人_002", "涂装车间_003",
                "总装流水线_004", "质检工位_005", "AGV调度系统_006",
            ],
            IndustryType.RAILWAY: [
                "车体焊接线_001", "转向架装配_002", "车辆调试_003",
                "整车试验台_004", "牵引电机测试_005", "制动系统检测_006",
            ],
            IndustryType.OPTOELECTRONIC: [
                "晶圆加工_001", "光刻工艺_002", "封装测试_003",
                "光学镀膜_004", "精密装配_005", "质量检测_006",
            ],
            IndustryType.BIOMEDICAL: [
                "生物反应器_001", "发酵罐_002", "纯化系统_003",
                "灌装生产线_004", "灭菌设备_005", "实验室分析_006",
            ],
            IndustryType.AGRICULTURE: [
                "粮食加工_001", "饲料生产_002", "屠宰分割_003",
                "冷藏存储_004", "包装运输_005", "质量检测_006",
            ],
            IndustryType.GENERAL: [
                "生产线_A_001", "生产线_B_002", "仓库系统_003",
                "质检中心_004", "能源管理_005", "调度中心_006",
            ],
        }
    
    def connect(self) -> bool:
        self._running = True
        self._polling_thread = threading.Thread(target=self._simulation_loop, daemon=True)
        self._polling_thread.start()
        self._connected = True
        
        self.logger.info(f"Mock Changchun Industrial Metaverse adapter started (industry: {self.config.industry_type.value})")
        return True
    
    def _simulation_loop(self):
        import time
        
        device_names = self._device_names.get(self.config.industry_type, self._device_names[IndustryType.GENERAL])
        
        while self._running:
            self._step_count += 1
            
            hour = datetime.now().hour
            is_work_hour = 8 <= hour < 18
            is_peak_hour = (8 <= hour < 12) or (18 <= hour < 22)
            
            work_factor = 1.0 if is_work_hour else 0.3
            peak_factor = 1.5 if is_peak_hour else 1.0
            
            for i, device_name in enumerate(device_names[:3]):
                device_id = f"device_{i+1:03d}"
                
                energy_trend = np.sin(self._step_count * 0.01 + i) * 0.2
                energy_noise = np.random.normal(0, 0.1)
                active_power = (
                    self._base_energy_consumption 
                    * work_factor 
                    * peak_factor 
                    * (1 + energy_trend + energy_noise)
                )
                
                energy_data = self._create_energy_data(
                    device_id=device_id,
                    device_name=device_name,
                    active_power=active_power,
                    reactive_power=active_power * 0.3,
                    voltage=380.0 + np.random.normal(0, 5.0),
                    current=active_power / 380.0 * np.sqrt(3) + np.random.normal(0, 1.0),
                    energy_consumed=active_power * 0.000278,
                )
                
                with self._lock:
                    self._energy_buffer.append(energy_data)
                
                cpu_trend = np.sin(self._step_count * 0.02 + i * 2) * 0.3
                cpu_noise = np.random.normal(0, 0.1)
                cpu_util = (
                    self._base_cpu_utilization 
                    * work_factor 
                    * (1 + cpu_trend + cpu_noise)
                )
                cpu_util = max(0, min(100, cpu_util))
                
                load_data = self._create_load_data(
                    device_id=device_id,
                    device_name=device_name,
                    cpu_util=cpu_util,
                    memory_util=50 + np.random.normal(0, 10),
                    gpu_util=20 + np.random.normal(0, 5) if i == 0 else 0,
                    queue_length=int(np.random.poisson(5 * work_factor)),
                )
                
                with self._lock:
                    self._load_buffer.append(load_data)
                
                temp_trend = np.sin(self._step_count * 0.005 + i) * 5
                temp_noise = np.random.normal(0, 1.0)
                temperature = self._base_temperature + temp_trend + temp_noise + (cpu_util - 30) * 0.2
                
                vibration = 0.1 + cpu_util * 0.02 + np.random.normal(0, 0.05)
                
                failure_prob = 0.001
                if temperature > 60:
                    failure_prob += (temperature - 60) * 0.02
                if vibration > 2.0:
                    failure_prob += (vibration - 2.0) * 0.05
                
                if failure_prob > 0.1:
                    health = EquipmentHealth.CRITICAL
                elif failure_prob > 0.05:
                    health = EquipmentHealth.WARNING
                else:
                    health = EquipmentHealth.HEALTHY
                
                rul = max(100, 1000 - self._step_count * 0.1 - failure_prob * 500)
                
                status_data = self._create_status_data(
                    device_id=device_id,
                    device_name=device_name,
                    health=health,
                    temperature=temperature,
                    vibration=vibration,
                    failure_prob=min(1.0, failure_prob),
                    rul=rul,
                )
                
                with self._lock:
                    self._status_buffer.append(status_data)
            
            time.sleep(self.config.update_interval_ms / 1000.0)
    
    def disconnect(self) -> bool:
        self._running = False
        self._connected = False
        
        if self._polling_thread:
            self._polling_thread.join(timeout=2.0)
        
        self.logger.info("Mock Changchun Industrial Metaverse adapter stopped")
        return True
    
    def read_energy_data(self) -> Optional[EnergyConsumptionData]:
        if not self._connected:
            return None
        with self._lock:
            if self._energy_buffer:
                return self._energy_buffer.popleft()
        return None
    
    def read_load_data(self) -> Optional[EquipmentLoadData]:
        if not self._connected:
            return None
        with self._lock:
            if self._load_buffer:
                return self._load_buffer.popleft()
        return None
    
    def read_status_data(self) -> Optional[EquipmentStatusData]:
        if not self._connected:
            return None
        with self._lock:
            if self._status_buffer:
                return self._status_buffer.popleft()
        return None


class DataSynchronizer:
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.Synchronizer")
        
        self._energy_history: deque = deque(maxlen=config.data_buffer_size)
        self._load_history: deque = deque(maxlen=config.data_buffer_size)
        self._status_history: deque = deque(maxlen=config.data_buffer_size)
        
        self._energy_statistics: Dict[str, Dict[str, float]] = {}
        self._load_statistics: Dict[str, Dict[str, float]] = {}
        
        self._anomalies: List[Dict[str, Any]] = []
    
    def sync_energy_data(self, data: EnergyConsumptionData):
        self._energy_history.append(data)
        
        device_id = data.device_id
        if device_id not in self._energy_statistics:
            self._energy_statistics[device_id] = {
                "count": 0,
                "mean": 0.0,
                "std": 0.0,
                "min": float("inf"),
                "max": -float("inf"),
                "sum": 0.0,
            }
        
        stats = self._energy_statistics[device_id]
        stats["count"] += 1
        stats["sum"] += data.active_power
        stats["min"] = min(stats["min"], data.active_power)
        stats["max"] = max(stats["max"], data.active_power)
        
        if stats["count"] > 1:
            values = [d.active_power for d in self._energy_history if d.device_id == device_id]
            if len(values) >= 2:
                stats["mean"] = np.mean(values)
                stats["std"] = np.std(values) + 1e-6
        
        if self.config.anomaly_detection_enabled and stats["count"] > 20:
            z_score = abs(data.active_power - stats["mean"]) / stats["std"]
            if z_score > self.config.anomaly_threshold_std:
                anomaly = {
                    "timestamp": time.time(),
                    "category": "energy",
                    "device_id": device_id,
                    "value": data.active_power,
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "z_score": z_score,
                    "severity": "warning" if z_score > 5 else "info",
                }
                self._anomalies.append(anomaly)
                self.logger.warning(f"Energy anomaly detected for {device_id}: z_score={z_score:.2f}")
    
    def sync_load_data(self, data: EquipmentLoadData):
        self._load_history.append(data)
        
        device_id = data.device_id
        if device_id not in self._load_statistics:
            self._load_statistics[device_id] = {
                "count": 0,
                "cpu_mean": 0.0,
                "cpu_std": 0.0,
                "memory_mean": 0.0,
                "queue_mean": 0.0,
            }
        
        stats = self._load_statistics[device_id]
        stats["count"] += 1
    
    def sync_status_data(self, data: EquipmentStatusData):
        self._status_history.append(data)
        
        if data.health_status in [EquipmentHealth.WARNING, EquipmentHealth.CRITICAL]:
            self.logger.warning(
                f"Equipment health alert: {data.device_name} "
                f"status={data.health_status.value}, "
                f"failure_prob={data.predicted_failure_probability:.4f}"
            )
    
    def get_energy_statistics(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        if device_id:
            return self._energy_statistics.get(device_id, {})
        
        summary = {
            "total_devices": len(self._energy_statistics),
            "total_readings": sum(s["count"] for s in self._energy_statistics.values()),
            "devices": self._energy_statistics.copy(),
        }
        return summary
    
    def get_latest_energy_data(self, device_id: Optional[str] = None) -> Optional[Union[EnergyConsumptionData, List[EnergyConsumptionData]]]:
        if not self._energy_history:
            return None
        
        if device_id:
            device_data = [d for d in reversed(self._energy_history) if d.device_id == device_id]
            return device_data[0] if device_data else None
        
        return list(self._energy_history)[-10:]
    
    def get_latest_load_data(self, device_id: Optional[str] = None) -> Optional[Union[EquipmentLoadData, List[EquipmentLoadData]]]:
        if not self._load_history:
            return None
        
        if device_id:
            device_data = [d for d in reversed(self._load_history) if d.device_id == device_id]
            return device_data[0] if device_data else None
        
        return list(self._load_history)[-10:]
    
    def get_latest_status_data(self, device_id: Optional[str] = None) -> Optional[Union[EquipmentStatusData, List[EquipmentStatusData]]]:
        if not self._status_history:
            return None
        
        if device_id:
            device_data = [d for d in reversed(self._status_history) if d.device_id == device_id]
            return device_data[0] if device_data else None
        
        return list(self._status_history)[-10:]
    
    def get_anomalies(self, clear: bool = False) -> List[Dict[str, Any]]:
        anomalies = self._anomalies.copy()
        if clear:
            self._anomalies.clear()
        return anomalies


class EquipmentFailurePredictor:
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.FailurePredictor")
        
        self._device_models: Dict[str, Dict[str, Any]] = {}
        self._prediction_history: deque = deque(maxlen=1000)
        
        self._failure_thresholds = {
            "temperature_high": 65.0,
            "vibration_high": 2.5,
            "cpu_util_high": 95.0,
            "queue_length_high": 100,
        }
    
    def register_device(self, device_id: str, device_type: str = "general"):
        self._device_models[device_id] = {
            "device_type": device_type,
            "training_data": deque(maxlen=1000),
            "baseline_temperature": 25.0,
            "baseline_vibration": 0.1,
            "failure_count": 0,
            "warning_count": 0,
        }
        self.logger.info(f"Device registered for failure prediction: {device_id}")
    
    def predict_failure(
        self,
        device_id: str,
        status_data: EquipmentStatusData,
        energy_data: Optional[EnergyConsumptionData] = None,
        load_data: Optional[EquipmentLoadData] = None,
    ) -> Dict[str, Any]:
        if device_id not in self._device_models:
            self.register_device(device_id)
        
        model = self._device_models[device_id]
        
        feature_vector = self._extract_features(status_data, energy_data, load_data)
        
        failure_probability = self._calculate_failure_probability(feature_vector, model)
        
        rul = self._estimate_remaining_useful_life(feature_vector, model, status_data)
        
        risk_level = self._assess_risk(failure_probability, rul)
        
        prediction = {
            "timestamp": time.time(),
            "device_id": device_id,
            "failure_probability": failure_probability,
            "remaining_useful_life_hours": rul,
            "risk_level": risk_level,
            "features": feature_vector,
            "recommendations": self._generate_recommendations(failure_probability, rul, feature_vector),
        }
        
        self._prediction_history.append(prediction)
        
        return prediction
    
    def _extract_features(
        self,
        status_data: EquipmentStatusData,
        energy_data: Optional[EnergyConsumptionData],
        load_data: Optional[EquipmentLoadData],
    ) -> Dict[str, float]:
        features = {
            "temperature": status_data.temperature,
            "vibration": status_data.vibration,
            "noise_level": status_data.noise_level,
            "operating_hours": status_data.operating_hours,
            "warning_count": status_data.warning_count,
        }
        
        if energy_data:
            features.update({
                "active_power": energy_data.active_power,
                "power_factor": energy_data.power_factor,
                "energy_consumed": energy_data.energy_consumed_kwh,
            })
        
        if load_data:
            features.update({
                "cpu_utilization": load_data.cpu_utilization,
                "memory_utilization": load_data.memory_utilization,
                "queue_length": load_data.queue_length,
            })
        
        return features
    
    def _calculate_failure_probability(
        self,
        features: Dict[str, float],
        model: Dict[str, Any],
    ) -> float:
        prob = 0.0
        
        temp = features.get("temperature", 25.0)
        if temp > self._failure_thresholds["temperature_high"]:
            prob += (temp - self._failure_thresholds["temperature_high"]) * 0.02
        
        vib = features.get("vibration", 0.0)
        if vib > self._failure_thresholds["vibration_high"]:
            prob += (vib - self._failure_thresholds["vibration_high"]) * 0.1
        
        cpu = features.get("cpu_utilization", 0.0)
        if cpu > self._failure_thresholds["cpu_util_high"]:
            prob += (cpu - self._failure_thresholds["cpu_util_high"]) * 0.005
        
        queue = features.get("queue_length", 0)
        if queue > self._failure_thresholds["queue_length_high"]:
            prob += 0.1
        
        warnings = features.get("warning_count", 0)
        prob += warnings * 0.02
        
        hours = features.get("operating_hours", 0)
        prob += min(hours / 100000.0, 0.1)
        
        return min(1.0, prob)
    
    def _estimate_remaining_useful_life(
        self,
        features: Dict[str, float],
        model: Dict[str, Any],
        status_data: EquipmentStatusData,
    ) -> float:
        base_rul = 1000.0
        
        temp = features.get("temperature", 25.0)
        if temp > 50:
            base_rul *= max(0.5, 1.0 - (temp - 50) * 0.02)
        
        vib = features.get("vibration", 0.0)
        if vib > 1.0:
            base_rul *= max(0.3, 1.0 - (vib - 1.0) * 0.1)
        
        warnings = features.get("warning_count", 0)
        base_rul *= max(0.1, 1.0 - warnings * 0.1)
        
        return max(0.1, base_rul)
    
    def _assess_risk(self, failure_prob: float, rul: float) -> str:
        if failure_prob > 0.5 or rul < 10:
            return "critical"
        elif failure_prob > 0.2 or rul < 100:
            return "high"
        elif failure_prob > 0.05 or rul < 500:
            return "medium"
        else:
            return "low"
    
    def _generate_recommendations(
        self,
        failure_prob: float,
        rul: float,
        features: Dict[str, float],
    ) -> List[str]:
        recommendations = []
        
        if failure_prob > 0.5:
            recommendations.append("紧急：设备需要立即停机检修")
        elif failure_prob > 0.2:
            recommendations.append("警告：建议尽快安排维护")
        elif failure_prob > 0.05:
            recommendations.append("注意：增加监控频率")
        
        temp = features.get("temperature", 25.0)
        if temp > 60:
            recommendations.append(f"温度过高 ({temp:.1f}°C)，建议检查冷却系统")
        
        vib = features.get("vibration", 0.0)
        if vib > 2.0:
            recommendations.append(f"振动异常 ({vib:.2f})，建议检查机械部件")
        
        cpu = features.get("cpu_utilization", 0.0)
        if cpu > 90:
            recommendations.append(f"CPU负载过高 ({cpu:.1f}%)，建议减负或扩容")
        
        if not recommendations:
            recommendations.append("设备运行正常，继续监控")
        
        return recommendations
    
    def get_prediction_statistics(self) -> Dict[str, Any]:
        if not self._prediction_history:
            return {"total_predictions": 0}
        
        probs = [p["failure_probability"] for p in self._prediction_history]
        ruls = [p["remaining_useful_life_hours"] for p in self._prediction_history]
        
        return {
            "total_predictions": len(self._prediction_history),
            "registered_devices": len(self._device_models),
            "avg_failure_probability": np.mean(probs) if probs else 0.0,
            "avg_remaining_life": np.mean(ruls) if ruls else 0.0,
            "min_remaining_life": np.min(ruls) if ruls else 0.0,
            "devices": list(self._device_models.keys()),
        }


class PricePeakPredictor:
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.PricePeakPredictor")
        
        self._price_history: deque = deque(maxlen=10000)
        self._peak_events: List[Dict[str, Any]] = []
        
        self._peak_threshold_factor = 1.5
        self._baseline_price = 0.45
        self._peak_price_multiplier = 2.0
    
    def record_price(self, price: float, timestamp: Optional[float] = None):
        if timestamp is None:
            timestamp = time.time()
        
        self._price_history.append({
            "timestamp": timestamp,
            "price": price,
        })
        
        if len(self._price_history) > 100:
            recent_prices = [p["price"] for p in list(self._price_history)[-100:]]
            baseline = np.mean(recent_prices)
            
            if price > baseline * self._peak_threshold_factor:
                peak_event = {
                    "timestamp": timestamp,
                    "price": price,
                    "baseline": baseline,
                    "ratio": price / baseline,
                    "predicted_duration_minutes": self._predict_peak_duration(timestamp),
                }
                self._peak_events.append(peak_event)
                self.logger.warning(f"Price peak detected: {price:.4f} (baseline: {baseline:.4f}, ratio: {price/baseline:.2f}x)")
    
    def predict_next_peak(
        self,
        horizon_minutes: Optional[int] = None,
    ) -> Dict[str, Any]:
        if horizon_minutes is None:
            horizon_minutes = self.config.prediction_horizon_minutes
        
        now = datetime.now()
        current_hour = now.hour
        
        is_weekday = now.weekday() < 5
        
        peak_windows = [
            {"start": 8, "end": 12, "probability": 0.9, "description": "早高峰"},
            {"start": 18, "end": 22, "probability": 0.95, "description": "晚高峰"},
        ]
        
        upcoming_peaks = []
        
        for window in peak_windows:
            if current_hour < window["start"]:
                minutes_to_start = (window["start"] - current_hour) * 60
                if minutes_to_start <= horizon_minutes:
                    upcoming_peaks.append({
                        **window,
                        "minutes_to_start": minutes_to_start,
                        "expected_price": self._baseline_price * self._peak_price_multiplier,
                    })
            elif window["start"] <= current_hour < window["end"]:
                upcoming_peaks.append({
                    **window,
                    "minutes_to_start": 0,
                    "is_active": True,
                    "minutes_remaining": (window["end"] - current_hour) * 60,
                    "expected_price": self._baseline_price * self._peak_price_multiplier,
                })
        
        if not is_weekday:
            for peak in upcoming_peaks:
                peak["probability"] *= 0.6
                peak["description"] += " (周末，概率降低)"
        
        recommendation = self._generate_recommendation(upcoming_peaks)
        
        return {
            "prediction_time": now.isoformat(),
            "current_hour": current_hour,
            "is_weekday": is_weekday,
            "horizon_minutes": horizon_minutes,
            "upcoming_peaks": upcoming_peaks,
            "has_upcoming_peak": len(upcoming_peaks) > 0,
            "baseline_price": self._baseline_price,
            "peak_price_multiplier": self._peak_price_multiplier,
            "recommendation": recommendation,
        }
    
    def _predict_peak_duration(self, timestamp: float) -> int:
        dt = datetime.fromtimestamp(timestamp)
        hour = dt.hour
        
        if 8 <= hour < 12:
            return (12 - hour) * 60
        elif 18 <= hour < 22:
            return (22 - hour) * 60
        else:
            return 60
    
    def _generate_recommendation(self, upcoming_peaks: List[Dict]) -> str:
        if not upcoming_peaks:
            return "当前及近期无电价峰值，适合执行计算任务"
        
        active_peaks = [p for p in upcoming_peaks if p.get("is_active")]
        
        if active_peaks:
            peak = active_peaks[0]
            return (
                f"当前处于电价峰值时段 ({peak['description']})，"
                f"预计还将持续 {peak['minutes_remaining']} 分钟。"
                f"建议延迟非紧急任务至谷时段执行。"
            )
        
        next_peak = upcoming_peaks[0]
        if next_peak["minutes_to_start"] < 30:
            return (
                f"电价峰值即将来临（{next_peak['description']}，{next_peak['minutes_to_start']}分钟后开始）。"
                f"建议尽快完成当前任务，或延迟至谷时段。"
            )
        else:
            return (
                f"电价峰值预计在 {next_peak['minutes_to_start']} 分钟后到来（{next_peak['description']}）。"
                f"当前电价相对较低，适合执行计算密集型任务。"
            )
    
    def get_price_statistics(self) -> Dict[str, Any]:
        if not self._price_history:
            return {"total_records": 0}
        
        prices = [p["price"] for p in self._price_history]
        
        return {
            "total_records": len(self._price_history),
            "peak_events_count": len(self._peak_events),
            "current_price": prices[-1] if prices else None,
            "avg_price": np.mean(prices),
            "min_price": np.min(prices),
            "max_price": np.max(prices),
            "price_std": np.std(prices),
        }


class IndustrialMetaverseManager:
    def __init__(
        self,
        config: Optional[IndustrialMetaverseConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or IndustrialMetaverseConfig()
        self.logger = logger or logging.getLogger("Metaverse.Manager")
        
        self._adapters: Dict[str, MetaverseAdapterProtocol] = {}
        
        self._synchronizer = DataSynchronizer(self.config, self.logger)
        self._failure_predictor = EquipmentFailurePredictor(self.config, self.logger)
        self._price_predictor = PricePeakPredictor(self.config, self.logger)
        
        self._update_thread: Optional[threading.Thread] = None
        self._running = False
        self._update_callbacks: List[Callable[[Dict[str, Any]], None]] = []
        
        self._last_update_time: float = 0
        self._update_count: int = 0
    
    def register_adapter(self, adapter: MetaverseAdapterProtocol, adapter_id: str):
        self._adapters[adapter_id] = adapter
        self.logger.info(f"Metaverse adapter registered: {adapter_id}")
    
    def unregister_adapter(self, adapter_id: str):
        if adapter_id in self._adapters:
            del self._adapters[adapter_id]
            self.logger.info(f"Metaverse adapter unregistered: {adapter_id}")
    
    def connect_all(self) -> bool:
        all_connected = True
        
        for adapter_id, adapter in self._adapters.items():
            if not adapter.connect():
                self.logger.error(f"Failed to connect adapter: {adapter_id}")
                all_connected = False
        
        if all_connected and self._adapters:
            self._running = True
            self._update_thread = threading.Thread(target=self._update_loop, daemon=True)
            self._update_thread.start()
            self.logger.info("All metaverse adapters connected, update loop started")
        
        return all_connected
    
    def disconnect_all(self) -> bool:
        self._running = False
        
        if self._update_thread:
            self._update_thread.join(timeout=2.0)
        
        all_disconnected = True
        for adapter_id, adapter in self._adapters.items():
            if not adapter.disconnect():
                self.logger.error(f"Failed to disconnect adapter: {adapter_id}")
                all_disconnected = False
        
        self.logger.info("All metaverse adapters disconnected")
        return all_disconnected
    
    def add_update_callback(self, callback: Callable[[Dict[str, Any]], None]):
        self._update_callbacks.append(callback)
    
    def _update_loop(self):
        import time
        
        while self._running:
            try:
                update_data = self._collect_and_sync()
                
                if update_data:
                    self._last_update_time = time.time()
                    self._update_count += 1
                    
                    for callback in self._update_callbacks:
                        try:
                            callback(update_data)
                        except Exception as e:
                            self.logger.error(f"Callback error: {e}")
                
                time.sleep(self.config.update_interval_ms / 1000.0)
                
            except Exception as e:
                self.logger.error(f"Update loop error: {e}", exc_info=True)
                time.sleep(1.0)
    
    def _collect_and_sync(self) -> Optional[Dict[str, Any]]:
        energy_data_list = []
        load_data_list = []
        status_data_list = []
        
        for adapter_id, adapter in self._adapters.items():
            if not adapter.is_connected():
                continue
            
            energy_data = adapter.read_energy_data()
            if energy_data:
                energy_data_list.append(energy_data)
                self._synchronizer.sync_energy_data(energy_data)
                
                if self.config.energy_monitoring_enabled:
                    self._price_predictor.record_price(
                        energy_data.active_power / 1000.0 * 0.45
                    )
            
            load_data = adapter.read_load_data()
            if load_data:
                load_data_list.append(load_data)
                self._synchronizer.sync_load_data(load_data)
            
            status_data = adapter.read_status_data()
            if status_data:
                status_data_list.append(status_data)
                self._synchronizer.sync_status_data(status_data)
                
                if self.config.failure_prediction_enabled:
                    prediction = self._failure_predictor.predict_failure(
                        device_id=status_data.device_id,
                        status_data=status_data,
                        energy_data=energy_data_list[-1] if energy_data_list else None,
                        load_data=load_data_list[-1] if load_data_list else None,
                    )
                    
                    if prediction["risk_level"] in ["high", "critical"]:
                        self.logger.warning(
                            f"High risk prediction for {status_data.device_name}: "
                            f"failure_prob={prediction['failure_probability']:.4f}, "
                            f"rul={prediction['remaining_useful_life_hours']:.1f}h"
                        )
        
        if energy_data_list or load_data_list or status_data_list:
            return {
                "timestamp": time.time(),
                "energy_data": energy_data_list,
                "load_data": load_data_list,
                "status_data": status_data_list,
                "update_count": self._update_count,
            }
        
        return None
    
    def get_latest_energy_data(
        self,
        device_id: Optional[str] = None,
    ) -> Optional[Union[EnergyConsumptionData, List[EnergyConsumptionData]]]:
        return self._synchronizer.get_latest_energy_data(device_id)
    
    def get_latest_load_data(
        self,
        device_id: Optional[str] = None,
    ) -> Optional[Union[EquipmentLoadData, List[EquipmentLoadData]]]:
        return self._synchronizer.get_latest_load_data(device_id)
    
    def get_latest_status_data(
        self,
        device_id: Optional[str] = None,
    ) -> Optional[Union[EquipmentStatusData, List[EquipmentStatusData]]]:
        return self._synchronizer.get_latest_status_data(device_id)
    
    def get_energy_statistics(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        return self._synchronizer.get_energy_statistics(device_id)
    
    def predict_equipment_failure(
        self,
        device_id: str,
    ) -> Optional[Dict[str, Any]]:
        status_data = self.get_latest_status_data(device_id)
        energy_data = self.get_latest_energy_data(device_id)
        load_data = self.get_latest_load_data(device_id)
        
        if isinstance(status_data, list):
            status_data = status_data[0] if status_data else None
        if isinstance(energy_data, list):
            energy_data = energy_data[0] if energy_data else None
        if isinstance(load_data, list):
            load_data = load_data[0] if load_data else None
        
        if status_data is None:
            return None
        
        return self._failure_predictor.predict_failure(
            device_id=device_id,
            status_data=status_data,
            energy_data=energy_data,
            load_data=load_data,
        )
    
    def predict_price_peak(self, horizon_minutes: Optional[int] = None) -> Dict[str, Any]:
        return self._price_predictor.predict_next_peak(horizon_minutes)
    
    def get_anomalies(self, clear: bool = False) -> List[Dict[str, Any]]:
        return self._synchronizer.get_anomalies(clear)
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "update_count": self._update_count,
            "last_update_time": self._last_update_time,
            "connected_adapters": len(self._adapters),
            "energy_statistics": self._synchronizer.get_energy_statistics(),
            "failure_prediction_stats": self._failure_predictor.get_prediction_statistics(),
            "price_stats": self._price_predictor.get_price_statistics(),
        }
    
    def is_connected(self) -> bool:
        return self._running and all(
            adapter.is_connected() for adapter in self._adapters.values()
        )


HAS_INDUSTRIAL_METAVERSE = True

__all__ = [
    'IndustryType',
    'DataCategory',
    'EquipmentHealth',
    'AlertSeverity',
    'EnergyConsumptionData',
    'EquipmentLoadData',
    'EquipmentStatusData',
    'IndustrialMetaverseConfig',
    'BaseMetaverseAdapter',
    'MockChangchunMetaverseAdapter',
    'DataSynchronizer',
    'EquipmentFailurePredictor',
    'PricePeakPredictor',
    'IndustrialMetaverseManager',
    'HAS_INDUSTRIAL_METAVERSE',
]
