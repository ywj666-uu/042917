"""
长春工业元宇宙平台接口 (Changchun Industrial Metaverse Interface)
=====================================================================

本模块提供与长春本地工业元宇宙平台的实时数据对接功能，
实现物理工厂与数字孪生的"虚实共生"。

版本: v1.6.0
架构升级: 基于时空因果推理的动态特征融合架构
    - 时间和地理隐变量注入机制
    - 微秒级时间戳对齐（因果律保证）
    - 时序分析与地理特性动态基线生成
    - 周五晚高峰周期性特征卷积融合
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
import math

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

try:
    import scipy.signal as signal
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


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


class CausalConstraint(Enum):
    STRICT = "strict"
    LOOSE = "loose"
    NONE = "none"


@dataclass
class SpacetimeLatentVars:
    timestamp_us: int
    date: str
    hour_of_day: int
    day_of_week: int
    is_weekday: bool
    is_friday: bool
    is_evening_peak: bool
    is_morning_peak: bool
    is_work_hour: bool
    location: str
    region_code: int
    climate_factor: float
    grid_stability: float
    seasonal_factor: float
    encoded_vector: np.ndarray
    
    def to_vector(self) -> np.ndarray:
        return np.array([
            self.hour_of_day / 24.0,
            self.day_of_week / 7.0,
            1.0 if self.is_weekday else 0.0,
            1.0 if self.is_friday else 0.0,
            1.0 if self.is_evening_peak else 0.0,
            1.0 if self.is_morning_peak else 0.0,
            self.region_code / 100.0,
            self.climate_factor,
            self.grid_stability,
            self.seasonal_factor,
        ])


@dataclass
class EnergyConsumptionData:
    timestamp: float
    timestamp_us: int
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
    spacetime_latent: Optional[SpacetimeLatentVars] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        base = np.array([
            self.active_power,
            self.reactive_power,
            self.apparent_power,
            self.voltage / 1000.0,
            self.current / 100.0,
            self.power_factor,
            self.energy_consumed_kwh,
            self.peak_demand_kw,
        ])
        
        if self.spacetime_latent is not None:
            return np.concatenate([base, self.spacetime_latent.to_vector()])
        
        return base


@dataclass
class EquipmentLoadData:
    timestamp: float
    timestamp_us: int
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
    spacetime_latent: Optional[SpacetimeLatentVars] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        base = np.array([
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
        
        if self.spacetime_latent is not None:
            return np.concatenate([base, self.spacetime_latent.to_vector()])
        
        return base


@dataclass
class EquipmentStatusData:
    timestamp: float
    timestamp_us: int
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
    spacetime_latent: Optional[SpacetimeLatentVars] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        health_map = {
            EquipmentHealth.HEALTHY: 1.0,
            EquipmentHealth.WARNING: 0.7,
            EquipmentHealth.CRITICAL: 0.3,
            EquipmentHealth.FAILED: 0.0,
            EquipmentHealth.UNKNOWN: 0.5,
        }
        
        base = np.array([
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
        
        if self.spacetime_latent is not None:
            return np.concatenate([base, self.spacetime_latent.to_vector()])
        
        return base


@dataclass
class AlignedTimeSeries:
    device_id: str
    start_time_us: int
    end_time_us: int
    sampling_interval_us: int
    energy_samples: List[float]
    load_samples: List[float]
    status_samples: List[float]
    timestamps_us: List[int]
    causal_valid: bool
    alignment_confidence: float


@dataclass
class DynamicGeographicBaseline:
    region: str
    baseline_type: str
    reference_date: str
    time_series_values: np.ndarray
    time_series_timestamps: List[int]
    friday_peak_amplitude: float
    friday_peak_phase: float
    grid_load_correlation: float
    seasonal_adjustment: float
    baseline_values: np.ndarray
    upper_bound: np.ndarray
    lower_bound: np.ndarray


@dataclass
class CausalTimestampReport:
    device_id: str
    virtual_timestamp_us: int
    physical_timestamp_us: int
    time_delta_us: int
    causal_order_valid: bool
    causal_constraint: str
    violation_severity: float
    corrective_action: str
    report_time_us: int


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
    
    spacetime_latent_enabled: bool = True
    causal_timestamp_alignment: bool = True
    causal_constraint: CausalConstraint = CausalConstraint.STRICT
    max_time_drift_us: int = 10000
    
    geographic_baseline_enabled: bool = True
    friday_peak_analysis_enabled: bool = True
    grid_load_convolution_enabled: bool = True
    
    reference_timestamp: Optional[float] = None
    reference_date: str = "2026-05-01"


class SpacetimeLatentEncoder:
    CHANGCHUN_REGION_CODE = 43
    CHANGCHUN_CLIMATE_FACTOR = 0.65
    CHANGCHUN_GRID_STABILITY = 0.92
    
    MORNING_PEAK_START = 8
    MORNING_PEAK_END = 12
    EVENING_PEAK_START = 18
    EVENING_PEAK_END = 22
    WORK_START = 8
    WORK_END = 18
    
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.SpacetimeEncoder")
        self._reference_date = datetime.strptime(config.reference_date, "%Y-%m-%d").date()
        self._seasonal_cache: Dict[int, float] = {}
    
    def encode(
        self,
        timestamp_seconds: Optional[float] = None,
        timestamp_us: Optional[int] = None,
    ) -> SpacetimeLatentVars:
        if timestamp_us is not None:
            ts = timestamp_us
            dt = datetime.fromtimestamp(timestamp_us / 1_000_000.0)
        elif timestamp_seconds is not None:
            ts = int(timestamp_seconds * 1_000_000)
            dt = datetime.fromtimestamp(timestamp_seconds)
        else:
            ts = int(time.time() * 1_000_000)
            dt = datetime.now()
        
        hour_of_day = dt.hour
        day_of_week = dt.weekday()
        is_weekday = day_of_week < 5
        is_friday = day_of_week == 4
        
        is_morning_peak = self.MORNING_PEAK_START <= hour_of_day < self.MORNING_PEAK_END
        is_evening_peak = self.EVENING_PEAK_START <= hour_of_day < self.EVENING_PEAK_END
        is_work_hour = self.WORK_START <= hour_of_day < self.WORK_END
        
        seasonal_factor = self._calculate_seasonal_factor(dt.month)
        climate_factor = self._calculate_climate_factor(dt.month, dt.hour)
        
        region_code = self.CHANGCHUN_REGION_CODE
        grid_stability = self.CHANGCHUN_GRID_STABILITY
        
        if is_evening_peak and is_friday:
            grid_stability *= 0.95
        
        encoded_vector = np.array([
            hour_of_day / 24.0,
            day_of_week / 7.0,
            1.0 if is_weekday else 0.0,
            1.0 if is_friday else 0.0,
            1.0 if is_evening_peak else 0.0,
            1.0 if is_morning_peak else 0.0,
            region_code / 100.0,
            climate_factor,
            grid_stability,
            seasonal_factor,
        ])
        
        return SpacetimeLatentVars(
            timestamp_us=ts,
            date=dt.strftime("%Y-%m-%d"),
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            is_weekday=is_weekday,
            is_friday=is_friday,
            is_evening_peak=is_evening_peak,
            is_morning_peak=is_morning_peak,
            is_work_hour=is_work_hour,
            location=self.config.region,
            region_code=region_code,
            climate_factor=climate_factor,
            grid_stability=grid_stability,
            seasonal_factor=seasonal_factor,
            encoded_vector=encoded_vector,
        )
    
    def _calculate_seasonal_factor(self, month: int) -> float:
        if month in self._seasonal_cache:
            return self._seasonal_cache[month]
        
        seasonal_patterns = {
            1: 0.80,
            2: 0.85,
            3: 0.95,
            4: 1.00,
            5: 1.05,
            6: 1.10,
            7: 1.15,
            8: 1.10,
            9: 1.00,
            10: 0.95,
            11: 0.90,
            12: 0.85,
        }
        
        factor = seasonal_patterns.get(month, 1.0)
        self._seasonal_cache[month] = factor
        return factor
    
    def _calculate_climate_factor(self, month: int, hour: int) -> float:
        base_climate = self.CHANGCHUN_CLIMATE_FACTOR
        
        if month in [1, 2, 11, 12]:
            base_climate += 0.15
        elif month in [6, 7, 8]:
            base_climate += 0.10
        
        if 8 <= hour < 18:
            base_climate += 0.05
        
        return min(1.0, base_climate)
    
    def inject_into_energy_data(
        self,
        data: EnergyConsumptionData,
    ) -> EnergyConsumptionData:
        if data.spacetime_latent is None:
            data.spacetime_latent = self.encode(
                timestamp_seconds=data.timestamp,
                timestamp_us=data.timestamp_us,
            )
        return data
    
    def inject_into_load_data(
        self,
        data: EquipmentLoadData,
    ) -> EquipmentLoadData:
        if data.spacetime_latent is None:
            data.spacetime_latent = self.encode(
                timestamp_seconds=data.timestamp,
                timestamp_us=data.timestamp_us,
            )
        return data
    
    def inject_into_status_data(
        self,
        data: EquipmentStatusData,
    ) -> EquipmentStatusData:
        if data.spacetime_latent is None:
            data.spacetime_latent = self.encode(
                timestamp_seconds=data.timestamp,
                timestamp_us=data.timestamp_us,
            )
        return data


class CausalTimestampAligner:
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.CausalAligner")
        self._max_drift_us = config.max_time_drift_us
        self._causal_constraint = config.causal_constraint
        
        self._virtual_clock_offset_us: int = 0
        self._last_physical_timestamp_us: int = 0
        self._alignment_history: deque = deque(maxlen=10000)
        self._violation_history: deque = deque(maxlen=1000)
        
        self._lock = threading.Lock()
    
    def align(
        self,
        physical_timestamp_us: int,
        virtual_timestamp_us: Optional[int] = None,
        device_id: str = "unknown",
    ) -> Tuple[int, CausalTimestampReport]:
        with self._lock:
            if virtual_timestamp_us is None:
                virtual_timestamp_us = int(time.time() * 1_000_000)
            
            time_delta_us = virtual_timestamp_us - physical_timestamp_us
            causal_order_valid = self._check_causal_order(
                physical_timestamp_us,
                virtual_timestamp_us,
            )
            
            violation_severity = self._calculate_violation_severity(
                time_delta_us,
                causal_order_valid,
            )
            
            corrective_action = self._determine_corrective_action(
                violation_severity,
                time_delta_us,
            )
            
            aligned_timestamp_us = self._apply_correction(
                physical_timestamp_us,
                virtual_timestamp_us,
                corrective_action,
            )
            
            if not causal_order_valid or abs(time_delta_us) > self._max_drift_us:
                self._handle_violation(
                    physical_timestamp_us,
                    virtual_timestamp_us,
                    time_delta_us,
                    violation_severity,
                )
            
            report = CausalTimestampReport(
                device_id=device_id,
                virtual_timestamp_us=virtual_timestamp_us,
                physical_timestamp_us=physical_timestamp_us,
                time_delta_us=time_delta_us,
                causal_order_valid=causal_order_valid,
                causal_constraint=self._causal_constraint.value,
                violation_severity=violation_severity,
                corrective_action=corrective_action,
                report_time_us=int(time.time() * 1_000_000),
            )
            
            self._alignment_history.append({
                "aligned_timestamp_us": aligned_timestamp_us,
                "physical_timestamp_us": physical_timestamp_us,
                "virtual_timestamp_us": virtual_timestamp_us,
                "time_delta_us": time_delta_us,
                "causal_valid": causal_order_valid,
                "device_id": device_id,
            })
            
            if causal_order_valid:
                self._last_physical_timestamp_us = physical_timestamp_us
            
            return aligned_timestamp_us, report
    
    def _check_causal_order(
        self,
        physical_timestamp_us: int,
        virtual_timestamp_us: int,
    ) -> bool:
        if self._causal_constraint == CausalConstraint.NONE:
            return True
        
        if self._causal_constraint == CausalConstraint.LOOSE:
            return virtual_timestamp_us >= physical_timestamp_us - self._max_drift_us
        
        return virtual_timestamp_us >= physical_timestamp_us
    
    def _calculate_violation_severity(
        self,
        time_delta_us: int,
        causal_valid: bool,
    ) -> float:
        if causal_valid:
            return 0.0
        
        normalized_delta = abs(time_delta_us) / self._max_drift_us
        
        if time_delta_us < 0:
            severity = min(1.0, normalized_delta * 0.8)
        else:
            severity = min(1.0, normalized_delta * 0.3)
        
        return severity
    
    def _determine_corrective_action(
        self,
        violation_severity: float,
        time_delta_us: int,
    ) -> str:
        if violation_severity == 0.0:
            return "no_correction_needed"
        
        if violation_severity < 0.3:
            return "minor_clock_adjustment"
        elif violation_severity < 0.7:
            return "clock_synchronization"
        else:
            return "force_physical_timestamp"
    
    def _apply_correction(
        self,
        physical_timestamp_us: int,
        virtual_timestamp_us: int,
        corrective_action: str,
    ) -> int:
        if corrective_action == "no_correction_needed":
            return virtual_timestamp_us
        
        if corrective_action == "minor_clock_adjustment":
            adjustment = int((physical_timestamp_us - virtual_timestamp_us) * 0.1)
            self._virtual_clock_offset_us += adjustment
            return virtual_timestamp_us + adjustment
        
        if corrective_action == "clock_synchronization":
            adjustment = int((physical_timestamp_us - virtual_timestamp_us) * 0.5)
            self._virtual_clock_offset_us += adjustment
            return virtual_timestamp_us + adjustment
        
        return physical_timestamp_us
    
    def _handle_violation(
        self,
        physical_timestamp_us: int,
        virtual_timestamp_us: int,
        time_delta_us: int,
        violation_severity: float,
    ):
        self._violation_history.append({
            "timestamp_us": int(time.time() * 1_000_000),
            "physical_timestamp_us": physical_timestamp_us,
            "virtual_timestamp_us": virtual_timestamp_us,
            "time_delta_us": time_delta_us,
            "violation_severity": violation_severity,
        })
        
        if violation_severity > 0.7:
            self.logger.warning(
                f"Severe causal timestamp violation: "
                f"delta={time_delta_us}us, severity={violation_severity:.2f}"
            )
    
    def get_alignment_statistics(self) -> Dict[str, Any]:
        if not self._alignment_history:
            return {"total_alignments": 0}
        
        deltas = [h["time_delta_us"] for h in self._alignment_history]
        causal_valid = [h["causal_valid"] for h in self._alignment_history]
        
        return {
            "total_alignments": len(self._alignment_history),
            "violation_count": len(self._violation_history),
            "avg_time_delta_us": np.mean(deltas) if deltas else 0,
            "std_time_delta_us": np.std(deltas) if deltas else 0,
            "causal_valid_ratio": sum(causal_valid) / len(causal_valid) if causal_valid else 1.0,
            "virtual_clock_offset_us": self._virtual_clock_offset_us,
            "causal_constraint": self._causal_constraint.value,
        }
    
    def align_energy_data(
        self,
        data: EnergyConsumptionData,
        device_id: str,
    ) -> Tuple[EnergyConsumptionData, CausalTimestampReport]:
        aligned_ts, report = self.align(
            physical_timestamp_us=data.timestamp_us,
            device_id=device_id,
        )
        data.timestamp_us = aligned_ts
        data.timestamp = aligned_ts / 1_000_000.0
        return data, report
    
    def align_load_data(
        self,
        data: EquipmentLoadData,
        device_id: str,
    ) -> Tuple[EquipmentLoadData, CausalTimestampReport]:
        aligned_ts, report = self.align(
            physical_timestamp_us=data.timestamp_us,
            device_id=device_id,
        )
        data.timestamp_us = aligned_ts
        data.timestamp = aligned_ts / 1_000_000.0
        return data, report
    
    def align_status_data(
        self,
        data: EquipmentStatusData,
        device_id: str,
    ) -> Tuple[EquipmentStatusData, CausalTimestampReport]:
        aligned_ts, report = self.align(
            physical_timestamp_us=data.timestamp_us,
            device_id=device_id,
        )
        data.timestamp_us = aligned_ts
        data.timestamp = aligned_ts / 1_000_000.0
        return data, report


class GeographicBaselineGenerator:
    CHANGCHUN_HISTORICAL_GRID_LOAD = np.array([
        0.45, 0.40, 0.38, 0.37, 0.38, 0.42,
        0.55, 0.72, 0.85, 0.92, 0.88, 0.82,
        0.78, 0.75, 0.73, 0.74, 0.76, 0.82,
        0.95, 1.00, 0.98, 0.92, 0.85, 0.65,
    ])
    
    FRIDAY_EVENING_BOOST = np.array([
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.02,
        0.08, 0.15, 0.12, 0.08, 0.05, 0.02,
    ])
    
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.BaselineGenerator")
        
        self._region = config.region
        self._baseline_cache: Dict[str, DynamicGeographicBaseline] = {}
        self._convolution_kernel = self._create_convolution_kernel()
        
        self._lock = threading.Lock()
    
    def _create_convolution_kernel(self) -> np.ndarray:
        kernel_size = 7
        sigma = 2.0
        
        x = np.linspace(-3, 3, kernel_size)
        kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        
        return kernel
    
    def generate_baseline(
        self,
        baseline_type: str = "energy",
        reference_date: Optional[str] = None,
        spacetime_latent: Optional[SpacetimeLatentVars] = None,
    ) -> DynamicGeographicBaseline:
        cache_key = f"{baseline_type}_{reference_date or self.config.reference_date}"
        
        with self._lock:
            if cache_key in self._baseline_cache:
                return self._baseline_cache[cache_key]
        
        ref_date = reference_date or self.config.reference_date
        dt = datetime.strptime(ref_date, "%Y-%m-%d")
        
        if spacetime_latent is not None:
            is_friday = spacetime_latent.is_friday
            seasonal_adjustment = spacetime_latent.seasonal_factor
        else:
            day_of_week = dt.weekday()
            is_friday = day_of_week == 4
            seasonal_adjustment = self._calculate_seasonal_adjustment(dt.month)
        
        base_load = self.CHANGCHUN_HISTORICAL_GRID_LOAD.copy()
        
        if baseline_type == "energy":
            base_load = base_load * 1.0
        elif baseline_type == "load":
            base_load = base_load * 0.85
        elif baseline_type == "status":
            base_load = base_load * 0.70
        
        base_load = base_load * seasonal_adjustment
        
        friday_peak_amplitude = 0.0
        friday_peak_phase = 0.0
        
        if is_friday:
            friday_peak_amplitude = self.FRIDAY_EVENING_BOOST.max()
            friday_peak_phase = 19.0
            
            friday_component = self._convolve_friday_peak(base_load)
            base_load = base_load + friday_component
        
        if HAS_SCIPY:
            smoothed_baseline = signal.convolve(
                base_load,
                self._convolution_kernel,
                mode='same',
            )
        else:
            smoothed_baseline = base_load
        
        baseline_std = np.std(base_load)
        upper_bound = smoothed_baseline + baseline_std * 1.5
        lower_bound = smoothed_baseline - baseline_std * 0.5
        
        timestamps_us = []
        base_ts_us = int(dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1_000_000)
        for hour in range(24):
            timestamps_us.append(base_ts_us + hour * 3600 * 1_000_000)
        
        grid_load_correlation = self._calculate_grid_correlation(baseline_type)
        
        baseline = DynamicGeographicBaseline(
            region=self._region,
            baseline_type=baseline_type,
            reference_date=ref_date,
            time_series_values=base_load,
            time_series_timestamps=timestamps_us,
            friday_peak_amplitude=friday_peak_amplitude,
            friday_peak_phase=friday_peak_phase,
            grid_load_correlation=grid_load_correlation,
            seasonal_adjustment=seasonal_adjustment,
            baseline_values=smoothed_baseline,
            upper_bound=upper_bound,
            lower_bound=lower_bound,
        )
        
        with self._lock:
            self._baseline_cache[cache_key] = baseline
        
        return baseline
    
    def _convolve_friday_peak(self, base_load: np.ndarray) -> np.ndarray:
        friday_pattern = self.FRIDAY_EVENING_BOOST.copy()
        
        if HAS_SCIPY:
            return signal.convolve(
                friday_pattern,
                self._convolution_kernel,
                mode='same',
            )
        else:
            return friday_pattern
    
    def _calculate_seasonal_adjustment(self, month: int) -> float:
        seasonal_factors = {
            1: 1.25,
            2: 1.20,
            3: 1.10,
            4: 1.00,
            5: 0.95,
            6: 1.05,
            7: 1.15,
            8: 1.15,
            9: 1.00,
            10: 0.95,
            11: 1.10,
            12: 1.20,
        }
        return seasonal_factors.get(month, 1.0)
    
    def _calculate_grid_correlation(self, baseline_type: str) -> float:
        correlations = {
            "energy": 0.95,
            "load": 0.85,
            "status": 0.70,
        }
        return correlations.get(baseline_type, 0.80)
    
    def get_baseline_at_time(
        self,
        baseline: DynamicGeographicBaseline,
        hour_of_day: int,
    ) -> float:
        hour_idx = min(max(0, hour_of_day), 23)
        return baseline.baseline_values[hour_idx]
    
    def is_anomaly_vs_baseline(
        self,
        value: float,
        baseline: DynamicGeographicBaseline,
        hour_of_day: int,
        std_multiplier: float = 2.0,
    ) -> Tuple[bool, float]:
        hour_idx = min(max(0, hour_of_day), 23)
        
        baseline_val = baseline.baseline_values[hour_idx]
        upper = baseline.upper_bound[hour_idx]
        lower = baseline.lower_bound[hour_idx]
        
        std = (upper - baseline_val) / 1.5
        
        deviation = abs(value - baseline_val) / std if std > 0 else 0
        is_anomaly = deviation > std_multiplier
        
        return is_anomaly, deviation
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "cached_baselines": len(self._baseline_cache),
            "region": self._region,
            "kernel_size": len(self._convolution_kernel),
            "has_scipy": HAS_SCIPY,
        }


class SpacetimeCausalInferenceEngine:
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.SpacetimeCausal")
        
        self._spacetime_encoder = SpacetimeLatentEncoder(config, logger)
        self._timestamp_aligner = CausalTimestampAligner(config, logger)
        self._baseline_generator = GeographicBaselineGenerator(config, logger)
        
        self._aligned_series: Dict[str, AlignedTimeSeries] = {}
        self._lock = threading.Lock()
    
    def process_energy_data(
        self,
        data: EnergyConsumptionData,
        device_id: str,
    ) -> Tuple[EnergyConsumptionData, CausalTimestampReport, Optional[SpacetimeLatentVars]]:
        if self.config.causal_timestamp_alignment:
            data, report = self._timestamp_aligner.align_energy_data(data, device_id)
        else:
            report = self._create_dummy_report(data, device_id)
        
        if self.config.spacetime_latent_enabled:
            data = self._spacetime_encoder.inject_into_energy_data(data)
        
        return data, report, data.spacetime_latent
    
    def process_load_data(
        self,
        data: EquipmentLoadData,
        device_id: str,
    ) -> Tuple[EquipmentLoadData, CausalTimestampReport, Optional[SpacetimeLatentVars]]:
        if self.config.causal_timestamp_alignment:
            data, report = self._timestamp_aligner.align_load_data(data, device_id)
        else:
            report = self._create_dummy_report(data, device_id)
        
        if self.config.spacetime_latent_enabled:
            data = self._spacetime_encoder.inject_into_load_data(data)
        
        return data, report, data.spacetime_latent
    
    def process_status_data(
        self,
        data: EquipmentStatusData,
        device_id: str,
    ) -> Tuple[EquipmentStatusData, CausalTimestampReport, Optional[SpacetimeLatentVars]]:
        if self.config.causal_timestamp_alignment:
            data, report = self._timestamp_aligner.align_status_data(data, device_id)
        else:
            report = self._create_dummy_report(data, device_id)
        
        if self.config.spacetime_latent_enabled:
            data = self._spacetime_encoder.inject_into_status_data(data)
        
        return data, report, data.spacetime_latent
    
    def _create_dummy_report(
        self,
        data: Union[EnergyConsumptionData, EquipmentLoadData, EquipmentStatusData],
        device_id: str,
    ) -> CausalTimestampReport:
        return CausalTimestampReport(
            device_id=device_id,
            virtual_timestamp_us=data.timestamp_us,
            physical_timestamp_us=data.timestamp_us,
            time_delta_us=0,
            causal_order_valid=True,
            causal_constraint="none",
            violation_severity=0.0,
            corrective_action="no_correction_needed",
            report_time_us=int(time.time() * 1_000_000),
        )
    
    def generate_geographic_baseline(
        self,
        baseline_type: str = "energy",
        timestamp_seconds: Optional[float] = None,
    ) -> DynamicGeographicBaseline:
        spacetime_latent = self._latent_encoder.encode(timestamp_seconds)
        return self._baseline_generator.generate_baseline(
            baseline_type, 
            reference_date=spacetime_latent.date,
            spacetime_latent=spacetime_latent
        )
    
    def encode_spacetime(
        self,
        timestamp_seconds: Optional[float] = None,
    ) -> SpacetimeLatentVars:
        return self._spacetime_encoder.encode(timestamp_seconds)
    
    def align_timestamp(
        self,
        physical_timestamp_us: int,
        device_id: str,
    ) -> Tuple[int, CausalTimestampReport]:
        return self._timestamp_aligner.align(
            physical_timestamp_us=physical_timestamp_us,
            device_id=device_id,
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "spacetime_encoding_enabled": self.config.spacetime_latent_enabled,
            "causal_alignment_enabled": self.config.causal_timestamp_alignment,
            "geographic_baseline_enabled": self.config.geographic_baseline_enabled,
            "alignment_stats": self._timestamp_aligner.get_alignment_statistics(),
            "baseline_stats": self._baseline_generator.get_statistics(),
        }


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
    
    def _get_current_timestamp_us(self) -> int:
        return int(time.time() * 1_000_000)
    
    def _create_energy_data(
        self,
        device_id: str,
        device_name: str,
        active_power: float,
        reactive_power: float = 0.0,
        voltage: float = 380.0,
        current: float = 0.0,
        energy_consumed: float = 0.0,
        timestamp_us: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EnergyConsumptionData:
        if timestamp_us is None:
            timestamp_us = self._get_current_timestamp_us()
        
        timestamp_seconds = timestamp_us / 1_000_000.0
        apparent_power = np.sqrt(active_power**2 + reactive_power**2)
        power_factor = active_power / apparent_power if apparent_power > 0 else 1.0
        
        return EnergyConsumptionData(
            timestamp=timestamp_seconds,
            timestamp_us=timestamp_us,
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
            spacetime_latent=None,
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
        timestamp_us: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EquipmentLoadData:
        if timestamp_us is None:
            timestamp_us = self._get_current_timestamp_us()
        
        timestamp_seconds = timestamp_us / 1_000_000.0
        
        return EquipmentLoadData(
            timestamp=timestamp_seconds,
            timestamp_us=timestamp_us,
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
            spacetime_latent=None,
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
        timestamp_us: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EquipmentStatusData:
        if timestamp_us is None:
            timestamp_us = self._get_current_timestamp_us()
        
        timestamp_seconds = timestamp_us / 1_000_000.0
        
        return EquipmentStatusData(
            timestamp=timestamp_seconds,
            timestamp_us=timestamp_us,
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
            spacetime_latent=None,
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
        
        self._current_simulated_date = datetime.strptime(config.reference_date, "%Y-%m-%d")
    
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
            
            now = datetime.now()
            hour = now.hour
            day_of_week = now.weekday()
            
            is_work_hour = 8 <= hour < 18
            is_peak_hour = (8 <= hour < 12) or (18 <= hour < 22)
            is_friday = day_of_week == 4
            
            work_factor = 1.0 if is_work_hour else 0.3
            peak_factor = 1.5 if is_peak_hour else 1.0
            
            friday_boost = 1.08 if is_friday and is_peak_hour else 1.0
            
            for i, device_name in enumerate(device_names[:3]):
                device_id = f"device_{i+1:03d}"
                current_ts_us = self._get_current_timestamp_us()
                
                energy_trend = np.sin(self._step_count * 0.01 + i) * 0.2
                energy_noise = np.random.normal(0, 0.1)
                active_power = (
                    self._base_energy_consumption 
                    * work_factor 
                    * peak_factor 
                    * friday_boost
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
                    timestamp_us=current_ts_us,
                )
                
                with self._lock:
                    self._energy_buffer.append(energy_data)
                
                cpu_trend = np.sin(self._step_count * 0.02 + i * 2) * 0.3
                cpu_noise = np.random.normal(0, 0.1)
                cpu_util = (
                    self._base_cpu_utilization 
                    * work_factor 
                    * friday_boost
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
                    timestamp_us=current_ts_us + 1,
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
                    timestamp_us=current_ts_us + 2,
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
        
        self._spacetime_engine = SpacetimeCausalInferenceEngine(config, logger)
        
        self._energy_history: deque = deque(maxlen=config.data_buffer_size)
        self._load_history: deque = deque(maxlen=config.data_buffer_size)
        self._status_history: deque = deque(maxlen=config.data_buffer_size)
        
        self._energy_statistics: Dict[str, Dict[str, float]] = {}
        self._load_statistics: Dict[str, Dict[str, float]] = {}
        
        self._anomalies: List[Dict[str, Any]] = []
        self._alignment_reports: deque = deque(maxlen=1000)
        
        self._geographic_baseline: Optional[DynamicGeographicBaseline] = None
        if config.geographic_baseline_enabled:
            self._geographic_baseline = self._spacetime_engine.generate_geographic_baseline("energy")
    
    def sync_energy_data(self, data: EnergyConsumptionData):
        data, report, latent = self._spacetime_engine.process_energy_data(
            data,
            data.device_id,
        )
        
        if report.violation_severity > 0:
            self._alignment_reports.append(report)
        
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
        
        if self.config.geographic_baseline_enabled and self._geographic_baseline and latent:
            hour_idx = min(max(0, latent.hour_of_day), 23)
            baseline_val = self._geographic_baseline.baseline_values[hour_idx] * 10000
            
            deviation_ratio = data.active_power / baseline_val if baseline_val > 0 else 1.0
            
            if deviation_ratio > 1.3 or deviation_ratio < 0.7:
                anomaly = {
                    "timestamp": time.time(),
                    "timestamp_us": data.timestamp_us,
                    "category": "energy_geographic_anomaly",
                    "device_id": device_id,
                    "value": data.active_power,
                    "baseline": baseline_val,
                    "deviation_ratio": deviation_ratio,
                    "hour_of_day": latent.hour_of_day,
                    "is_friday": latent.is_friday,
                    "is_evening_peak": latent.is_evening_peak,
                    "severity": "warning" if abs(deviation_ratio - 1) > 0.5 else "info",
                }
                self._anomalies.append(anomaly)
                self.logger.warning(
                    f"Geographic baseline anomaly for {device_id}: "
                    f"value={data.active_power:.1f}, baseline={baseline_val:.1f}, "
                    f"ratio={deviation_ratio:.2f}"
                )
        
        if self.config.anomaly_detection_enabled and stats["count"] > 20:
            z_score = abs(data.active_power - stats["mean"]) / stats["std"]
            if z_score > self.config.anomaly_threshold_std:
                anomaly = {
                    "timestamp": time.time(),
                    "timestamp_us": data.timestamp_us,
                    "category": "energy_statistical_anomaly",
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
        data, report, latent = self._spacetime_engine.process_load_data(
            data,
            data.device_id,
        )
        
        if report.violation_severity > 0:
            self._alignment_reports.append(report)
        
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
        data, report, latent = self._spacetime_engine.process_status_data(
            data,
            data.device_id,
        )
        
        if report.violation_severity > 0:
            self._alignment_reports.append(report)
        
        self._status_history.append(data)
        
        if data.health_status in [EquipmentHealth.WARNING, EquipmentHealth.CRITICAL]:
            self.logger.warning(
                f"Equipment health alert: {data.device_name} "
                f"status={data.health_status.value}, "
                f"failure_prob={data.predicted_failure_probability:.4f}"
            )
    
    def get_spacetime_engine(self) -> SpacetimeCausalInferenceEngine:
        return self._spacetime_engine
    
    def get_geographic_baseline(self) -> Optional[DynamicGeographicBaseline]:
        return self._geographic_baseline
    
    def get_energy_statistics(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        if device_id:
            return self._energy_statistics.get(device_id, {})
        
        summary = {
            "total_devices": len(self._energy_statistics),
            "total_readings": sum(s["count"] for s in self._energy_statistics.values()),
            "devices": self._energy_statistics.copy(),
            "spacetime_causal_enabled": self.config.spacetime_latent_enabled,
            "causal_alignment_enabled": self.config.causal_timestamp_alignment,
        }
        return summary
    
    def get_alignment_statistics(self) -> Dict[str, Any]:
        return self._spacetime_engine.get_statistics()
    
    def get_latest_energy_data(
        self,
        device_id: Optional[str] = None,
    ) -> Optional[Union[EnergyConsumptionData, List[EnergyConsumptionData]]]:
        if not self._energy_history:
            return None
        
        if device_id:
            device_data = [d for d in reversed(self._energy_history) if d.device_id == device_id]
            return device_data[0] if device_data else None
        
        return list(self._energy_history)[-10:]
    
    def get_latest_load_data(
        self,
        device_id: Optional[str] = None,
    ) -> Optional[Union[EquipmentLoadData, List[EquipmentLoadData]]]:
        if not self._load_history:
            return None
        
        if device_id:
            device_data = [d for d in reversed(self._load_history) if d.device_id == device_id]
            return device_data[0] if device_data else None
        
        return list(self._load_history)[-10:]
    
    def get_latest_status_data(
        self,
        device_id: Optional[str] = None,
    ) -> Optional[Union[EquipmentStatusData, List[EquipmentStatusData]]]:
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
    
    def encode_current_spacetime(self) -> SpacetimeLatentVars:
        return self._spacetime_engine.encode_spacetime()


class EquipmentFailurePredictor:
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.FailurePredictor")
        
        self._spacetime_engine = SpacetimeCausalInferenceEngine(config, logger)
        
        self._device_models: Dict[str, Dict[str, Any]] = {}
        self._prediction_history: deque = deque(maxlen=1000)
        
        self._failure_thresholds = {
            "temperature_high": 65.0,
            "vibration_high": 2.5,
            "cpu_util_high": 95.0,
            "queue_length_high": 100,
        }
        
        self._spacetime_weight_factors = {
            "friday_evening_factor": 1.25,
            "peak_hour_factor": 1.15,
            "weekday_factor": 1.05,
            "seasonal_factor": 1.1,
            "grid_correlation_factor": 1.2,
        }
        
        self._geographic_baseline: Optional[DynamicGeographicBaseline] = None
        if config.geographic_baseline_enabled:
            self._geographic_baseline = self._spacetime_engine.generate_geographic_baseline("status")
    
    def register_device(self, device_id: str, device_type: str = "general"):
        self._device_models[device_id] = {
            "device_type": device_type,
            "training_data": deque(maxlen=1000),
            "baseline_temperature": 25.0,
            "baseline_vibration": 0.1,
            "failure_count": 0,
            "warning_count": 0,
            "spacetime_context": {},
        }
        self.logger.info(f"Device registered for failure prediction: {device_id}")
    
    def predict_failure(
        self,
        device_id: str,
        status_data: EquipmentStatusData,
        energy_data: Optional[EnergyConsumptionData] = None,
        load_data: Optional[EquipmentLoadData] = None,
        spacetime_latent: Optional[SpacetimeLatentVars] = None,
    ) -> Dict[str, Any]:
        if device_id not in self._device_models:
            self.register_device(device_id)
        
        model = self._device_models[device_id]
        
        if spacetime_latent is None and self.config.spacetime_latent_enabled:
            if status_data.spacetime_latent:
                spacetime_latent = status_data.spacetime_latent
            else:
                spacetime_latent = self._spacetime_engine.encode_spacetime(
                    timestamp_seconds=status_data.timestamp,
                )
        
        feature_vector = self._extract_features(
            status_data,
            energy_data,
            load_data,
            spacetime_latent,
        )
        
        failure_probability = self._calculate_failure_probability(
            feature_vector,
            model,
            spacetime_latent,
        )
        
        rul = self._estimate_remaining_useful_life(
            feature_vector,
            model,
            status_data,
            spacetime_latent,
        )
        
        risk_level = self._assess_risk(failure_probability, rul)
        
        prediction = {
            "timestamp": time.time(),
            "timestamp_us": status_data.timestamp_us,
            "device_id": device_id,
            "failure_probability": failure_probability,
            "remaining_useful_life_hours": rul,
            "risk_level": risk_level,
            "features": feature_vector,
            "spacetime_context": self._extract_spacetime_context(spacetime_latent),
            "recommendations": self._generate_recommendations(
                failure_probability,
                rul,
                feature_vector,
                spacetime_latent,
            ),
        }
        
        self._prediction_history.append(prediction)
        
        model["training_data"].append({
            "features": feature_vector,
            "prediction": failure_probability,
            "timestamp": time.time(),
        })
        
        return prediction
    
    def _extract_features(
        self,
        status_data: EquipmentStatusData,
        energy_data: Optional[EnergyConsumptionData],
        load_data: Optional[EquipmentLoadData],
        spacetime_latent: Optional[SpacetimeLatentVars],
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
        
        if spacetime_latent:
            features.update({
                "spacetime_hour": spacetime_latent.hour_of_day,
                "spacetime_day_of_week": spacetime_latent.day_of_week,
                "spacetime_is_friday": 1.0 if spacetime_latent.is_friday else 0.0,
                "spacetime_is_evening_peak": 1.0 if spacetime_latent.is_evening_peak else 0.0,
                "spacetime_is_morning_peak": 1.0 if spacetime_latent.is_morning_peak else 0.0,
                "spacetime_grid_stability": spacetime_latent.grid_stability,
                "spacetime_climate_factor": spacetime_latent.climate_factor,
                "spacetime_seasonal_factor": spacetime_latent.seasonal_factor,
            })
        
        return features
    
    def _calculate_failure_probability(
        self,
        features: Dict[str, float],
        model: Dict[str, Any],
        spacetime_latent: Optional[SpacetimeLatentVars],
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
        
        if spacetime_latent:
            if spacetime_latent.is_friday and spacetime_latent.is_evening_peak:
                prob *= self._spacetime_weight_factors["friday_evening_factor"]
            elif spacetime_latent.is_evening_peak or spacetime_latent.is_morning_peak:
                prob *= self._spacetime_weight_factors["peak_hour_factor"]
            
            if spacetime_latent.is_weekday:
                prob *= self._spacetime_weight_factors["weekday_factor"]
            
            prob *= spacetime_latent.seasonal_factor
        
        return min(1.0, prob)
    
    def _estimate_remaining_useful_life(
        self,
        features: Dict[str, float],
        model: Dict[str, Any],
        status_data: EquipmentStatusData,
        spacetime_latent: Optional[SpacetimeLatentVars],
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
        
        if spacetime_latent:
            if spacetime_latent.is_friday and spacetime_latent.is_evening_peak:
                base_rul *= 0.9
            
            base_rul *= spacetime_latent.grid_stability
        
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
    
    def _extract_spacetime_context(
        self,
        spacetime_latent: Optional[SpacetimeLatentVars],
    ) -> Dict[str, Any]:
        if spacetime_latent is None:
            return {"context_available": False}
        
        return {
            "context_available": True,
            "hour_of_day": spacetime_latent.hour_of_day,
            "day_of_week": spacetime_latent.day_of_week,
            "is_friday": spacetime_latent.is_friday,
            "is_evening_peak": spacetime_latent.is_evening_peak,
            "is_morning_peak": spacetime_latent.is_morning_peak,
            "is_weekday": spacetime_latent.is_weekday,
            "location": spacetime_latent.location,
            "region_code": spacetime_latent.region_code,
            "climate_factor": spacetime_latent.climate_factor,
            "grid_stability": spacetime_latent.grid_stability,
            "seasonal_factor": spacetime_latent.seasonal_factor,
        }
    
    def _generate_recommendations(
        self,
        failure_prob: float,
        rul: float,
        features: Dict[str, float],
        spacetime_latent: Optional[SpacetimeLatentVars],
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
        
        if spacetime_latent and spacetime_latent.is_friday and spacetime_latent.is_evening_peak:
            recommendations.append("周五晚高峰时段，电网负载较高，建议避免非紧急维护")
        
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
            "spacetime_encoding_enabled": self.config.spacetime_latent_enabled,
        }


class PricePeakPredictor:
    def __init__(
        self,
        config: IndustrialMetaverseConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("Metaverse.PricePeakPredictor")
        
        self._spacetime_engine = SpacetimeCausalInferenceEngine(config, logger)
        
        self._price_history: deque = deque(maxlen=10000)
        self._peak_events: List[Dict[str, Any]] = []
        
        self._peak_threshold_factor = 1.5
        self._baseline_price = 0.45
        self._peak_price_multiplier = 2.0
        
        self._geographic_baseline: Optional[DynamicGeographicBaseline] = None
        if config.geographic_baseline_enabled:
            self._geographic_baseline = self._spacetime_engine.generate_geographic_baseline("energy")
    
    def record_price(self, price: float, timestamp: Optional[float] = None):
        if timestamp is None:
            timestamp = time.time()
        
        self._price_history.append({
            "timestamp": timestamp,
            "timestamp_us": int(timestamp * 1_000_000),
            "price": price,
        })
        
        if len(self._price_history) > 100:
            recent_prices = [p["price"] for p in list(self._price_history)[-100:]]
            baseline = np.mean(recent_prices)
            
            if price > baseline * self._peak_threshold_factor:
                peak_event = {
                    "timestamp": timestamp,
                    "timestamp_us": int(timestamp * 1_000_000),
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
        
        spacetime_latent = self._spacetime_engine.encode_spacetime()
        
        current_hour = spacetime_latent.hour_of_day
        is_weekday = spacetime_latent.is_weekday
        is_friday = spacetime_latent.is_friday
        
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
        
        if is_friday:
            for peak in upcoming_peaks:
                if peak["description"].startswith("晚高峰"):
                    peak["probability"] = min(1.0, peak["probability"] * 1.2)
                    peak["description"] += " (周五，负载更高)"
                    peak["friday_peak_amplitude"] = 0.15
        
        recommendation = self._generate_recommendation(upcoming_peaks, is_friday)
        
        prediction_dt = datetime.fromtimestamp(spacetime_latent.timestamp_us / 1_000_000.0)
        
        return {
            "prediction_time": prediction_dt.isoformat(),
            "current_hour": current_hour,
            "is_weekday": is_weekday,
            "is_friday": is_friday,
            "horizon_minutes": horizon_minutes,
            "upcoming_peaks": upcoming_peaks,
            "has_upcoming_peak": len(upcoming_peaks) > 0,
            "baseline_price": self._baseline_price,
            "peak_price_multiplier": self._peak_price_multiplier,
            "recommendation": recommendation,
            "spacetime_context": {
                "grid_stability": spacetime_latent.grid_stability,
                "climate_factor": spacetime_latent.climate_factor,
                "seasonal_factor": spacetime_latent.seasonal_factor,
            },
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
    
    def _generate_recommendation(
        self,
        upcoming_peaks: List[Dict],
        is_friday: bool,
    ) -> str:
        if not upcoming_peaks:
            base_msg = "当前及近期无电价峰值，适合执行计算任务"
            if is_friday:
                base_msg += " (周五时段，建议确认任务优先级)"
            return base_msg
        
        active_peaks = [p for p in upcoming_peaks if p.get("is_active")]
        
        if active_peaks:
            peak = active_peaks[0]
            friday_note = " (周五晚高峰，电网负载较高)" if "friday_peak_amplitude" in peak else ""
            return (
                f"当前处于电价峰值时段 ({peak['description']}){friday_note}，"
                f"预计还将持续 {peak['minutes_remaining']} 分钟。"
                f"建议延迟非紧急任务至谷时段执行。"
            )
        
        next_peak = upcoming_peaks[0]
        friday_note = " (周五晚高峰，负载将更高)" if "friday_peak_amplitude" in next_peak else ""
        
        if next_peak["minutes_to_start"] < 30:
            return (
                f"电价峰值即将来临（{next_peak['description']}{friday_note}，"
                f"{next_peak['minutes_to_start']}分钟后开始）。"
                f"建议尽快完成当前任务，或延迟至谷时段。"
            )
        else:
            return (
                f"电价峰值预计在 {next_peak['minutes_to_start']} 分钟后到来（{next_peak['description']}{friday_note}）。"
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
            "geographic_baseline_available": self._geographic_baseline is not None,
        }


class IndustrialMetaverseManager:
    def __init__(
        self,
        config: Optional[IndustrialMetaverseConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or IndustrialMetaverseConfig()
        self.logger = logger or logging.getLogger("Metaverse.Manager")
        
        self._adapters: Dict[str, Any] = {}
        
        self._synchronizer = DataSynchronizer(self.config, self.logger)
        self._failure_predictor = EquipmentFailurePredictor(self.config, self.logger)
        self._price_predictor = PricePeakPredictor(self.config, self.logger)
        
        self._update_thread: Optional[threading.Thread] = None
        self._running = False
        self._update_callbacks: List[Callable[[Dict[str, Any]], None]] = []
        
        self._last_update_time: float = 0
        self._update_count: int = 0
    
    def register_adapter(self, adapter: Any, adapter_id: str):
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
                "timestamp_us": int(time.time() * 1_000_000),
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
    
    def get_alignment_statistics(self) -> Dict[str, Any]:
        return self._synchronizer.get_alignment_statistics()
    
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
    
    def get_spacetime_engine(self):
        return self._synchronizer.get_spacetime_engine()
    
    def get_geographic_baseline(self, baseline_type: str = "energy"):
        if self._synchronizer._geographic_baseline:
            return self._synchronizer._geographic_baseline
        
        spacetime_engine = self.get_spacetime_engine()
        return spacetime_engine.generate_geographic_baseline(baseline_type)
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "update_count": self._update_count,
            "last_update_time": self._last_update_time,
            "connected_adapters": len(self._adapters),
            "energy_statistics": self._synchronizer.get_energy_statistics(),
            "alignment_statistics": self._synchronizer.get_alignment_statistics(),
            "failure_prediction_stats": self._failure_predictor.get_prediction_statistics(),
            "price_stats": self._price_predictor.get_price_statistics(),
            "spacetime_causal_enabled": self.config.spacetime_latent_enabled,
            "geographic_baseline_enabled": self.config.geographic_baseline_enabled,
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
    'CausalConstraint',
    'SpacetimeLatentVars',
    'AlignedTimeSeries',
    'DynamicGeographicBaseline',
    'CausalTimestampReport',
    'EnergyConsumptionData',
    'EquipmentLoadData',
    'EquipmentStatusData',
    'IndustrialMetaverseConfig',
    'BaseMetaverseAdapter',
    'MockChangchunMetaverseAdapter',
    'SpacetimeLatentEncoder',
    'CausalTimestampAligner',
    'GeographicBaselineGenerator',
    'SpacetimeCausalInferenceEngine',
    'DataSynchronizer',
    'EquipmentFailurePredictor',
    'PricePeakPredictor',
    'IndustrialMetaverseManager',
    'HAS_INDUSTRIAL_METAVERSE',
    'HAS_SCIPY',
]