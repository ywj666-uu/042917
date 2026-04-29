"""
经济-环境-效能数据采集模块 (EEE Data Collection Module)
====================================================

本模块实现多维度数据采集，用于支持"全生命周期成本最优"的算力编排决策。

采集的数据维度包括：
1. **经济维度 (Economic)**: 实时电价、算力成本、运营成本
2. **环境维度 (Environmental)**: 碳排放因子、可再生能源占比
3. **合规性维度 (Compliance)**: 数据传输合规性权重、隐私保护等级
4. **效能维度 (Efficiency)**: 硬件性能、加速比预测

架构:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                    EEE 多目标数据采集系统                                │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐              │
    │  │  电价数据采集  │  │ 碳排放数据采集 │  │ 合规性数据采集 │              │
    │  │ (Economic)    │  │(Environmental)│  │ (Compliance)  │              │
    │  └───────┬───────┘  └───────┬───────┘  └───────┬───────┘              │
    │          │                  │                  │                        │
    │          └──────────────────┼──────────────────┘                        │
    │                             │                                           │
    │                             ▼                                           │
    │  ┌─────────────────────────────────────────────────────────────────┐   │
    │  │                    EEE 状态聚合器 (State Aggregator)            │   │
    │  │                                                                   │   │
    │  │  将多维度数据转换为强化学习状态空间:                              │   │
    │  │  • 经济特征: 电价、成本趋势                                       │   │
    │  │  • 环境特征: 碳排放因子、绿电占比                                 │   │
    │  │  • 合规特征: 数据敏感度、合规要求                                 │   │
    │  │  • 效能特征: 硬件状态、加速比预测                                 │   │
    │  └─────────────────────────────────────────────────────────────────┘   │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
"""

import logging
import time
import threading
from typing import (
    Any, Dict, List, Optional, Tuple, Union, Callable,
    Protocol, runtime_checkable
)
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
from collections import deque
import numpy as np
from datetime import datetime, timedelta
import json


class EEEDataProviderType(Enum):
    MOCK = "mock"
    API = "api"
    FILE = "file"
    DATABASE = "database"


class ComplianceLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EnergySource(Enum):
    COAL = "coal"
    GAS = "gas"
    NUCLEAR = "nuclear"
    HYDRO = "hydro"
    WIND = "wind"
    SOLAR = "solar"
    OTHER = "other"


@dataclass
class ElectricityPriceData:
    timestamp: float = field(default_factory=time.time)
    
    price_per_kwh: float = 0.5
    price_per_kwh_std: float = 0.05
    
    peak_price_multiplier: float = 2.0
    is_peak_hour: bool = False
    
    forecast_1h: float = 0.5
    forecast_24h: float = 0.48
    
    grid_region: str = "changchun"
    
    def to_feature_vector(self) -> np.ndarray:
        hour = datetime.fromtimestamp(self.timestamp).hour
        is_peak = 1.0 if (8 <= hour < 22) else 0.0
        
        features = np.array([
            self.price_per_kwh / 2.0,
            self.price_per_kwh_std / 0.2,
            self.peak_price_multiplier / 3.0,
            is_peak,
            self.forecast_1h / 2.0,
            self.forecast_24h / 2.0,
        ], dtype=np.float32)
        
        return features


@dataclass
class CarbonEmissionData:
    timestamp: float = field(default_factory=time.time)
    
    carbon_intensity_g_per_kwh: float = 500.0
    
    energy_source_mix: Dict[EnergySource, float] = field(default_factory=lambda: {
        EnergySource.COAL: 0.4,
        EnergySource.GAS: 0.2,
        EnergySource.NUCLEAR: 0.1,
        EnergySource.HYDRO: 0.15,
        EnergySource.WIND: 0.08,
        EnergySource.SOLAR: 0.05,
        EnergySource.OTHER: 0.02,
    })
    
    renewable_energy_ratio: float = 0.28
    
    carbon_tax_per_ton: float = 50.0
    
    region: str = "changchun"
    
    def get_estimated_carbon_cost(self, energy_kwh: float) -> float:
        ton_co2 = (self.carbon_intensity_g_per_kwh * energy_kwh) / 1_000_000.0
        return ton_co2 * self.carbon_tax_per_ton
    
    def to_feature_vector(self) -> np.ndarray:
        total_renewable = sum(
            self.energy_source_mix.get(source, 0.0)
            for source in [EnergySource.HYDRO, EnergySource.WIND, EnergySource.SOLAR]
        )
        
        features = np.array([
            self.carbon_intensity_g_per_kwh / 1000.0,
            self.renewable_energy_ratio,
            total_renewable,
            self.carbon_tax_per_ton / 100.0,
        ], dtype=np.float32)
        
        return features


@dataclass
class ComplianceData:
    timestamp: float = field(default_factory=time.time)
    
    data_sensitivity_level: ComplianceLevel = ComplianceLevel.MEDIUM
    compliance_requirement_level: ComplianceLevel = ComplianceLevel.HIGH
    
    cross_border_transfer_allowed: bool = False
    data_residency_required: bool = True
    
    privacy_impact_score: float = 0.5
    
    regulatory_constraints: List[str] = field(default_factory=lambda: [
        "data_localization",
        "encryption_required",
    ])
    
    estimated_compliance_cost_factor: float = 1.0
    
    def to_feature_vector(self) -> np.ndarray:
        level_map = {
            ComplianceLevel.LOW: 0.25,
            ComplianceLevel.MEDIUM: 0.5,
            ComplianceLevel.HIGH: 0.75,
            ComplianceLevel.CRITICAL: 1.0,
        }
        
        features = np.array([
            level_map.get(self.data_sensitivity_level, 0.5),
            level_map.get(self.compliance_requirement_level, 0.5),
            1.0 if self.cross_border_transfer_allowed else 0.0,
            1.0 if self.data_residency_required else 0.0,
            self.privacy_impact_score,
            self.estimated_compliance_cost_factor / 3.0,
        ], dtype=np.float32)
        
        return features


@dataclass
class EEEState:
    timestamp: float = field(default_factory=time.time)
    
    electricity: Optional[ElectricityPriceData] = None
    carbon: Optional[CarbonEmissionData] = None
    compliance: Optional[ComplianceData] = None
    
    hardware_state: Optional[Dict[str, Any]] = None
    problem_features: Optional[Dict[str, Any]] = None
    
    def to_state_vector(self, include_hardware: bool = True, include_problem: bool = True) -> np.ndarray:
        features = []
        
        if self.electricity:
            features.append(self.electricity.to_feature_vector())
        else:
            features.append(np.zeros(6, dtype=np.float32))
        
        if self.carbon:
            features.append(self.carbon.to_feature_vector())
        else:
            features.append(np.zeros(4, dtype=np.float32))
        
        if self.compliance:
            features.append(self.compliance.to_feature_vector())
        else:
            features.append(np.zeros(6, dtype=np.float32))
        
        if include_hardware and self.hardware_state:
            hw_features = np.array([
                self.hardware_state.get('t1_time', 100.0) / 1000.0,
                self.hardware_state.get('t2_time', 50.0) / 1000.0,
                self.hardware_state.get('gate_fidelity_1q', 0.999),
                self.hardware_state.get('gate_fidelity_2q', 0.99),
                self.hardware_state.get('cq_communication_latency_ms', 10.0) / 1000.0,
                self.hardware_state.get('queue_length', 0) / 100.0,
                self.hardware_state.get('energy_consumption_w', 0.0) / 1000.0,
            ], dtype=np.float32)
            features.append(hw_features)
        else:
            features.append(np.zeros(7, dtype=np.float32))
        
        if include_problem and self.problem_features:
            prob_features = np.array([
                np.log1p(self.problem_features.get('num_variables', 0)) / 10.0,
                self.problem_features.get('num_objectives', 1) / 10.0,
                self.problem_features.get('num_constraints', 0) / 10.0,
                self.problem_features.get('problem_complexity', 0.5),
            ], dtype=np.float32)
            features.append(prob_features)
        else:
            features.append(np.zeros(4, dtype=np.float32))
        
        return np.concatenate(features)
    
    def calculate_total_cost(
        self,
        runtime_seconds: float,
        power_watts: float = 200.0,
        data_transfer_gb: float = 0.1,
    ) -> Dict[str, float]:
        total_cost = 0.0
        breakdown = {}
        
        energy_kwh = (power_watts * runtime_seconds) / (1000.0 * 3600.0)
        
        if self.electricity:
            electricity_cost = energy_kwh * self.electricity.price_per_kwh
            breakdown['electricity_cost'] = electricity_cost
            total_cost += electricity_cost
        
        if self.carbon:
            carbon_cost = self.carbon.get_estimated_carbon_cost(energy_kwh)
            breakdown['carbon_cost'] = carbon_cost
            total_cost += carbon_cost
        
        if self.compliance:
            compliance_cost = (
                total_cost * self.compliance.estimated_compliance_cost_factor
                if self.compliance.estimated_compliance_cost_factor > 1.0
                else 0.0
            )
            breakdown['compliance_cost'] = compliance_cost
            total_cost += compliance_cost
        
        breakdown['total_cost'] = total_cost
        breakdown['energy_consumption_kwh'] = energy_kwh
        
        return breakdown


class EEEDataProvider(ABC):
    @abstractmethod
    def get_electricity_price(self) -> ElectricityPriceData:
        pass
    
    @abstractmethod
    def get_carbon_emission(self) -> CarbonEmissionData:
        pass
    
    @abstractmethod
    def get_compliance_data(self) -> ComplianceData:
        pass
    
    def get_eee_state(self) -> EEEState:
        return EEEState(
            timestamp=time.time(),
            electricity=self.get_electricity_price(),
            carbon=self.get_carbon_emission(),
            compliance=self.get_compliance_data(),
        )


class MockEEEDataProvider(EEEDataProvider):
    def __init__(
        self,
        region: str = "changchun",
        logger: Optional[logging.Logger] = None,
    ):
        self.region = region
        self.logger = logger or logging.getLogger(f"EEE.MockProvider.{region}")
        
        self._base_price = 0.45
        self._base_carbon_intensity = 480.0
        self._current_hour = datetime.now().hour
        
        self._renewable_ratio_base = {
            'winter': 0.15,
            'spring': 0.25,
            'summer': 0.35,
            'autumn': 0.30,
        }
        
        self._price_history: deque = deque(maxlen=1000)
        self._carbon_history: deque = deque(maxlen=1000)
        
        self._update_count = 0
    
    def _is_peak_hour(self, hour: int) -> bool:
        return 8 <= hour < 12 or 18 <= hour < 22
    
    def _get_season(self) -> str:
        month = datetime.now().month
        if month in [12, 1, 2]:
            return 'winter'
        elif month in [3, 4, 5]:
            return 'spring'
        elif month in [6, 7, 8]:
            return 'summer'
        else:
            return 'autumn'
    
    def get_electricity_price(self) -> ElectricityPriceData:
        now = datetime.now()
        hour = now.hour
        is_peak = self._is_peak_hour(hour)
        
        price_noise = np.random.normal(0, 0.02)
        base_price = self._base_price + price_noise
        
        peak_multiplier = 2.0 if is_peak else 1.0
        current_price = base_price * peak_multiplier
        
        forecast_1h = base_price * (2.0 if self._is_peak_hour((hour + 1) % 24) else 1.0)
        forecast_24h = base_price
        
        price_data = ElectricityPriceData(
            timestamp=time.time(),
            price_per_kwh=current_price,
            price_per_kwh_std=0.03 + 0.02 * np.random.random(),
            peak_price_multiplier=peak_multiplier,
            is_peak_hour=is_peak,
            forecast_1h=forecast_1h,
            forecast_24h=forecast_24h,
            grid_region=self.region,
        )
        
        self._price_history.append(price_data)
        self._update_count += 1
        
        return price_data
    
    def get_carbon_emission(self) -> CarbonEmissionData:
        season = self._get_season()
        hour = datetime.now().hour
        
        base_intensity = self._base_carbon_intensity
        
        diurnal_factor = 1.0 + 0.1 * np.sin(2 * np.pi * (hour - 6) / 24)
        
        renewable_base = self._renewable_ratio_base.get(season, 0.25)
        
        hour_factor = 1.0
        if 6 <= hour < 18:
            hour_factor = 1.2 + 0.3 * np.sin(np.pi * (hour - 6) / 12)
        else:
            hour_factor = 0.8
        
        current_renewable = renewable_base * hour_factor
        current_renewable = max(0.05, min(0.9, current_renewable))
        
        non_renewable_ratio = 1.0 - current_renewable
        
        coal_ratio = non_renewable_ratio * 0.6
        gas_ratio = non_renewable_ratio * 0.3
        nuclear_ratio = non_renewable_ratio * 0.1
        
        hydro_ratio = current_renewable * 0.5
        wind_ratio = current_renewable * 0.3
        solar_ratio = current_renewable * 0.15
        other_ratio = current_renewable * 0.05
        
        energy_mix = {
            EnergySource.COAL: coal_ratio,
            EnergySource.GAS: gas_ratio,
            EnergySource.NUCLEAR: nuclear_ratio,
            EnergySource.HYDRO: hydro_ratio,
            EnergySource.WIND: wind_ratio,
            EnergySource.SOLAR: solar_ratio,
            EnergySource.OTHER: other_ratio,
        }
        
        carbon_intensity = (
            coal_ratio * 820 +
            gas_ratio * 490 +
            nuclear_ratio * 12 +
            hydro_ratio * 24 +
            wind_ratio * 11 +
            solar_ratio * 41 +
            other_ratio * 200
        )
        
        carbon_data = CarbonEmissionData(
            timestamp=time.time(),
            carbon_intensity_g_per_kwh=carbon_intensity,
            energy_source_mix=energy_mix,
            renewable_energy_ratio=current_renewable,
            carbon_tax_per_ton=50.0 + np.random.normal(0, 2.0),
            region=self.region,
        )
        
        self._carbon_history.append(carbon_data)
        
        return carbon_data
    
    def get_compliance_data(self) -> ComplianceData:
        hour = datetime.now().hour
        weekday = datetime.now().weekday()
        
        sensitivity_map = {
            (0, 4): ComplianceLevel.MEDIUM,
            (5, 6): ComplianceLevel.LOW,
        }
        
        if 9 <= hour < 17 and 0 <= weekday <= 4:
            sensitivity = ComplianceLevel.HIGH
        elif 0 <= weekday <= 4:
            sensitivity = ComplianceLevel.MEDIUM
        else:
            sensitivity = ComplianceLevel.LOW
        
        privacy_score = {
            ComplianceLevel.LOW: 0.2,
            ComplianceLevel.MEDIUM: 0.5,
            ComplianceLevel.HIGH: 0.8,
            ComplianceLevel.CRITICAL: 0.95,
        }.get(sensitivity, 0.5)
        
        compliance_cost_factor = 1.0
        if sensitivity == ComplianceLevel.HIGH:
            compliance_cost_factor = 1.2
        elif sensitivity == ComplianceLevel.CRITICAL:
            compliance_cost_factor = 1.5
        
        return ComplianceData(
            timestamp=time.time(),
            data_sensitivity_level=sensitivity,
            compliance_requirement_level=ComplianceLevel.HIGH,
            cross_border_transfer_allowed=sensitivity in [ComplianceLevel.LOW, ComplianceLevel.MEDIUM],
            data_residency_required=sensitivity in [ComplianceLevel.HIGH, ComplianceLevel.CRITICAL],
            privacy_impact_score=privacy_score,
            regulatory_constraints=[
                "data_localization",
                "encryption_required",
                "audit_trail",
            ] if sensitivity >= ComplianceLevel.HIGH else [
                "encryption_required",
            ],
            estimated_compliance_cost_factor=compliance_cost_factor,
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'region': self.region,
            'update_count': self._update_count,
            'price_history_size': len(self._price_history),
            'carbon_history_size': len(self._carbon_history),
            'current_season': self._get_season(),
        }


class EEEDataManager:
    def __init__(
        self,
        provider_type: EEEDataProviderType = EEEDataProviderType.MOCK,
        region: str = "changchun",
        update_interval_ms: float = 5000.0,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger("EEE.DataManager")
        self._region = region
        self._update_interval_ms = update_interval_ms
        
        if provider_type == EEEDataProviderType.MOCK:
            self._provider = MockEEEDataProvider(region=region, logger=self.logger)
        else:
            self._provider = MockEEEDataProvider(region=region, logger=self.logger)
            self.logger.warning(f"Provider type {provider_type} not implemented, using MOCK")
        
        self._state_history: deque = deque(maxlen=10000)
        
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False
        self._update_lock = threading.Lock()
        
        self._current_state: Optional[EEEState] = None
        
        self._update()
    
    def _update(self):
        with self._update_lock:
            self._current_state = self._provider.get_eee_state()
            self._state_history.append(self._current_state)
    
    def start_monitoring(self):
        if self._running:
            return
        
        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
        )
        self._monitor_thread.start()
        self.logger.info(f"Started EEE data monitoring for region: {self._region}")
    
    def stop_monitoring(self):
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        self.logger.info("Stopped EEE data monitoring")
    
    def _monitor_loop(self):
        while self._running:
            try:
                self._update()
            except Exception as e:
                self.logger.error(f"EEE monitor error: {e}")
            
            time.sleep(self._update_interval_ms / 1000.0)
    
    def get_current_state(self) -> EEEState:
        with self._update_lock:
            if self._current_state is None:
                self._update()
            return self._current_state
    
    def get_state_history(self, n: int = 100) -> List[EEEState]:
        return list(self._state_history)[-n:]
    
    def calculate_cost_estimate(
        self,
        runtime_seconds: float,
        power_watts: float = 200.0,
        data_transfer_gb: float = 0.1,
    ) -> Dict[str, float]:
        state = self.get_current_state()
        return state.calculate_total_cost(
            runtime_seconds=runtime_seconds,
            power_watts=power_watts,
            data_transfer_gb=data_transfer_gb,
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'region': self._region,
            'update_interval_ms': self._update_interval_ms,
            'is_monitoring': self._running,
            'history_size': len(self._state_history),
            'provider_stats': self._provider.get_statistics() if hasattr(self._provider, 'get_statistics') else {},
        }


__all__ = [
    'EEEDataProviderType',
    'ComplianceLevel',
    'EnergySource',
    'ElectricityPriceData',
    'CarbonEmissionData',
    'ComplianceData',
    'EEEState',
    'EEEDataProvider',
    'MockEEEDataProvider',
    'EEEDataManager',
]
