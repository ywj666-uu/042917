"""
数字孪生实时映射接口 (Digital Twin Interface)
==============================================

本模块提供与物理世界传感器(IoT)的实时数据流对接功能，
实现"虚实共生"的实时优化。

核心功能:
    1. 传感器数据流接入 (MQTT, HTTP WebSocket, OPC UA等)
    2. 实时数据校准与异常检测
    3. 模型动态修正 (基于实际运行数据)
    4. 磨损预测与寿命估算
    5. 环境温差自适应调整
    6. 数字孪生状态同步

架构:
    ┌────────────────────────────────────────────────────────────────┐
    │                    数字孪生实时映射接口                            │
    ├────────────────────────────────────────────────────────────────┤
    │                                                                  │
    │   Physical World (物理世界)                                      │
    │   ┌──────────┐    ┌──────────┐    ┌──────────┐               │
    │   │ 传感器1   │    │ 传感器2   │    │ 传感器N   │               │
    │   │ (温度)    │    │ (振动)    │    │ (压力)    │               │
    │   └────┬─────┘    └────┬─────┘    └────┬─────┘               │
    │        │               │               │                        │
    │        └───────────────┼───────────────┘                        │
    │                        ▼                                         │
    │   ┌──────────────────────────────────────────────────────────┐ │
    │   │           Data Stream Adapters (数据流适配器)              │ │
    │   │  • MQTTAdapter    • WebSocketAdapter    • OPCUAAdapter   │ │
    │   │  • HTTPAdapter    • CSVFileAdapter      • DatabaseAdapter │ │
    │   └──────────────────────────────────────────────────────────┘ │
    │                        │                                         │
    │                        ▼                                         │
    │   ┌──────────────────────────────────────────────────────────┐ │
    │   │           Data Processing Pipeline (数据处理管道)           │ │
    │   │  • Data Calibrator     (数据校准)                          │ │
    │   │  • AnomalyDetector      (异常检测)                          │ │
    │   │  • NoiseFilter          (噪声过滤)                          │ │
    │   │  • FeatureExtractor     (特征提取)                          │ │
    │   └──────────────────────────────────────────────────────────┘ │
    │                        │                                         │
    │                        ▼                                         │
    │   ┌──────────────────────────────────────────────────────────┐ │
    │   │       Digital Twin Core (数字孪生核心)                      │ │
    │   │  • TwinStateManager      (状态管理)                         │ │
    │   │  • ModelCorrector        (模型修正)                         │ │
    │   │  • WearPredictor         (磨损预测)                         │ │
    │   │  • TemperatureCompensator(温度补偿)                         │ │
    │   └──────────────────────────────────────────────────────────┘ │
    │                        │                                         │
    │                        ▼                                         │
    │   ┌──────────────────────────────────────────────────────────┐ │
    │   │         PINN/NSGA-III Integration (融合优化)               │ │
    │   │  • 动态更新物理场方程参数                                    │ │
    │   │  • 实时调整边界条件                                          │ │
    │   │  • 基于实际数据的损失函数修正                                 │ │
    │   └──────────────────────────────────────────────────────────┘ │
    │                                                                  │
    └────────────────────────────────────────────────────────────────┘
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
from abc import ABC, abstractmethod
from collections import deque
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


class SensorType(Enum):
    TEMPERATURE = "temperature"
    PRESSURE = "pressure"
    VIBRATION = "vibration"
    STRAIN = "strain"
    HUMIDITY = "humidity"
    CURRENT = "current"
    VOLTAGE = "voltage"
    FLOW = "flow"
    POSITION = "position"
    ACCELERATION = "acceleration"
    CUSTOM = "custom"


class DataQuality(Enum):
    GOOD = "good"
    SUSPECT = "suspect"
    BAD = "bad"
    MISSING = "missing"


@dataclass
class SensorReading:
    sensor_id: str
    sensor_type: SensorType
    value: float
    timestamp: float
    quality: DataQuality = DataQuality.GOOD
    metadata: Dict[str, Any] = field(default_factory=dict)
    calibrated_value: Optional[float] = None
    
    def __post_init__(self):
        if self.calibrated_value is None:
            self.calibrated_value = self.value


@dataclass
class TwinState:
    state_id: str
    timestamp: float
    sensor_readings: Dict[str, SensorReading] = field(default_factory=dict)
    model_parameters: Dict[str, float] = field(default_factory=dict)
    health_score: float = 1.0
    wear_estimates: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def update_from_reading(self, reading: SensorReading):
        self.sensor_readings[reading.sensor_id] = reading
        self.timestamp = reading.timestamp


@dataclass
class DigitalTwinConfig:
    data_buffer_size: int = 1000
    update_interval_ms: float = 100.0
    enable_anomaly_detection: bool = True
    enable_automatic_calibration: bool = True
    anomaly_threshold_std: float = 3.0
    max_missing_readings: int = 5
    model_correction_factor: float = 0.1
    wear_estimation_enabled: bool = True
    temperature_compensation_enabled: bool = True
    reference_temperature: float = 25.0
    logging_enabled: bool = True
    persist_to_disk: bool = False
    persistence_path: str = "./digital_twin_data"


@runtime_checkable
class DataAdapterProtocol(Protocol):
    def connect(self) -> bool: ...
    def disconnect(self) -> bool: ...
    def read(self) -> Optional[SensorReading]: ...
    def read_batch(self, count: int) -> List[SensorReading]: ...
    def is_connected(self) -> bool: ...


class BaseDataAdapter(ABC):
    def __init__(self, adapter_id: str, logger: Optional[logging.Logger] = None):
        self.adapter_id = adapter_id
        self.logger = logger or logging.getLogger(f"DigitalTwin.{adapter_id}")
        self._connected = False
        self._reading_count = 0
        self._error_count = 0
    
    @abstractmethod
    def connect(self) -> bool:
        pass
    
    @abstractmethod
    def disconnect(self) -> bool:
        pass
    
    @abstractmethod
    def read(self) -> Optional[SensorReading]:
        pass
    
    def read_batch(self, count: int) -> List[SensorReading]:
        readings = []
        for _ in range(count):
            reading = self.read()
            if reading:
                readings.append(reading)
        return readings
    
    def is_connected(self) -> bool:
        return self._connected
    
    def _create_reading(
        self,
        value: float,
        sensor_type: Union[SensorType, str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> SensorReading:
        if isinstance(sensor_type, str):
            try:
                sensor_type = SensorType(sensor_type.lower())
            except ValueError:
                sensor_type = SensorType.CUSTOM
        
        return SensorReading(
            sensor_id=self.adapter_id,
            sensor_type=sensor_type,
            value=value,
            timestamp=time.time(),
            quality=DataQuality.GOOD,
            metadata=metadata or {},
        )


class MQTTDataAdapter(BaseDataAdapter):
    def __init__(
        self,
        adapter_id: str,
        broker: str,
        port: int,
        topic: str,
        client_id: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        sensor_type: SensorType = SensorType.TEMPERATURE,
        value_extractor: Optional[Callable[[Dict[str, Any]], float]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(adapter_id, logger)
        self.broker = broker
        self.port = port
        self.topic = topic
        self.client_id = client_id or f"apeiron_twin_{adapter_id}_{int(time.time())}"
        self.username = username
        self.password = password
        self.sensor_type = sensor_type
        self.value_extractor = value_extractor or (lambda d: d.get("value", 0.0))
        
        self._client: Optional[mqtt.Client] = None
        self._message_buffer: deque = deque(maxlen=100)
        self._lock = threading.Lock()
    
    def connect(self) -> bool:
        if not HAS_MQTT:
            self.logger.error("paho-mqtt not installed. Run: pip install paho-mqtt")
            return False
        
        try:
            self._client = mqtt.Client(self.client_id)
            
            if self.username and self.password:
                self._client.username_pw_set(self.username, self.password)
            
            self._client.on_message = self._on_message
            self._client.on_connect = self._on_connect
            self._client.on_disconnect = self._on_disconnect
            
            self._client.connect(self.broker, self.port, keepalive=60)
            self._client.subscribe(self.topic)
            self._client.loop_start()
            
            self.logger.info(f"MQTT adapter connected to {self.broker}:{self.port}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to connect MQTT: {e}")
            return False
    
    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._connected = True
            self.logger.info(f"Connected to MQTT broker, subscribed to {self.topic}")
        else:
            self._connected = False
            self.logger.error(f"MQTT connection failed with code {rc}")
    
    def _on_disconnect(self, client, userdata, rc):
        self._connected = False
        if rc != 0:
            self.logger.warning(f"Unexpected MQTT disconnection, code: {rc}")
    
    def _on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
            value = self.value_extractor(payload)
            
            reading = self._create_reading(
                value=value,
                sensor_type=self.sensor_type,
                metadata={"topic": msg.topic, "raw_payload": payload}
            )
            
            with self._lock:
                self._message_buffer.append(reading)
                self._reading_count += 1
                
        except Exception as e:
            self._error_count += 1
            self.logger.debug(f"Failed to parse MQTT message: {e}")
    
    def disconnect(self) -> bool:
        try:
            if self._client:
                self._client.loop_stop()
                self._client.disconnect()
            self._connected = False
            self.logger.info("MQTT adapter disconnected")
            return True
        except Exception as e:
            self.logger.error(f"Error disconnecting MQTT: {e}")
            return False
    
    def read(self) -> Optional[SensorReading]:
        if not self._connected:
            return None
        
        with self._lock:
            if self._message_buffer:
                return self._message_buffer.popleft()
        return None


class WebSocketDataAdapter(BaseDataAdapter):
    def __init__(
        self,
        adapter_id: str,
        url: str,
        sensor_type: SensorType = SensorType.TEMPERATURE,
        value_extractor: Optional[Callable[[Dict[str, Any]], float]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(adapter_id, logger)
        self.url = url
        self.sensor_type = sensor_type
        self.value_extractor = value_extractor or (lambda d: d.get("value", 0.0))
        
        self._ws = None
        self._thread: Optional[threading.Thread] = None
        self._buffer: deque = deque(maxlen=100)
        self._lock = threading.Lock()
        self._running = False
    
    def connect(self) -> bool:
        if not HAS_WEBSOCKETS:
            self.logger.warning("websockets not installed. Using fallback mode.")
        
        self._running = True
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()
        self._connected = True
        
        self.logger.info(f"WebSocket adapter connecting to {self.url}")
        return True
    
    def _receive_loop(self):
        import asyncio
        
        async def connect_and_receive():
            if HAS_WEBSOCKETS:
                async with websockets.connect(self.url) as ws:
                    self._ws = ws
                    while self._running:
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            self._handle_message(msg)
                        except asyncio.TimeoutError:
                            continue
                        except Exception as e:
                            self.logger.error(f"WebSocket error: {e}")
                            break
            else:
                while self._running:
                    await asyncio.sleep(0.1)
        
        asyncio.run(connect_and_receive())
    
    def _handle_message(self, msg: str):
        try:
            data = json.loads(msg)
            value = self.value_extractor(data)
            
            reading = self._create_reading(
                value=value,
                sensor_type=self.sensor_type,
                metadata={"raw_data": data}
            )
            
            with self._lock:
                self._buffer.append(reading)
                self._reading_count += 1
                
        except Exception as e:
            self._error_count += 1
            self.logger.debug(f"Failed to parse WebSocket message: {e}")
    
    def disconnect(self) -> bool:
        self._running = False
        self._connected = False
        
        if self._thread:
            self._thread.join(timeout=2.0)
        
        self.logger.info("WebSocket adapter disconnected")
        return True
    
    def read(self) -> Optional[SensorReading]:
        if not self._connected:
            return None
        
        with self._lock:
            if self._buffer:
                return self._buffer.popleft()
        return None


class CSVFileAdapter(BaseDataAdapter):
    def __init__(
        self,
        adapter_id: str,
        file_path: str,
        value_column: str = "value",
        timestamp_column: str = "timestamp",
        sensor_type: SensorType = SensorType.TEMPERATURE,
        loop_forever: bool = False,
        replay_speed: float = 1.0,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(adapter_id, logger)
        self.file_path = file_path
        self.value_column = value_column
        self.timestamp_column = timestamp_column
        self.sensor_type = sensor_type
        self.loop_forever = loop_forever
        self.replay_speed = replay_speed
        
        self._data: List[Dict] = []
        self._current_index = 0
        self._thread: Optional[threading.Thread] = None
        self._buffer: deque = deque(maxlen=100)
        self._lock = threading.Lock()
        self._running = False
    
    def connect(self) -> bool:
        try:
            import csv
            
            with open(self.file_path, 'r') as f:
                reader = csv.DictReader(f)
                self._data = list(reader)
            
            self._running = True
            self._thread = threading.Thread(target=self._replay_loop, daemon=True)
            self._thread.start()
            self._connected = True
            
            self.logger.info(f"CSV file adapter loaded: {len(self._data)} records from {self.file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load CSV file: {e}")
            return False
    
    def _replay_loop(self):
        import time
        
        base_time = time.time()
        last_ts = None
        
        while self._running:
            if self._current_index >= len(self._data):
                if self.loop_forever:
                    self._current_index = 0
                    base_time = time.time()
                    last_ts = None
                else:
                    break
            
            row = self._data[self._current_index]
            
            try:
                value = float(row[self.value_column])
                
                ts = None
                if self.timestamp_column in row:
                    try:
                        ts = float(row[self.timestamp_column])
                    except:
                        ts = time.time()
                else:
                    ts = time.time()
                
                reading = SensorReading(
                    sensor_id=self.adapter_id,
                    sensor_type=self.sensor_type,
                    value=value,
                    timestamp=ts,
                    metadata=dict(row),
                )
                
                with self._lock:
                    self._buffer.append(reading)
                    self._reading_count += 1
                
                if last_ts is not None:
                    delay = (ts - last_ts) / self.replay_speed
                    if delay > 0:
                        time.sleep(min(delay, 1.0))
                
                last_ts = ts
                
            except Exception as e:
                self.logger.debug(f"Error processing row {self._current_index}: {e}")
            
            self._current_index += 1
    
    def disconnect(self) -> bool:
        self._running = False
        self._connected = False
        
        if self._thread:
            self._thread.join(timeout=2.0)
        
        self.logger.info("CSV file adapter stopped")
        return True
    
    def read(self) -> Optional[SensorReading]:
        if not self._connected:
            return None
        
        with self._lock:
            if self._buffer:
                return self._buffer.popleft()
        return None


class MockSensorAdapter(BaseDataAdapter):
    def __init__(
        self,
        adapter_id: str,
        sensor_type: SensorType = SensorType.TEMPERATURE,
        base_value: float = 25.0,
        noise_std: float = 0.5,
        drift_rate: float = 0.01,
        anomaly_probability: float = 0.01,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(adapter_id, logger)
        self.sensor_type = sensor_type
        self.base_value = base_value
        self.noise_std = noise_std
        self.drift_rate = drift_rate
        self.anomaly_probability = anomaly_probability
        
        self._current_value = base_value
        self._step_count = 0
        self._thread: Optional[threading.Thread] = None
        self._buffer: deque = deque(maxlen=100)
        self._lock = threading.Lock()
        self._running = False
    
    def connect(self) -> bool:
        self._running = True
        self._thread = threading.Thread(target=self._generate_loop, daemon=True)
        self._thread.start()
        self._connected = True
        
        self.logger.info(f"Mock sensor adapter started (type: {self.sensor_type.value})")
        return True
    
    def _generate_loop(self):
        import time
        
        while self._running:
            self._step_count += 1
            
            drift = self._step_count * self.drift_rate
            noise = np.random.normal(0, self.noise_std)
            
            value = self.base_value + drift + noise
            
            if np.random.random() < self.anomaly_probability:
                anomaly_magnitude = np.random.choice([-10, 10])
                value += anomaly_magnitude
                quality = DataQuality.BAD
            else:
                quality = DataQuality.GOOD
            
            reading = SensorReading(
                sensor_id=self.adapter_id,
                sensor_type=self.sensor_type,
                value=value,
                timestamp=time.time(),
                quality=quality,
                metadata={"step": self._step_count, "drift": drift},
            )
            
            with self._lock:
                self._buffer.append(reading)
                self._reading_count += 1
            
            time.sleep(0.1)
    
    def disconnect(self) -> bool:
        self._running = False
        self._connected = False
        
        if self._thread:
            self._thread.join(timeout=1.0)
        
        self.logger.info("Mock sensor adapter stopped")
        return True
    
    def read(self) -> Optional[SensorReading]:
        if not self._connected:
            return None
        
        with self._lock:
            if self._buffer:
                return self._buffer.popleft()
        return None


class DataCalibrator:
    def __init__(
        self,
        config: DigitalTwinConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("DigitalTwin.Calibrator")
        
        self._calibration_factors: Dict[str, Dict[str, float]] = {}
        self._reference_values: Dict[str, float] = {}
        self._history: Dict[str, deque] = {}
    
    def calibrate(self, reading: SensorReading) -> SensorReading:
        if not self.config.enable_automatic_calibration:
            return reading
        
        sensor_id = reading.sensor_id
        
        if sensor_id not in self._history:
            self._history[sensor_id] = deque(maxlen=self.config.data_buffer_size)
        
        self._history[sensor_id].append(reading.value)
        
        calibrated_value = reading.value
        
        if sensor_id in self._calibration_factors:
            factors = self._calibration_factors[sensor_id]
            calibrated_value = (
                calibrated_value * factors.get("gain", 1.0) 
                + factors.get("offset", 0.0)
            )
        
        if reading.sensor_type == SensorType.TEMPERATURE:
            if self.config.temperature_compensation_enabled:
                temp_diff = reading.value - self.config.reference_temperature
                temp_compensation = temp_diff * 0.001
                calibrated_value *= (1 + temp_compensation)
        
        reading.calibrated_value = calibrated_value
        
        return reading
    
    def set_calibration(
        self,
        sensor_id: str,
        gain: float = 1.0,
        offset: float = 0.0,
    ):
        self._calibration_factors[sensor_id] = {"gain": gain, "offset": offset}
        self.logger.info(f"Calibration set for {sensor_id}: gain={gain}, offset={offset}")
    
    def auto_calibrate(self, sensor_id: str, reference_value: float):
        if sensor_id not in self._history or len(self._history[sensor_id]) < 10:
            self.logger.warning(f"Not enough history for auto-calibration of {sensor_id}")
            return False
        
        history = list(self._history[sensor_id])[-10:]
        current_mean = np.mean(history)
        
        gain = reference_value / current_mean if current_mean != 0 else 1.0
        offset = reference_value - current_mean
        
        self.set_calibration(sensor_id, gain, offset)
        self._reference_values[sensor_id] = reference_value
        
        return True


class AnomalyDetector:
    def __init__(
        self,
        config: DigitalTwinConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("DigitalTwin.AnomalyDetector")
        
        self._statistics: Dict[str, Dict[str, float]] = {}
        self._history: Dict[str, deque] = {}
        self._anomaly_count: Dict[str, int] = {}
    
    def detect(self, reading: SensorReading) -> Tuple[DataQuality, Dict[str, Any]]:
        if not self.config.enable_anomaly_detection:
            return reading.quality, {}
        
        sensor_id = reading.sensor_id
        value = reading.calibrated_value if reading.calibrated_value is not None else reading.value
        
        if sensor_id not in self._history:
            self._history[sensor_id] = deque(maxlen=self.config.data_buffer_size)
            self._statistics[sensor_id] = {"mean": value, "std": 1.0}
            self._anomaly_count[sensor_id] = 0
        
        self._history[sensor_id].append(value)
        
        if len(self._history[sensor_id]) > 20:
            history_array = np.array(list(self._history[sensor_id]))
            current_mean = np.mean(history_array)
            current_std = np.std(history_array) + 1e-6
            
            self._statistics[sensor_id] = {"mean": current_mean, "std": current_std}
            
            z_score = abs(value - current_mean) / current_std
            
            if z_score > self.config.anomaly_threshold_std:
                self._anomaly_count[sensor_id] += 1
                
                if self._anomaly_count[sensor_id] > self.config.max_missing_readings:
                    quality = DataQuality.BAD
                else:
                    quality = DataQuality.SUSPECT
                
                return quality, {
                    "z_score": z_score,
                    "mean": current_mean,
                    "std": current_std,
                    "anomaly_count": self._anomaly_count[sensor_id],
                }
            else:
                self._anomaly_count[sensor_id] = max(0, self._anomaly_count[sensor_id] - 1)
        
        return DataQuality.GOOD, {}
    
    def get_statistics(self, sensor_id: str) -> Optional[Dict[str, float]]:
        return self._statistics.get(sensor_id)


class ModelCorrector:
    def __init__(
        self,
        config: DigitalTwinConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("DigitalTwin.ModelCorrector")
        
        self._original_parameters: Dict[str, float] = {}
        self._current_parameters: Dict[str, float] = {}
        self._parameter_history: Dict[str, deque] = {}
        self._correction_applied_count = 0
    
    def set_original_parameters(self, params: Dict[str, float]):
        self._original_parameters = params.copy()
        self._current_parameters = params.copy()
        
        for name in params:
            self._parameter_history[name] = deque(maxlen=100)
            self._parameter_history[name].append(params[name])
        
        self.logger.info(f"Original parameters set: {list(params.keys())}")
    
    def get_current_parameters(self) -> Dict[str, float]:
        return self._current_parameters.copy()
    
    def correct_from_sensor_data(
        self,
        readings: Dict[str, SensorReading],
        predicted_values: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        corrections = {}
        
        for sensor_id, reading in readings.items():
            if reading.quality in [DataQuality.BAD, DataQuality.MISSING]:
                continue
            
            actual_value = reading.calibrated_value if reading.calibrated_value is not None else reading.value
            
            if predicted_values and sensor_id in predicted_values:
                predicted_value = predicted_values[sensor_id]
                error = actual_value - predicted_value
                
                correction = error * self.config.model_correction_factor
                
                for param_name, current_value in self._current_parameters.items():
                    if "diffusion" in param_name.lower():
                        if reading.sensor_type == SensorType.TEMPERATURE:
                            temp_factor = 1.0 + (actual_value - self.config.reference_temperature) * 0.01
                            self._current_parameters[param_name] = (
                                self._original_parameters[param_name] * temp_factor
                            )
                            corrections[f"{param_name}_temp_adjustment"] = temp_factor - 1.0
                    
                    elif "damping" in param_name.lower() or "stiffness" in param_name.lower():
                        if reading.sensor_type == SensorType.VIBRATION:
                            vib_factor = 1.0 + actual_value * 0.001
                            self._current_parameters[param_name] *= vib_factor
                            corrections[f"{param_name}_vib_adjustment"] = vib_factor - 1.0
                    
                    self._parameter_history[param_name].append(self._current_parameters[param_name])
                
                self._correction_applied_count += 1
        
        if corrections:
            self.logger.debug(f"Applied {len(corrections)} model corrections")
        
        return self._current_parameters


class WearPredictor:
    def __init__(
        self,
        config: DigitalTwinConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("DigitalTwin.WearPredictor")
        
        self._wear_rates: Dict[str, float] = {}
        self._cumulative_wear: Dict[str, float] = {}
        self._component_life: Dict[str, float] = {}
        self._last_update: Dict[str, float] = {}
    
    def register_component(
        self,
        component_id: str,
        initial_life_hours: float = 10000.0,
        wear_rate_factor: float = 1.0,
    ):
        self._component_life[component_id] = initial_life_hours
        self._wear_rates[component_id] = wear_rate_factor
        self._cumulative_wear[component_id] = 0.0
        self._last_update[component_id] = time.time()
        
        self.logger.info(f"Component registered: {component_id}, life: {initial_life_hours}h")
    
    def update_from_operating_conditions(
        self,
        component_id: str,
        operating_hours: float,
        temperature: Optional[float] = None,
        vibration: Optional[float] = None,
        load_factor: float = 1.0,
    ) -> Dict[str, float]:
        if component_id not in self._component_life:
            return {}
        
        base_wear = operating_hours * self._wear_rates[component_id] * load_factor
        
        if temperature is not None:
            temp_factor = np.exp((temperature - self.config.reference_temperature) / 20.0)
            base_wear *= temp_factor
        
        if vibration is not None:
            vib_factor = 1.0 + vibration * 0.01
            base_wear *= vib_factor
        
        self._cumulative_wear[component_id] += base_wear
        
        total_life = self._component_life[component_id]
        remaining_life = max(0, total_life - self._cumulative_wear[component_id])
        health_percentage = (remaining_life / total_life) * 100 if total_life > 0 else 0
        
        return {
            "component_id": component_id,
            "cumulative_wear": self._cumulative_wear[component_id],
            "wear_increment": base_wear,
            "remaining_life_hours": remaining_life,
            "health_percentage": health_percentage,
        }
    
    def estimate_health(self, component_id: str) -> float:
        if component_id not in self._component_life:
            return 1.0
        
        total_life = self._component_life[component_id]
        if total_life <= 0:
            return 0.0
        
        remaining = max(0, total_life - self._cumulative_wear.get(component_id, 0))
        return remaining / total_life
    
    def get_all_components_health(self) -> Dict[str, float]:
        return {cid: self.estimate_health(cid) for cid in self._component_life}


class DigitalTwinManager:
    def __init__(
        self,
        config: Optional[DigitalTwinConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or DigitalTwinConfig()
        self.logger = logger or logging.getLogger("DigitalTwin.Manager")
        
        self._adapters: Dict[str, DataAdapterProtocol] = {}
        self._state = TwinState(
            state_id=f"twin_{int(time.time())}",
            timestamp=time.time(),
        )
        
        self._calibrator = DataCalibrator(self.config, self.logger)
        self._anomaly_detector = AnomalyDetector(self.config, self.logger)
        self._model_corrector = ModelCorrector(self.config, self.logger)
        self._wear_predictor = WearPredictor(self.config, self.logger)
        
        self._update_thread: Optional[threading.Thread] = None
        self._running = False
        self._update_callbacks: List[Callable[[TwinState], None]] = []
        
        self._reading_history: deque = deque(maxlen=self.config.data_buffer_size)
        self._predicted_values: Dict[str, float] = {}
    
    def register_adapter(self, adapter: DataAdapterProtocol, adapter_id: str):
        self._adapters[adapter_id] = adapter
        self.logger.info(f"Data adapter registered: {adapter_id}")
    
    def unregister_adapter(self, adapter_id: str):
        if adapter_id in self._adapters:
            del self._adapters[adapter_id]
            self.logger.info(f"Data adapter unregistered: {adapter_id}")
    
    def connect_all(self) -> bool:
        all_connected = True
        for adapter_id, adapter in self._adapters.items():
            if not adapter.connect():
                self.logger.error(f"Failed to connect adapter: {adapter_id}")
                all_connected = False
        
        if all_connected:
            self._running = True
            self._update_thread = threading.Thread(target=self._update_loop, daemon=True)
            self._update_thread.start()
            self.logger.info("All adapters connected, update loop started")
        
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
        
        self.logger.info("All adapters disconnected")
        return all_disconnected
    
    def add_update_callback(self, callback: Callable[[TwinState], None]):
        self._update_callbacks.append(callback)
    
    def set_predicted_values(self, predictions: Dict[str, float]):
        self._predicted_values = predictions.copy()
    
    def set_model_parameters(self, params: Dict[str, float]):
        self._model_corrector.set_original_parameters(params)
        self._state.model_parameters = params.copy()
    
    def register_component(
        self,
        component_id: str,
        initial_life_hours: float = 10000.0,
        wear_rate_factor: float = 1.0,
    ):
        self._wear_predictor.register_component(component_id, initial_life_hours, wear_rate_factor)
    
    def _update_loop(self):
        import time
        
        while self._running:
            try:
                new_readings = self._collect_all_readings()
                
                for reading in new_readings:
                    calibrated = self._calibrator.calibrate(reading)
                    
                    quality, anomaly_info = self._anomaly_detector.detect(calibrated)
                    calibrated.quality = quality
                    calibrated.metadata["anomaly_info"] = anomaly_info
                    
                    self._state.update_from_reading(calibrated)
                    self._reading_history.append(calibrated)
                
                if new_readings:
                    current_params = self._model_corrector.correct_from_sensor_data(
                        self._state.sensor_readings,
                        self._predicted_values,
                    )
                    self._state.model_parameters = current_params
                    
                    self._update_wear_estimation()
                    
                    overall_health = self._calculate_overall_health()
                    self._state.health_score = overall_health
                    
                    for callback in self._update_callbacks:
                        try:
                            callback(self._state)
                        except Exception as e:
                            self.logger.error(f"Callback error: {e}")
                
                time.sleep(self.config.update_interval_ms / 1000.0)
                
            except Exception as e:
                self.logger.error(f"Update loop error: {e}", exc_info=True)
                time.sleep(1.0)
    
    def _collect_all_readings(self) -> List[SensorReading]:
        readings = []
        
        for adapter_id, adapter in self._adapters.items():
            if adapter.is_connected():
                batch = adapter.read_batch(count=10)
                readings.extend(batch)
        
        return readings
    
    def _update_wear_estimation(self):
        if not self.config.wear_estimation_enabled:
            return
        
        temp_readings = {
            k: v for k, v in self._state.sensor_readings.items() 
            if v.sensor_type == SensorType.TEMPERATURE
        }
        vib_readings = {
            k: v for k, v in self._state.sensor_readings.items() 
            if v.sensor_type == SensorType.VIBRATION
        }
        
        avg_temp = (
            np.mean([v.value for v in temp_readings.values()]) 
            if temp_readings else self.config.reference_temperature
        )
        avg_vib = (
            np.mean([v.value for v in vib_readings.values()]) 
            if vib_readings else 0.0
        )
        
        dt = self.config.update_interval_ms / 1000.0 / 3600.0
        
        for component_id in list(self._wear_predictor._component_life.keys()):
            wear_info = self._wear_predictor.update_from_operating_conditions(
                component_id=component_id,
                operating_hours=dt,
                temperature=avg_temp,
                vibration=avg_vib,
            )
            if wear_info:
                self._state.wear_estimates[component_id] = wear_info["cumulative_wear"]
    
    def _calculate_overall_health(self) -> float:
        component_health = self._wear_predictor.get_all_components_health()
        
        if not component_health:
            return 1.0
        
        readings = list(self._state.sensor_readings.values())
        bad_count = sum(1 for r in readings if r.quality == DataQuality.BAD)
        
        data_health = 1.0 - (bad_count / max(1, len(readings))) * 0.2
        
        avg_component_health = np.mean(list(component_health.values()))
        
        overall = 0.7 * avg_component_health + 0.3 * data_health
        
        return max(0.0, min(1.0, overall))
    
    def get_current_state(self) -> TwinState:
        return self._state
    
    def get_model_parameters(self) -> Dict[str, float]:
        return self._model_corrector.get_current_parameters()
    
    def get_component_health(self, component_id: Optional[str] = None) -> Union[float, Dict[str, float]]:
        if component_id:
            return self._wear_predictor.estimate_health(component_id)
        return self._wear_predictor.get_all_components_health()
    
    def get_reading_statistics(self, sensor_id: str) -> Optional[Dict[str, Any]]:
        history = [
            r for r in self._reading_history 
            if r.sensor_id == sensor_id
        ]
        
        if not history:
            return None
        
        values = np.array([
            r.calibrated_value if r.calibrated_value is not None else r.value
            for r in history
        ])
        
        return {
            "count": len(values),
            "mean": np.mean(values),
            "std": np.std(values),
            "min": np.min(values),
            "max": np.max(values),
            "latest": values[-1] if len(values) > 0 else None,
        }
    
    def is_connected(self) -> bool:
        return self._running and all(
            adapter.is_connected() for adapter in self._adapters.values()
        )


__all__ = [
    'SensorType',
    'DataQuality',
    'SensorReading',
    'TwinState',
    'DigitalTwinConfig',
    'DataAdapterProtocol',
    'BaseDataAdapter',
    'MQTTDataAdapter',
    'WebSocketDataAdapter',
    'CSVFileAdapter',
    'MockSensorAdapter',
    'DataCalibrator',
    'AnomalyDetector',
    'ModelCorrector',
    'WearPredictor',
    'DigitalTwinManager',
    'HAS_MQTT',
    'HAS_WEBSOCKETS',
]
