import logging
import time
import os
import random
import numpy as np
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


def setup_logger(level: str = "INFO", 
                 name: str = "apeiron",
                 log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    if not logger.handlers:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        if log_file:
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(getattr(logging, level.upper()))
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
    
    return logger


@dataclass
class Timer:
    name: str = "timer"
    verbose: bool = True
    start_time: float = field(default_factory=time.time, init=False)
    elapsed_time: float = field(default=0.0, init=False)
    
    def __enter__(self) -> 'Timer':
        self.start_time = time.time()
        if self.verbose:
            print(f"[{self.name}] Starting timer...")
        return self
    
    def __exit__(self, *args) -> None:
        self.elapsed_time = time.time() - self.start_time
        if self.verbose:
            print(f"[{self.name}] Elapsed time: {self.elapsed_time:.4f} seconds")
    
    def reset(self) -> None:
        self.start_time = time.time()
        self.elapsed_time = 0.0
    
    def elapsed(self) -> float:
        return time.time() - self.start_time


def generate_seed(seed: Optional[int] = None) -> int:
    if seed is None:
        seed = int.from_bytes(os.urandom(4), byteorder='big')
    return seed


def ensure_dir(path: str) -> Path:
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def set_random_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def calculate_statistics(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    
    values_array = np.array(values)
    return {
        "mean": float(np.mean(values_array)),
        "std": float(np.std(values_array)),
        "min": float(np.min(values_array)),
        "max": float(np.max(values_array)),
        "median": float(np.median(values_array)),
        "count": len(values)
    }


def format_memory_size(size_bytes: float) -> str:
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def get_memory_usage() -> Dict[str, Any]:
    import psutil
    import sys
    
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    return {
        "rss": format_memory_size(memory_info.rss),
        "vms": format_memory_size(memory_info.vms),
        "percent": f"{process.memory_percent():.2f}%",
        "python_version": sys.version
    }


@contextmanager
def suppress_warnings():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def safe_division(numerator: float, denominator: float, default: float = 0.0) -> float:
    try:
        return numerator / denominator if denominator != 0 else default
    except (TypeError, ZeroDivisionError):
        return default


def exponential_moving_average(values: List[float], alpha: float = 0.1) -> List[float]:
    if not values:
        return []
    
    ema = [values[0]]
    for value in values[1:]:
        ema.append(alpha * value + (1 - alpha) * ema[-1])
    return ema


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def clip(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))


def normalize(values: List[float], 
              min_val: Optional[float] = None, 
              max_val: Optional[float] = None) -> List[float]:
    if not values:
        return []
    
    values_array = np.array(values)
    
    if min_val is None:
        min_val = np.min(values_array)
    if max_val is None:
        max_val = np.max(values_array)
    
    if max_val == min_val:
        return [0.5] * len(values)
    
    normalized = (values_array - min_val) / (max_val - min_val)
    return normalized.tolist()


def scale_to_range(values: List[float], 
                   new_min: float = 0.0, 
                   new_max: float = 1.0) -> List[float]:
    if not values:
        return []
    
    values_array = np.array(values)
    old_min = np.min(values_array)
    old_max = np.max(values_array)
    
    if old_max == old_min:
        return [(new_min + new_max) / 2.0] * len(values)
    
    scaled = new_min + (values_array - old_min) * (new_max - new_min) / (old_max - old_min)
    return scaled.tolist()
