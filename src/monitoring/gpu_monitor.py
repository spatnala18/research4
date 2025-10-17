"""
GPU monitoring module for real-time metrics collection.

Uses pynvml (NVIDIA Management Library) for accurate GPU metrics:
- Utilization (compute %)
- Memory (used/total)
- Temperature
- Power consumption
- Clock speeds

Provides context managers and background monitoring.
"""

import logging
import time
import threading
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any
from datetime import datetime
import json

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False
    logging.warning("pynvml not available. GPU monitoring will use fallback mode.")

import torch


logger = logging.getLogger(__name__)


@dataclass
class GPUMetrics:
    """Snapshot of GPU metrics at a point in time."""
    timestamp: str
    gpu_id: int
    name: str
    utilization_pct: float  # Compute utilization %
    memory_used_mb: float
    memory_total_mb: float
    memory_pct: float
    temperature_c: Optional[float] = None
    power_watts: Optional[float] = None
    power_limit_watts: Optional[float] = None
    clock_sm_mhz: Optional[int] = None
    clock_mem_mhz: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"GPU{self.gpu_id} [{self.name}] "
            f"Util: {self.utilization_pct:.1f}% | "
            f"Mem: {self.memory_used_mb/1024:.1f}/{self.memory_total_mb/1024:.1f} GB "
            f"({self.memory_pct:.1f}%)"
        )


class GPUMonitor:
    """
    GPU monitoring with pynvml (preferred) or torch fallback.
    
    Usage:
        # One-shot snapshot
        monitor = GPUMonitor()
        metrics = monitor.get_metrics()
        
        # Context manager for before/after
        with GPUMonitor() as mon:
            mon.snapshot("before_inference")
            # ... run inference ...
            mon.snapshot("after_inference")
        results = mon.get_snapshots()
        
        # Background monitoring
        monitor.start_background(interval=0.5)
        # ... do work ...
        history = monitor.stop_background()
    """

    def __init__(self, gpu_ids: Optional[List[int]] = None):
        """
        Initialize GPU monitor.
        
        Args:
            gpu_ids: List of GPU indices to monitor. None = all available GPUs.
        """
        self.gpu_ids = gpu_ids
        self._handles = []
        self._snapshots = {}
        self._background_thread = None
        self._background_stop = None
        self._background_history = []
        
        # Initialize pynvml if available
        if PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                device_count = pynvml.nvmlDeviceGetCount()
                
                if self.gpu_ids is None:
                    self.gpu_ids = list(range(device_count))
                
                # Get handles for all GPUs
                for gpu_id in self.gpu_ids:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                    self._handles.append((gpu_id, handle))
                
                logger.info(f"Initialized pynvml monitoring for GPUs: {self.gpu_ids}")
            except Exception as e:
                logger.warning(f"Failed to initialize pynvml: {e}. Using torch fallback.")
                self._handles = []
        
        # Fallback: use torch
        if not self._handles:
            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                if self.gpu_ids is None:
                    self.gpu_ids = list(range(device_count))
                logger.info(f"Using torch fallback for GPU monitoring: {self.gpu_ids}")
            else:
                logger.error("No CUDA GPUs available!")
                self.gpu_ids = []

    def get_metrics(self) -> List[GPUMetrics]:
        """Get current metrics for all monitored GPUs."""
        metrics = []
        timestamp = datetime.now().isoformat()
        
        if self._handles:
            # Use pynvml
            for gpu_id, handle in self._handles:
                try:
                    name = pynvml.nvmlDeviceGetName(handle)
                    if isinstance(name, bytes):
                        name = name.decode('utf-8')
                    
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    
                    # Optional metrics (may not be available on all GPUs)
                    temp = None
                    power = None
                    power_limit = None
                    clock_sm = None
                    clock_mem = None
                    
                    try:
                        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    except:
                        pass
                    
                    try:
                        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW to W
                        power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
                    except:
                        pass
                    
                    try:
                        clock_sm = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
                        clock_mem = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
                    except:
                        pass
                    
                    metrics.append(GPUMetrics(
                        timestamp=timestamp,
                        gpu_id=gpu_id,
                        name=name,
                        utilization_pct=util.gpu,
                        memory_used_mb=mem_info.used / 1024**2,
                        memory_total_mb=mem_info.total / 1024**2,
                        memory_pct=(mem_info.used / mem_info.total) * 100,
                        temperature_c=temp,
                        power_watts=power,
                        power_limit_watts=power_limit,
                        clock_sm_mhz=clock_sm,
                        clock_mem_mhz=clock_mem,
                    ))
                except Exception as e:
                    logger.error(f"Failed to get metrics for GPU {gpu_id}: {e}")
        else:
            # Torch fallback (limited metrics)
            for gpu_id in self.gpu_ids:
                try:
                    props = torch.cuda.get_device_properties(gpu_id)
                    mem_alloc = torch.cuda.memory_allocated(gpu_id) / 1024**2
                    mem_reserved = torch.cuda.memory_reserved(gpu_id) / 1024**2
                    mem_total = props.total_memory / 1024**2
                    
                    metrics.append(GPUMetrics(
                        timestamp=timestamp,
                        gpu_id=gpu_id,
                        name=props.name,
                        utilization_pct=0.0,  # Not available via torch
                        memory_used_mb=mem_reserved,  # Use reserved as proxy
                        memory_total_mb=mem_total,
                        memory_pct=(mem_reserved / mem_total) * 100,
                    ))
                except Exception as e:
                    logger.error(f"Failed to get torch metrics for GPU {gpu_id}: {e}")
        
        return metrics

    def snapshot(self, label: str) -> List[GPUMetrics]:
        """Take a labeled snapshot of GPU metrics."""
        metrics = self.get_metrics()
        self._snapshots[label] = metrics
        logger.debug(f"GPU snapshot '{label}': {len(metrics)} GPUs")
        return metrics

    def get_snapshots(self) -> Dict[str, List[GPUMetrics]]:
        """Get all labeled snapshots."""
        return self._snapshots

    def print_metrics(self, metrics: Optional[List[GPUMetrics]] = None):
        """Print metrics in human-readable format."""
        if metrics is None:
            metrics = self.get_metrics()
        
        for m in metrics:
            print(f"{m}")
            if m.temperature_c:
                print(f"  Temp: {m.temperature_c}°C", end="")
            if m.power_watts:
                print(f" | Power: {m.power_watts:.1f}W", end="")
                if m.power_limit_watts:
                    print(f"/{m.power_limit_watts:.1f}W", end="")
            if m.clock_sm_mhz:
                print(f" | SM: {m.clock_sm_mhz} MHz", end="")
            print()

    def start_background(self, interval: float = 0.5):
        """Start background monitoring thread."""
        if self._background_thread is not None:
            logger.warning("Background monitoring already running")
            return
        
        self._background_stop = threading.Event()
        self._background_history = []
        
        def _monitor_loop():
            while not self._background_stop.is_set():
                metrics = self.get_metrics()
                self._background_history.append(metrics)
                time.sleep(interval)
        
        self._background_thread = threading.Thread(target=_monitor_loop, daemon=True)
        self._background_thread.start()
        logger.info(f"Started background GPU monitoring (interval={interval}s)")

    def stop_background(self) -> List[List[GPUMetrics]]:
        """Stop background monitoring and return history."""
        if self._background_thread is None:
            logger.warning("Background monitoring not running")
            return []
        
        self._background_stop.set()
        self._background_thread.join(timeout=2.0)
        self._background_thread = None
        
        logger.info(f"Stopped background monitoring ({len(self._background_history)} samples)")
        return self._background_history

    def export_metrics(self, metrics: List[GPUMetrics], filepath: str):
        """Export metrics to JSON file."""
        data = [m.to_dict() for m in metrics]
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Exported metrics to {filepath}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if self._background_thread:
            self.stop_background()
        return False

    def __del__(self):
        """Cleanup on deletion."""
        if PYNVML_AVAILABLE and self._handles:
            try:
                pynvml.nvmlShutdown()
            except:
                pass
