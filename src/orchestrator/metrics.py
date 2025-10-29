#!/usr/bin/env python3
"""
Metrics Collection Module for vLLM PD Disaggregation

Tracks:
- TTFT (Time To First Token): Time from request start to first token generation
- TPOT (Time Per Output Token): Average time per token after first token
- E2E Latency (End-to-End): Total request completion time
- GPU Memory Utilization: Memory usage per GPU
- Queue Depth: Number of requests waiting per GPU

Usage:
    collector = MetricsCollector()
    
    # Track a request
    request_id = collector.start_request(gpu_id="gpu_1", prompt_length=100)
    collector.record_first_token(request_id)
    collector.record_tokens(request_id, num_tokens=5)
    collector.end_request(request_id, total_tokens=50)
    
    # Get statistics
    stats = collector.get_stats()
    collector.export_to_csv("metrics.csv")
"""

import time
import subprocess
import json
import csv
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import threading
from pathlib import Path


@dataclass
class RequestMetrics:
    """Metrics for a single request"""
    request_id: str
    gpu_id: str
    prompt_length: int
    start_time: float
    first_token_time: Optional[float] = None
    end_time: Optional[float] = None
    total_tokens: Optional[int] = None
    token_timestamps: List[float] = None
    
    def __post_init__(self):
        if self.token_timestamps is None:
            self.token_timestamps = []
    
    @property
    def ttft_ms(self) -> Optional[float]:
        """Time To First Token in milliseconds"""
        if self.first_token_time is None:
            return None
        return (self.first_token_time - self.start_time) * 1000
    
    @property
    def tpot_ms(self) -> Optional[float]:
        """Time Per Output Token in milliseconds (excluding first token)"""
        if self.end_time is None or self.first_token_time is None:
            return None
        if self.total_tokens is None or self.total_tokens <= 1:
            return None
        
        decode_time = self.end_time - self.first_token_time
        decode_tokens = self.total_tokens - 1  # Exclude first token
        
        if decode_tokens <= 0:
            return None
        
        return (decode_time / decode_tokens) * 1000
    
    @property
    def e2e_latency_ms(self) -> Optional[float]:
        """End-to-End latency in milliseconds"""
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for export"""
        return {
            'request_id': self.request_id,
            'gpu_id': self.gpu_id,
            'prompt_length': self.prompt_length,
            'start_time': self.start_time,
            'first_token_time': self.first_token_time,
            'end_time': self.end_time,
            'total_tokens': self.total_tokens,
            'ttft_ms': self.ttft_ms,
            'tpot_ms': self.tpot_ms,
            'e2e_latency_ms': self.e2e_latency_ms,
        }


@dataclass
class GPUMemorySnapshot:
    """GPU memory snapshot at a point in time"""
    timestamp: float
    gpu_id: int
    memory_used_mb: float
    memory_total_mb: float
    memory_utilization_pct: float
    gpu_utilization_pct: float


class MetricsCollector:
    """Collects and aggregates metrics for vLLM requests"""
    
    def __init__(self, enable_gpu_monitoring: bool = True, gpu_poll_interval: float = 1.0):
        """
        Initialize metrics collector
        
        Args:
            enable_gpu_monitoring: Whether to enable GPU memory monitoring
            gpu_poll_interval: How often to poll GPU stats (seconds)
        """
        self.requests: Dict[str, RequestMetrics] = {}
        self.completed_requests: List[RequestMetrics] = []
        self.gpu_snapshots: List[GPUMemorySnapshot] = []
        
        self.enable_gpu_monitoring = enable_gpu_monitoring
        self.gpu_poll_interval = gpu_poll_interval
        
        self._lock = threading.Lock()
        self._gpu_monitor_thread = None
        self._stop_monitoring = threading.Event()
        
        if self.enable_gpu_monitoring:
            self._start_gpu_monitoring()
    
    def start_request(self, gpu_id: str, prompt_length: int) -> str:
        """
        Start tracking a new request
        
        Args:
            gpu_id: Identifier for the GPU (e.g., "gpu_0", "decode_a")
            prompt_length: Length of the prompt in tokens
        
        Returns:
            request_id: Unique identifier for this request
        """
        request_id = f"req_{int(time.time() * 1000000)}"
        
        with self._lock:
            self.requests[request_id] = RequestMetrics(
                request_id=request_id,
                gpu_id=gpu_id,
                prompt_length=prompt_length,
                start_time=time.time()
            )
        
        return request_id
    
    def record_first_token(self, request_id: str):
        """Record when first token is generated"""
        with self._lock:
            if request_id in self.requests:
                self.requests[request_id].first_token_time = time.time()
                self.requests[request_id].token_timestamps.append(time.time())
    
    def record_tokens(self, request_id: str, num_tokens: int = 1):
        """Record additional tokens generated"""
        with self._lock:
            if request_id in self.requests:
                current_time = time.time()
                for _ in range(num_tokens):
                    self.requests[request_id].token_timestamps.append(current_time)
    
    def end_request(self, request_id: str, total_tokens: int):
        """
        Mark request as complete
        
        Args:
            request_id: Request identifier
            total_tokens: Total number of tokens generated
        """
        with self._lock:
            if request_id in self.requests:
                self.requests[request_id].end_time = time.time()
                self.requests[request_id].total_tokens = total_tokens
                
                # Move to completed list
                self.completed_requests.append(self.requests[request_id])
                del self.requests[request_id]
    
    def get_active_requests(self, gpu_id: Optional[str] = None) -> List[RequestMetrics]:
        """Get currently active requests, optionally filtered by GPU"""
        with self._lock:
            if gpu_id is None:
                return list(self.requests.values())
            else:
                return [req for req in self.requests.values() if req.gpu_id == gpu_id]
    
    def get_queue_depth(self, gpu_id: str) -> int:
        """Get number of active requests on a specific GPU"""
        return len(self.get_active_requests(gpu_id))
    
    def get_stats(self, gpu_id: Optional[str] = None) -> Dict:
        """
        Get aggregated statistics
        
        Args:
            gpu_id: If provided, only stats for this GPU
        
        Returns:
            Dictionary with mean, median, p50, p95, p99 for each metric
        """
        with self._lock:
            if gpu_id is None:
                requests = self.completed_requests
            else:
                requests = [req for req in self.completed_requests if req.gpu_id == gpu_id]
        
        if not requests:
            return {
                'num_requests': 0,
                'gpu_id': gpu_id,
            }
        
        # Extract metrics
        ttfts = [req.ttft_ms for req in requests if req.ttft_ms is not None]
        tpots = [req.tpot_ms for req in requests if req.tpot_ms is not None]
        e2e_latencies = [req.e2e_latency_ms for req in requests if req.e2e_latency_ms is not None]
        
        def compute_percentiles(values: List[float]) -> Dict:
            if not values:
                return {}
            sorted_vals = sorted(values)
            n = len(sorted_vals)
            return {
                'mean': sum(values) / len(values),
                'min': min(values),
                'max': max(values),
                'p50': sorted_vals[int(n * 0.5)],
                'p95': sorted_vals[int(n * 0.95)],
                'p99': sorted_vals[int(n * 0.99)],
            }
        
        return {
            'num_requests': len(requests),
            'gpu_id': gpu_id,
            'ttft': compute_percentiles(ttfts),
            'tpot': compute_percentiles(tpots),
            'e2e_latency': compute_percentiles(e2e_latencies),
        }
    
    def export_to_csv(self, filepath: str):
        """Export all completed requests to CSV"""
        with self._lock:
            requests = self.completed_requests.copy()
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', newline='') as f:
            if not requests:
                f.write("# No requests completed yet\n")
                return
            
            writer = csv.DictWriter(f, fieldnames=requests[0].to_dict().keys())
            writer.writeheader()
            for req in requests:
                writer.writerow(req.to_dict())
        
        print(f"Exported {len(requests)} requests to {filepath}")
    
    def export_gpu_snapshots(self, filepath: str):
        """Export GPU memory snapshots to CSV"""
        with self._lock:
            snapshots = self.gpu_snapshots.copy()
        
        if not snapshots:
            print("No GPU snapshots to export")
            return
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=asdict(snapshots[0]).keys())
            writer.writeheader()
            for snap in snapshots:
                writer.writerow(asdict(snap))
        
        print(f"Exported {len(snapshots)} GPU snapshots to {filepath}")
    
    def _start_gpu_monitoring(self):
        """Start background thread for GPU monitoring"""
        self._stop_monitoring.clear()
        self._gpu_monitor_thread = threading.Thread(target=self._gpu_monitor_loop, daemon=True)
        self._gpu_monitor_thread.start()
    
    def _gpu_monitor_loop(self):
        """Background loop to collect GPU stats"""
        while not self._stop_monitoring.is_set():
            try:
                snapshots = self._query_gpu_stats()
                with self._lock:
                    self.gpu_snapshots.extend(snapshots)
            except Exception as e:
                print(f"Warning: GPU monitoring failed: {e}")
            
            self._stop_monitoring.wait(self.gpu_poll_interval)
    
    def _query_gpu_stats(self) -> List[GPUMemorySnapshot]:
        """Query GPU statistics using nvidia-smi"""
        try:
            result = subprocess.run(
                [
                    'nvidia-smi',
                    '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                    '--format=csv,noheader,nounits'
                ],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode != 0:
                raise RuntimeError(f"nvidia-smi failed: {result.stderr}")
            
            snapshots = []
            timestamp = time.time()
            
            for line in result.stdout.strip().split('\n'):
                if not line:
                    continue
                
                parts = line.split(',')
                if len(parts) < 4:
                    continue
                
                gpu_id = int(parts[0].strip())
                memory_used = float(parts[1].strip())
                memory_total = float(parts[2].strip())
                gpu_util = float(parts[3].strip())
                
                memory_util = (memory_used / memory_total * 100) if memory_total > 0 else 0
                
                snapshots.append(GPUMemorySnapshot(
                    timestamp=timestamp,
                    gpu_id=gpu_id,
                    memory_used_mb=memory_used,
                    memory_total_mb=memory_total,
                    memory_utilization_pct=memory_util,
                    gpu_utilization_pct=gpu_util
                ))
            
            return snapshots
        
        except Exception as e:
            # Return empty list on error, monitoring will continue
            return []
    
    def get_latest_gpu_stats(self, gpu_id: int) -> Optional[GPUMemorySnapshot]:
        """Get most recent GPU statistics for a specific GPU"""
        with self._lock:
            # Find most recent snapshot for this GPU
            for snapshot in reversed(self.gpu_snapshots):
                if snapshot.gpu_id == gpu_id:
                    return snapshot
        return None
    
    def stop(self):
        """Stop the metrics collector and background monitoring"""
        if self._gpu_monitor_thread is not None:
            self._stop_monitoring.set()
            self._gpu_monitor_thread.join(timeout=5)
    
    def __del__(self):
        """Cleanup on deletion"""
        self.stop()
    
    def print_summary(self):
        """Print a summary of collected metrics"""
        print("=" * 80)
        print("METRICS SUMMARY")
        print("=" * 80)
        
        # Per-GPU statistics
        gpu_ids = set(req.gpu_id for req in self.completed_requests)
        
        for gpu_id in sorted(gpu_ids):
            stats = self.get_stats(gpu_id)
            print(f"\n{gpu_id.upper()}:")
            print(f"  Requests completed: {stats['num_requests']}")
            
            if stats['num_requests'] > 0:
                if stats.get('ttft'):
                    print(f"  TTFT (ms):        mean={stats['ttft']['mean']:.2f}  "
                          f"p50={stats['ttft']['p50']:.2f}  "
                          f"p95={stats['ttft']['p95']:.2f}  "
                          f"p99={stats['ttft']['p99']:.2f}")
                
                if stats.get('tpot'):
                    print(f"  TPOT (ms):        mean={stats['tpot']['mean']:.2f}  "
                          f"p50={stats['tpot']['p50']:.2f}  "
                          f"p95={stats['tpot']['p95']:.2f}  "
                          f"p99={stats['tpot']['p99']:.2f}")
                
                if stats.get('e2e_latency'):
                    print(f"  E2E Latency (ms): mean={stats['e2e_latency']['mean']:.2f}  "
                          f"p50={stats['e2e_latency']['p50']:.2f}  "
                          f"p95={stats['e2e_latency']['p95']:.2f}  "
                          f"p99={stats['e2e_latency']['p99']:.2f}")
        
        # GPU memory stats
        if self.gpu_snapshots:
            print(f"\nGPU MEMORY UTILIZATION:")
            gpu_ids_int = set(snap.gpu_id for snap in self.gpu_snapshots)
            for gpu_id in sorted(gpu_ids_int):
                snapshots = [s for s in self.gpu_snapshots if s.gpu_id == gpu_id]
                if snapshots:
                    avg_mem_util = sum(s.memory_utilization_pct for s in snapshots) / len(snapshots)
                    avg_gpu_util = sum(s.gpu_utilization_pct for s in snapshots) / len(snapshots)
                    latest = snapshots[-1]
                    print(f"  GPU {gpu_id}: Memory={avg_mem_util:.1f}% (avg)  "
                          f"{latest.memory_used_mb:.0f}/{latest.memory_total_mb:.0f} MB (current)  "
                          f"GPU Util={avg_gpu_util:.1f}% (avg)")
        
        print("=" * 80)


if __name__ == "__main__":
    # Simple test
    print("Testing MetricsCollector...")
    
    collector = MetricsCollector(enable_gpu_monitoring=True, gpu_poll_interval=0.5)
    
    # Simulate some requests
    import random
    
    for i in range(10):
        gpu_id = "gpu_1" if i % 2 == 0 else "gpu_2"
        req_id = collector.start_request(gpu_id=gpu_id, prompt_length=100)
        
        time.sleep(0.01 + random.random() * 0.02)  # Simulate TTFT
        collector.record_first_token(req_id)
        
        tokens = random.randint(10, 50)
        for _ in range(tokens):
            time.sleep(0.001)  # Simulate token generation
            collector.record_tokens(req_id, num_tokens=1)
        
        collector.end_request(req_id, total_tokens=tokens + 1)
    
    # Wait a bit for GPU monitoring
    time.sleep(2)
    
    collector.print_summary()
    collector.stop()
    
    print("\n✓ MetricsCollector test complete")
