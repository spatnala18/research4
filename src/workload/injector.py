#!/usr/bin/env python3
"""
GPU Contention Injector for Creating Artificial Resource Competition

This module creates controlled GPU contention to simulate real-world scenarios like:
- Multi-tenancy (shared GPU with other workloads)
- Mixed workloads (serving + batch processing)
- Memory bandwidth saturation

The injector runs memory-bandwidth-heavy operations (matrix multiplications)
that compete with vLLM for GPU resources, causing TPOT degradation.
"""

import torch
import threading
import time
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContentionInjector:
    """
    Creates artificial GPU contention via memory-bandwidth-heavy operations.
    
    The injector runs continuous matrix multiplications that compete with vLLM
    for GPU memory bandwidth, causing TPOT to degrade as sequences grow.
    """
    
    def __init__(
        self,
        gpu_id: int = 2,
        base_intensity: float = 0.4,
        matrix_size: int = 2048
    ):
        """
        Initialize contention injector.
        
        Args:
            gpu_id: GPU device ID to create contention on (default: 2)
            base_intensity: Contention intensity 0.0-1.0 (default: 0.4)
                           Higher = more contention, lower TPOT
            matrix_size: Size of matrices for multiplication (default: 2048)
                        Larger = more memory bandwidth usage
        """
        self.gpu_id = gpu_id
        self.base_intensity = base_intensity
        self.matrix_size = matrix_size
        self.running = False
        self.thread: Optional[threading.Thread] = None
        
        # Validate GPU availability
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        
        if gpu_id >= torch.cuda.device_count():
            raise ValueError(f"GPU {gpu_id} not available (only {torch.cuda.device_count()} GPUs)")
        
        logger.info(
            f"ContentionInjector initialized: GPU={gpu_id}, "
            f"intensity={base_intensity:.2f}, matrix_size={matrix_size}"
        )
    
    def start(self) -> None:
        """Start background contention thread."""
        if self.running:
            logger.warning("Contention injector already running")
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._run_contention, daemon=True)
        self.thread.start()
        logger.info(f"Contention injector started on GPU {self.gpu_id}")
    
    def stop(self) -> None:
        """Stop contention injector."""
        if not self.running:
            logger.warning("Contention injector not running")
            return
        
        self.running = False
        if self.thread:
            self.thread.join(timeout=5.0)
        logger.info(f"Contention injector stopped on GPU {self.gpu_id}")
    
    def set_intensity(self, intensity: float) -> None:
        """
        Update contention intensity dynamically.
        
        Args:
            intensity: New intensity value (0.0-1.0)
        """
        if not 0.0 <= intensity <= 1.0:
            raise ValueError("Intensity must be between 0.0 and 1.0")
        
        self.base_intensity = intensity
        logger.info(f"Contention intensity updated to {intensity:.2f}")
    
    def _run_contention(self) -> None:
        """
        Background thread: continuous matrix operations.
        
        This creates memory-bandwidth-heavy workload that competes with vLLM.
        The operations are designed to be bandwidth-bound, not compute-bound.
        """
        device = f"cuda:{self.gpu_id}"
        iteration = 0
        
        logger.info(f"Contention thread running on {device}")
        
        while self.running:
            try:
                # Create large matrices (memory allocation stress)
                # FP32 for more bandwidth usage: 4 bytes per element
                A = torch.randn(self.matrix_size, self.matrix_size, device=device, dtype=torch.float32)
                B = torch.randn(self.matrix_size, self.matrix_size, device=device, dtype=torch.float32)
                
                # Matrix multiply (bandwidth-heavy operation)
                C = torch.matmul(A, B)
                
                # Force synchronization (ensure GPU work completes)
                torch.cuda.synchronize(device)
                
                # Adaptive sleep based on intensity
                # Higher intensity = less sleep = more contention
                sleep_time = (1.0 - self.base_intensity) * 0.05  # 0-50ms
                time.sleep(sleep_time)
                
                # Clean up to avoid memory buildup
                del A, B, C
                
                iteration += 1
                if iteration % 100 == 0:
                    logger.debug(f"Contention iterations: {iteration}")
                
            except torch.cuda.OutOfMemoryError:
                logger.error(f"OOM in contention injector on GPU {self.gpu_id}")
                # Sleep and retry with smaller matrices
                time.sleep(1.0)
                self.matrix_size = max(1024, self.matrix_size // 2)
                logger.info(f"Reduced matrix size to {self.matrix_size}")
                
            except Exception as e:
                logger.error(f"Contention injector error: {e}")
                time.sleep(1.0)


class AdaptiveContentionInjector(ContentionInjector):
    """
    Adaptive contention that scales intensity with vLLM's KV cache growth.
    
    As sequences grow longer, KV cache increases, memory pressure builds,
    and contention becomes more severe. This creates organic straggler emergence.
    """
    
    def __init__(
        self,
        gpu_id: int = 2,
        min_intensity: float = 0.2,
        max_intensity: float = 0.6,
        matrix_size: int = 2048
    ):
        """
        Initialize adaptive contention injector.
        
        Args:
            gpu_id: GPU device ID
            min_intensity: Minimum intensity when KV cache is small
            max_intensity: Maximum intensity when KV cache is large
            matrix_size: Base matrix size for operations
        """
        super().__init__(gpu_id, min_intensity, matrix_size)
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity
        self.current_kv_cache_gb = 0.0
        
        logger.info(
            f"AdaptiveContentionInjector: intensity range [{min_intensity:.2f}, {max_intensity:.2f}]"
        )
    
    def update_kv_cache_size(self, size_gb: float) -> None:
        """
        Update KV cache size estimate (called by monitoring system).
        
        Contention intensity scales with cache size:
        - 0 GB → min_intensity
        - 10+ GB → max_intensity
        
        Args:
            size_gb: Current KV cache size in GB
        """
        self.current_kv_cache_gb = size_gb
        
        # Scale intensity linearly: 0GB → min, 10GB+ → max
        normalized = min(size_gb / 10.0, 1.0)
        new_intensity = self.min_intensity + (
            normalized * (self.max_intensity - self.min_intensity)
        )
        
        self.base_intensity = new_intensity
        
        logger.debug(
            f"KV cache: {size_gb:.2f} GB → intensity: {new_intensity:.3f}"
        )
    
    def _run_contention(self) -> None:
        """
        Adaptive contention with dynamic intensity and matrix size.
        """
        device = f"cuda:{self.gpu_id}"
        iteration = 0
        
        logger.info(f"Adaptive contention thread running on {device}")
        
        while self.running:
            try:
                # Matrix size scales with intensity
                # Higher contention = larger matrices = more bandwidth usage
                scale = 1.0 + (self.base_intensity - self.min_intensity) / (self.max_intensity - self.min_intensity)
                current_matrix_size = int(self.matrix_size * scale)
                
                A = torch.randn(current_matrix_size, current_matrix_size, device=device, dtype=torch.float32)
                B = torch.randn(current_matrix_size, current_matrix_size, device=device, dtype=torch.float32)
                C = torch.matmul(A, B)
                torch.cuda.synchronize(device)
                
                sleep_time = (1.0 - self.base_intensity) * 0.05
                time.sleep(sleep_time)
                
                del A, B, C
                
                iteration += 1
                if iteration % 100 == 0:
                    logger.debug(
                        f"Adaptive contention: iter={iteration}, "
                        f"matrix={current_matrix_size}x{current_matrix_size}, "
                        f"intensity={self.base_intensity:.3f}"
                    )
                
            except torch.cuda.OutOfMemoryError:
                logger.error(f"OOM in adaptive contention injector on GPU {self.gpu_id}")
                time.sleep(1.0)
                self.matrix_size = max(1024, self.matrix_size // 2)
                logger.info(f"Reduced base matrix size to {self.matrix_size}")
                
            except Exception as e:
                logger.error(f"Adaptive contention injector error: {e}")
                time.sleep(1.0)


# Example usage
if __name__ == "__main__":
    print("Testing ContentionInjector...")
    
    # Basic injector
    injector = ContentionInjector(gpu_id=2, base_intensity=0.4)
    injector.start()
    
    print("Running contention for 10 seconds...")
    time.sleep(10)
    
    print("Changing intensity to 0.6...")
    injector.set_intensity(0.6)
    time.sleep(5)
    
    print("Stopping contention...")
    injector.stop()
    
    print("\nTesting AdaptiveContentionInjector...")
    adaptive = AdaptiveContentionInjector(gpu_id=2, min_intensity=0.2, max_intensity=0.6)
    adaptive.start()
    
    print("Simulating KV cache growth...")
    for kv_size in [0, 2, 4, 6, 8, 10]:
        print(f"  KV cache: {kv_size} GB")
        adaptive.update_kv_cache_size(kv_size)
        time.sleep(2)
    
    print("Stopping adaptive contention...")
    adaptive.stop()
    
    print("\nDone!")
