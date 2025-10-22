#!/usr/bin/env python3
"""
Simple GPU stress script to create resource contention.
Runs continuous matrix multiplications on specified GPU.
"""

import torch
import time
import argparse
import sys

def stress_gpu(gpu_id: int, intensity: str = "medium", duration: int = 300):
    """Run continuous matrix multiplications to stress GPU.
    
    Args:
        gpu_id: GPU device ID
        intensity: "low", "medium", or "heavy"
        duration: How long to run (seconds), 0 = indefinite
    """
    # Set device
    device = torch.device(f"cuda:{gpu_id}")
    
    # Configure matrix sizes based on intensity
    sizes = {
        "low": 2048,
        "medium": 4096,
        "heavy": 8192
    }
    size = sizes.get(intensity, 4096)
    
    print(f"Starting GPU stress on GPU {gpu_id}")
    print(f"Intensity: {intensity} (matrix size: {size}x{size})")
    print(f"Duration: {duration}s (0=indefinite)")
    print("Press Ctrl+C to stop")
    print()
    
    start_time = time.time()
    iteration = 0
    
    try:
        while True:
            # Create random matrices
            a = torch.randn(size, size, device=device)
            b = torch.randn(size, size, device=device)
            
            # Matrix multiplication (GPU intensive)
            c = torch.matmul(a, b)
            
            # Force synchronization
            torch.cuda.synchronize()
            
            iteration += 1
            elapsed = time.time() - start_time
            
            if iteration % 10 == 0:
                print(f"Iteration {iteration}, Elapsed: {elapsed:.1f}s", flush=True)
            
            # Check duration
            if duration > 0 and elapsed >= duration:
                break
                
    except KeyboardInterrupt:
        print("\nStopping GPU stress...")
    
    elapsed = time.time() - start_time
    print(f"\nCompleted {iteration} iterations in {elapsed:.1f}s")
    print(f"Average: {iteration/elapsed:.2f} iter/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU stress script")
    parser.add_argument("--gpu", type=int, default=1, help="GPU ID (default: 1)")
    parser.add_argument("--intensity", choices=["low", "medium", "heavy"], 
                        default="medium", help="Stress intensity")
    parser.add_argument("--duration", type=int, default=0, 
                        help="Duration in seconds (0=indefinite)")
    
    args = parser.parse_args()
    
    stress_gpu(args.gpu, args.intensity, args.duration)
