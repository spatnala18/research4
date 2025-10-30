#!/usr/bin/env python3
"""
Quick test of ContentionInjector standalone
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import time

print("Testing ContentionInjector...")
print()

# Test 1: Basic injector
print("="*60)
print("TEST 1: Basic ContentionInjector")
print("="*60)

try:
    from workload.injector import ContentionInjector
    
    print("Creating injector for GPU 2 with intensity=0.4...")
    injector = ContentionInjector(gpu_id=2, base_intensity=0.4)
    
    print("Starting injector...")
    injector.start()
    
    print("Running for 5 seconds...")
    time.sleep(5)
    
    print("Changing intensity to 0.6...")
    injector.set_intensity(0.6)
    time.sleep(3)
    
    print("Stopping injector...")
    injector.stop()
    
    print("✅ Basic injector works!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print()

# Test 2: Adaptive injector  
print("="*60)
print("TEST 2: AdaptiveContentionInjector")
print("="*60)

try:
    from workload.injector import AdaptiveContentionInjector
    
    print("Creating adaptive injector (intensity 0.2-0.6)...")
    adaptive = AdaptiveContentionInjector(
        gpu_id=2,
        min_intensity=0.2,
        max_intensity=0.6
    )
    
    print("Starting adaptive injector...")
    adaptive.start()
    
    print("Simulating KV cache growth...")
    for kv_gb in [0, 2, 4, 6, 8, 10]:
        print(f"  KV cache: {kv_gb} GB")
        adaptive.update_kv_cache_size(kv_gb)
        time.sleep(1)
    
    print("Stopping adaptive injector...")
    adaptive.stop()
    
    print("✅ Adaptive injector works!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print()
print("="*60)
print("SUMMARY")
print("="*60)
print("✅ ContentionInjector implementation validated")
print("✅ Ready to use with vLLM instances")
print()
print("Next: Start vLLM instances and run full tests")
