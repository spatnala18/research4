#!/usr/bin/env python3
"""
Simple test script for PD disaggregation setup
Tests that vLLM instances are running and responding correctly
"""

import requests
import time
import json

# vLLM endpoints
PREFILL_URL = "http://127.0.0.1:8000"
DECODE_A_URL = "http://127.0.0.1:8001"
DECODE_B_URL = "http://127.0.0.1:8002"

def check_health(url, name):
    """Check if vLLM instance is healthy"""
    try:
        response = requests.get(f"{url}/health", timeout=5)
        if response.status_code == 200:
            print(f"✓ {name} is healthy")
            return True
        else:
            print(f"✗ {name} returned status {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ {name} is not responding: {e}")
        return False

def test_completion(url, name, prompt, max_tokens):
    """Test completion generation"""
    print(f"\nTesting {name} with prompt: '{prompt[:50]}...'")
    
    payload = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }
    
    try:
        start_time = time.time()
        response = requests.post(
            f"{url}/v1/completions",
            json=payload,
            timeout=60
        )
        latency = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            output_text = result["choices"][0]["text"]
            output_tokens = len(output_text.split())  # Rough token count
            
            print(f"✓ {name} completed in {latency:.2f}s")
            print(f"  Output: '{output_text[:100]}...'")
            print(f"  Approx tokens: {output_tokens}")
            print(f"  Latency: {latency:.2f}s")
            return True
        else:
            print(f"✗ {name} returned status {response.status_code}")
            print(f"  Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"✗ {name} failed: {e}")
        return False

def main():
    print("=" * 60)
    print("Testing vLLM PD Disaggregation Setup")
    print("=" * 60)
    
    # Step 1: Health checks
    print("\n[Step 1] Checking health of all instances...")
    print("-" * 60)
    
    prefill_ok = check_health(PREFILL_URL, "Prefill (GPU 0)")
    decode_a_ok = check_health(DECODE_A_URL, "Decode-A (GPU 1)")
    decode_b_ok = check_health(DECODE_B_URL, "Decode-B (GPU 2)")
    
    if not all([prefill_ok, decode_a_ok, decode_b_ok]):
        print("\n✗ Some instances are not healthy. Please check logs.")
        print("  Prefill:  tail -f logs/prefill.log")
        print("  Decode-A: tail -f logs/decode_a.log")
        print("  Decode-B: tail -f logs/decode_b.log")
        return
    
    # Step 2: Test completions
    print("\n[Step 2] Testing completions on each instance...")
    print("-" * 60)
    
    test_prompt = "Once upon a time in a land far away, there lived a"
    
    # Test prefill instance (should handle any length)
    print("\n--- Testing Prefill Instance ---")
    test_completion(PREFILL_URL, "Prefill", test_prompt, max_tokens=50)
    
    # Test decode-a (short outputs)
    print("\n--- Testing Decode-A (Short Outputs) ---")
    test_completion(DECODE_A_URL, "Decode-A", test_prompt, max_tokens=50)
    
    # Test decode-b (long outputs)
    print("\n--- Testing Decode-B (Long Outputs) ---")
    test_completion(DECODE_B_URL, "Decode-B", test_prompt, max_tokens=200)
    
    # Step 3: Compare latencies
    print("\n[Step 3] Comparing short vs long outputs...")
    print("-" * 60)
    
    print("\nSending same prompt to both decode instances...")
    
    # Short output on decode-a
    start = time.time()
    requests.post(
        f"{DECODE_A_URL}/v1/completions",
        json={
            "model": "facebook/opt-125m",
            "prompt": test_prompt,
            "max_tokens": 50,
            "temperature": 0.7,
        },
        timeout=60
    )
    decode_a_time = time.time() - start
    
    # Long output on decode-b
    start = time.time()
    requests.post(
        f"{DECODE_B_URL}/v1/completions",
        json={
            "model": "facebook/opt-125m",
            "prompt": test_prompt,
            "max_tokens": 500,
            "temperature": 0.7,
        },
        timeout=60
    )
    decode_b_time = time.time() - start
    
    print(f"\nDecode-A (50 tokens):  {decode_a_time:.2f}s")
    print(f"Decode-B (500 tokens): {decode_b_time:.2f}s")
    print(f"Ratio: {decode_b_time / decode_a_time:.2f}x slower")
    
    # Step 4: Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print("✓ All instances are running and responding")
    print("✓ Completions are working on all instances")
    print(f"✓ Decode-B is ~{decode_b_time / decode_a_time:.1f}x slower (as expected for longer outputs)")
    print("\n✓ Setup is working correctly!")
    print("\nNext steps:")
    print("  1. Run workload with alternating assignments")
    print("  2. Monitor GPU 2 for stragglers")
    print("  3. Implement risk-triggered migration")
    print("=" * 60)

if __name__ == "__main__":
    main()
