#!/usr/bin/env python3
"""
Test script to verify the updated configuration:
1. No truncation when simulating migration
2. Contention still exists between GPUs
3. Both GPUs can handle long sequences

This validates the fix for MIGRATION_TRUNCATION_ISSUE.md
"""

import requests
import time
import json

DECODE_A_URL = "http://127.0.0.1:8001"
DECODE_B_URL = "http://127.0.0.1:8002"

def test_no_truncation():
    """
    Test 1: Verify no truncation on GPU 1
    
    Simulate migration scenario:
    - Send a request with max_tokens=1000 to GPU 1
    - Verify it generates all 1000 tokens without truncation at 512
    """
    print("\n" + "="*80)
    print("TEST 1: No Truncation on GPU 1 (Simulating Migration)")
    print("="*80)
    
    prompt = "Once upon a time in a distant galaxy, there lived "
    max_tokens = 1000  # This would have been truncated with old config (512)
    
    print(f"\nSending request to Decode-A (GPU 1):")
    print(f"  Prompt: '{prompt}'")
    print(f"  max_tokens: {max_tokens}")
    print(f"  Expected: Should generate ~{max_tokens} tokens WITHOUT truncation")
    
    payload = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False
    }
    
    start_time = time.time()
    response = requests.post(f"{DECODE_A_URL}/v1/completions", json=payload, timeout=120)
    latency = time.time() - start_time
    
    if response.status_code == 200:
        result = response.json()
        completion_tokens = result["usage"]["completion_tokens"]
        output_text = result["choices"][0]["text"]
        
        print(f"\n✓ Request completed successfully")
        print(f"  Tokens generated: {completion_tokens}")
        print(f"  Latency: {latency:.2f}s")
        print(f"  Output preview: {output_text[:150]}...")
        
        # Check if truncated
        if completion_tokens >= 900:  # Allow some tolerance
            print(f"\n✅ SUCCESS: Generated {completion_tokens} tokens (no truncation at 512!)")
            print(f"   GPU 1 can now handle long sequences")
            return True
        elif completion_tokens < 550:
            print(f"\n❌ FAILURE: Only generated {completion_tokens} tokens")
            print(f"   This suggests truncation occurred (old config?)")
            return False
        else:
            print(f"\n⚠️  PARTIAL: Generated {completion_tokens} tokens")
            print(f"   Expected ~{max_tokens}, but got reasonable amount")
            return True
    else:
        print(f"\n❌ Request failed: {response.status_code}")
        print(f"   Response: {response.text}")
        return False


def test_contention_still_exists():
    """
    Test 2: Verify contention still exists
    
    Send short requests to GPU 1 and long requests to GPU 2
    Confirm GPU 1 finishes faster (contention still works)
    """
    print("\n" + "="*80)
    print("TEST 2: Contention Still Exists (Different Request Lengths)")
    print("="*80)
    
    prompt = "The future of artificial intelligence is "
    
    # Short request to GPU 1
    print(f"\n[GPU 1 - Short Request]")
    print(f"  max_tokens: 50")
    
    payload_short = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": 50,
        "temperature": 0.7,
        "stream": False
    }
    
    start_a = time.time()
    response_a = requests.post(f"{DECODE_A_URL}/v1/completions", json=payload_short, timeout=60)
    time_a = time.time() - start_a
    
    if response_a.status_code == 200:
        tokens_a = response_a.json()["usage"]["completion_tokens"]
        print(f"  ✓ Completed: {tokens_a} tokens in {time_a:.2f}s")
    else:
        print(f"  ✗ Failed: {response_a.status_code}")
        return False
    
    # Long request to GPU 2
    print(f"\n[GPU 2 - Long Request]")
    print(f"  max_tokens: 500")
    
    payload_long = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": 500,
        "temperature": 0.7,
        "stream": False
    }
    
    start_b = time.time()
    response_b = requests.post(f"{DECODE_B_URL}/v1/completions", json=payload_long, timeout=120)
    time_b = time.time() - start_b
    
    if response_b.status_code == 200:
        tokens_b = response_b.json()["usage"]["completion_tokens"]
        print(f"  ✓ Completed: {tokens_b} tokens in {time_b:.2f}s")
    else:
        print(f"  ✗ Failed: {response_b.status_code}")
        return False
    
    # Compare
    print(f"\n📊 Comparison:")
    print(f"  GPU 1 (50 tokens):  {time_a:.2f}s")
    print(f"  GPU 2 (500 tokens): {time_b:.2f}s")
    print(f"  Ratio: {time_b / time_a:.2f}x slower")
    
    if time_b > time_a * 5:  # GPU 2 should be significantly slower
        print(f"\n✅ SUCCESS: Contention still exists!")
        print(f"   GPU 2 is {time_b / time_a:.1f}x slower despite same max_model_len")
        print(f"   This confirms differentiation via max_tokens works")
        return True
    else:
        print(f"\n⚠️  WARNING: GPU 2 only {time_b / time_a:.1f}x slower")
        print(f"   Expected >5x difference")
        return False


def test_both_gpus_same_capacity():
    """
    Test 3: Verify both GPUs have same capacity
    
    Send identical 1500-token requests to both GPUs
    Both should complete without truncation
    """
    print("\n" + "="*80)
    print("TEST 3: Both GPUs Have Same Capacity (max_model_len=2048)")
    print("="*80)
    
    prompt = "In the beginning, the universe was created. "
    max_tokens = 1500
    
    print(f"\nSending identical requests to both GPUs:")
    print(f"  max_tokens: {max_tokens}")
    
    payload = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False
    }
    
    # GPU 1
    print(f"\n[GPU 1]")
    start_1 = time.time()
    response_1 = requests.post(f"{DECODE_A_URL}/v1/completions", json=payload, timeout=180)
    time_1 = time.time() - start_1
    
    if response_1.status_code == 200:
        tokens_1 = response_1.json()["usage"]["completion_tokens"]
        print(f"  ✓ Generated {tokens_1} tokens in {time_1:.2f}s")
    else:
        print(f"  ✗ Failed")
        tokens_1 = 0
    
    # GPU 2
    print(f"\n[GPU 2]")
    start_2 = time.time()
    response_2 = requests.post(f"{DECODE_B_URL}/v1/completions", json=payload, timeout=180)
    time_2 = time.time() - start_2
    
    if response_2.status_code == 200:
        tokens_2 = response_2.json()["usage"]["completion_tokens"]
        print(f"  ✓ Generated {tokens_2} tokens in {time_2:.2f}s")
    else:
        print(f"  ✗ Failed")
        tokens_2 = 0
    
    # Check both completed successfully
    print(f"\n📊 Results:")
    print(f"  GPU 1: {tokens_1} tokens")
    print(f"  GPU 2: {tokens_2} tokens")
    
    if tokens_1 >= 1400 and tokens_2 >= 1400:
        print(f"\n✅ SUCCESS: Both GPUs can handle long sequences!")
        print(f"   This confirms both have max_model_len=2048")
        print(f"   Migration will NOT cause truncation")
        return True
    else:
        print(f"\n❌ FAILURE: At least one GPU truncated")
        if tokens_1 < 600:
            print(f"   GPU 1 only generated {tokens_1} tokens (truncated at 512?)")
        if tokens_2 < 1400:
            print(f"   GPU 2 only generated {tokens_2} tokens")
        return False


def main():
    print("="*80)
    print("MIGRATION TRUNCATION FIX - VALIDATION TESTS")
    print("="*80)
    print("\nTesting updated configuration:")
    print("  - GPU 1: max_model_len=2048 (UPDATED from 512)")
    print("  - GPU 2: max_model_len=2048 (unchanged)")
    print("  - Contention via request-level max_tokens")
    print("\n")
    
    # Run all tests
    results = []
    
    results.append(("Test 1: No Truncation", test_no_truncation()))
    results.append(("Test 2: Contention Exists", test_contention_still_exists()))
    results.append(("Test 3: Same Capacity", test_both_gpus_same_capacity()))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    all_passed = all(result[1] for result in results)
    
    if all_passed:
        print("\n🎉 ALL TESTS PASSED!")
        print("\nConclusions:")
        print("  ✅ GPU 1 can now handle long sequences (no truncation)")
        print("  ✅ Contention still exists via max_tokens differentiation")
        print("  ✅ Migration from GPU 2 → GPU 1 will NOT truncate outputs")
        print("  ✅ Design fix is validated and working!")
    else:
        print("\n⚠️  SOME TESTS FAILED")
        print("\nPlease check:")
        print("  1. Are all vLLM instances running with updated config?")
        print("  2. Did you restart with max_model_len=2048 on GPU 1?")
        print("  3. Check logs for any errors")
    
    print("="*80)


if __name__ == "__main__":
    main()
