#!/usr/bin/env python3
"""
Test contention with current opt-125m setup
Using temperature=1.0 and different stop conditions to force longer generation
"""

import requests
import time

DECODE_A_URL = "http://127.0.0.1:8001"
DECODE_B_URL = "http://127.0.0.1:8002"

def test_contention_with_forced_generation():
    """
    Force longer generation by:
    - Using higher temperature
    - Disabling early stopping
    - Using prompts that encourage continuation
    """
    print("="*80)
    print("CONTENTION TEST - Forced Long Generation")
    print("="*80)
    
    # Use a prompt that encourages continuation
    prompt = """Write a detailed story about a space adventure. The story should have multiple chapters and be at least 500 words long. Chapter 1:"""
    
    # Test GPU 1 with short output
    print(f"\n[GPU 1 - Short Output Test]")
    print(f"  max_tokens: 200")
    
    payload_short = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": 200,
        "temperature": 1.0,  # Higher temperature for more variety
        "top_p": 0.95,
        "stream": False
    }
    
    start_a = time.time()
    response_a = requests.post(f"{DECODE_A_URL}/v1/completions", json=payload_short, timeout=60)
    time_a = time.time() - start_a
    
    if response_a.status_code == 200:
        result_a = response_a.json()
        tokens_a = result_a["usage"]["completion_tokens"]
        finish_a = result_a["choices"][0]["finish_reason"]
        print(f"  ✓ Generated: {tokens_a} tokens in {time_a:.2f}s")
        print(f"  Finish reason: {finish_a}")
        print(f"  Output preview: {result_a['choices'][0]['text'][:100]}...")
    else:
        print(f"  ✗ Failed: {response_a.status_code}")
        return
    
    # Test GPU 2 with long output
    print(f"\n[GPU 2 - Long Output Test]")
    print(f"  max_tokens: 2000")
    
    payload_long = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": 2000,
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": False
    }
    
    start_b = time.time()
    response_b = requests.post(f"{DECODE_B_URL}/v1/completions", json=payload_long, timeout=120)
    time_b = time.time() - start_b
    
    if response_b.status_code == 200:
        result_b = response_b.json()
        tokens_b = result_b["usage"]["completion_tokens"]
        finish_b = result_b["choices"][0]["finish_reason"]
        print(f"  ✓ Generated: {tokens_b} tokens in {time_b:.2f}s")
        print(f"  Finish reason: {finish_b}")
        print(f"  Output preview: {result_b['choices'][0]['text'][:100]}...")
    else:
        print(f"  ✗ Failed: {response_b.status_code}")
        return
    
    # Analysis
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"GPU 1 (short): {tokens_a:4d} tokens in {time_a:5.2f}s | {tokens_a/time_a:6.1f} tok/s")
    print(f"GPU 2 (long):  {tokens_b:4d} tokens in {time_b:5.2f}s | {tokens_b/time_b:6.1f} tok/s")
    print(f"\nLatency ratio: {time_b/time_a:.2f}x slower")
    print(f"Token ratio:   {tokens_b/tokens_a:.2f}x more tokens")
    
    # Calculate what would happen with alternating assignment
    print(f"\n{'='*80}")
    print(f"CONTENTION ANALYSIS")
    print(f"{'='*80}")
    print(f"\nScenario: 10 requests alternating between GPUs")
    print(f"  - 5 requests to GPU 1 (200 tokens each)")
    print(f"  - 5 requests to GPU 2 (2000 tokens each)")
    print(f"\nExpected completion times:")
    print(f"  GPU 1: {5 * time_a:.1f}s (finishes all 5 requests)")
    print(f"  GPU 2: {5 * time_b:.1f}s (still processing...)")
    print(f"\nGPU 2 stragglers: {5} requests")
    print(f"Avg straggler age: {(5 * time_b - 5 * time_a) / 5:.1f}s")
    
    if time_b > time_a * 3:
        print(f"\n✅ SUFFICIENT CONTENTION for testing migration")
        print(f"   GPU 2 is {time_b/time_a:.1f}x slower - this creates clear stragglers")
    else:
        print(f"\n⚠️  Limited contention ({time_b/time_a:.1f}x)")
        print(f"   Still usable for testing, but difference is small")


def test_concurrent_load():
    """
    Test with multiple concurrent requests to simulate real load
    """
    print(f"\n{'='*80}")
    print(f"CONCURRENT LOAD TEST")
    print(f"{'='*80}")
    
    import concurrent.futures
    
    prompt = "Once upon a time in a galaxy far away"
    
    def send_short_request(idx):
        start = time.time()
        response = requests.post(
            f"{DECODE_A_URL}/v1/completions",
            json={
                "model": "facebook/opt-125m",
                "prompt": prompt,
                "max_tokens": 200,
                "temperature": 1.0,
            },
            timeout=60
        )
        elapsed = time.time() - start
        if response.status_code == 200:
            tokens = response.json()["usage"]["completion_tokens"]
            return ("GPU1", idx, tokens, elapsed)
        return ("GPU1", idx, 0, elapsed)
    
    def send_long_request(idx):
        start = time.time()
        response = requests.post(
            f"{DECODE_B_URL}/v1/completions",
            json={
                "model": "facebook/opt-125m",
                "prompt": prompt,
                "max_tokens": 2000,
                "temperature": 1.0,
            },
            timeout=120
        )
        elapsed = time.time() - start
        if response.status_code == 200:
            tokens = response.json()["usage"]["completion_tokens"]
            return ("GPU2", idx, tokens, elapsed)
        return ("GPU2", idx, 0, elapsed)
    
    print(f"\nSending 3 concurrent requests to each GPU...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = []
        for i in range(3):
            futures.append(executor.submit(send_short_request, i))
            futures.append(executor.submit(send_long_request, i))
        
        results = [f.result() for f in concurrent.futures.as_completed(futures)]
    
    # Sort by completion time
    results_sorted = sorted(results, key=lambda x: x[3])
    
    print(f"\n{'GPU':<6} {'Req':<4} {'Tokens':<8} {'Latency':<10}")
    print(f"{'-'*30}")
    for gpu, idx, tokens, latency in results_sorted:
        print(f"{gpu:<6} {idx:<4} {tokens:<8} {latency:>6.2f}s")
    
    gpu1_times = [r[3] for r in results if r[0] == "GPU1"]
    gpu2_times = [r[3] for r in results if r[0] == "GPU2"]
    
    print(f"\n{'='*80}")
    print(f"CONCURRENT RESULTS")
    print(f"{'='*80}")
    print(f"GPU 1 avg latency: {sum(gpu1_times)/len(gpu1_times):.2f}s")
    print(f"GPU 2 avg latency: {sum(gpu2_times)/len(gpu2_times):.2f}s")
    print(f"Ratio: {(sum(gpu2_times)/len(gpu2_times))/(sum(gpu1_times)/len(gpu1_times)):.2f}x")
    
    print(f"\nQueue behavior:")
    print(f"  GPU 1 finished all requests by: {max(gpu1_times):.2f}s")
    print(f"  GPU 2 finished all requests by: {max(gpu2_times):.2f}s")
    print(f"  GPU 2 stragglers delayed by: {max(gpu2_times) - max(gpu1_times):.2f}s")


if __name__ == "__main__":
    test_contention_with_forced_generation()
    test_concurrent_load()
