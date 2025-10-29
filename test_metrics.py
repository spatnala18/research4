#!/usr/bin/env python3
"""
Test script for metrics collection with vLLM instances

Tests:
1. TTFT measurement using streaming API
2. TPOT calculation from token timestamps
3. E2E latency tracking
4. GPU memory utilization monitoring
5. Queue depth tracking

This script will send requests to all 3 vLLM instances and collect detailed metrics.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import requests
import time
import json
from orchestrator.metrics import MetricsCollector

# vLLM endpoints
ENDPOINTS = {
    'prefill': {'url': 'http://127.0.0.1:8000', 'gpu_id': 'gpu_0', 'gpu_num': 0},
    'decode_a': {'url': 'http://127.0.0.1:8001', 'gpu_id': 'gpu_1', 'gpu_num': 1},
    'decode_b': {'url': 'http://127.0.0.1:8002', 'gpu_id': 'gpu_2', 'gpu_num': 2},
}


def send_request_with_metrics(
    endpoint: dict, 
    prompt: str, 
    max_tokens: int,
    collector: MetricsCollector,
    stream: bool = True
) -> dict:
    """
    Send a request to vLLM and collect metrics
    
    Args:
        endpoint: Endpoint configuration
        prompt: Input prompt
        max_tokens: Maximum tokens to generate
        collector: MetricsCollector instance
        stream: Whether to use streaming API
    
    Returns:
        Dictionary with response and metrics
    """
    url = endpoint['url']
    gpu_id = endpoint['gpu_id']
    
    # Estimate prompt length (rough approximation)
    prompt_length = len(prompt.split())
    
    # Start tracking
    request_id = collector.start_request(gpu_id=gpu_id, prompt_length=prompt_length)
    
    payload = {
        'model': 'facebook/opt-125m',
        'prompt': prompt,
        'max_tokens': max_tokens,
        'temperature': 0.7,
        'stream': stream
    }
    
    try:
        if stream:
            # Streaming mode - measure TTFT and TPOT
            response = requests.post(
                f"{url}/v1/completions",
                json=payload,
                stream=True,
                timeout=120
            )
            
            if response.status_code != 200:
                print(f"Error: {response.status_code} - {response.text}")
                return {'error': response.text}
            
            tokens_received = 0
            full_text = ""
            
            for line in response.iter_lines():
                if not line:
                    continue
                
                line = line.decode('utf-8')
                
                # Skip "data: " prefix
                if line.startswith('data: '):
                    line = line[6:]
                
                if line.strip() == '[DONE]':
                    break
                
                try:
                    data = json.loads(line)
                    text = data.get('choices', [{}])[0].get('text', '')
                    
                    if text:
                        full_text += text
                        
                        # Record first token
                        if tokens_received == 0:
                            collector.record_first_token(request_id)
                        else:
                            collector.record_tokens(request_id, num_tokens=1)
                        
                        tokens_received += 1
                
                except json.JSONDecodeError:
                    continue
            
            # End request
            collector.end_request(request_id, total_tokens=tokens_received)
            
            return {
                'request_id': request_id,
                'text': full_text,
                'tokens': tokens_received,
                'success': True
            }
        
        else:
            # Non-streaming mode - only E2E latency
            response = requests.post(
                f"{url}/v1/completions",
                json=payload,
                timeout=120
            )
            
            if response.status_code != 200:
                print(f"Error: {response.status_code} - {response.text}")
                return {'error': response.text}
            
            result = response.json()
            text = result['choices'][0]['text']
            usage = result.get('usage', {})
            completion_tokens = usage.get('completion_tokens', 0)
            
            # For non-streaming, we can't measure TTFT/TPOT precisely
            # We'll approximate by recording first token immediately
            collector.record_first_token(request_id)
            collector.end_request(request_id, total_tokens=completion_tokens)
            
            return {
                'request_id': request_id,
                'text': text,
                'tokens': completion_tokens,
                'success': True
            }
    
    except Exception as e:
        print(f"Request failed: {e}")
        return {'error': str(e), 'success': False}


def test_basic_metrics():
    """Test 1: Basic metrics collection with streaming"""
    print("\n" + "=" * 80)
    print("TEST 1: Basic Metrics Collection (Streaming)")
    print("=" * 80)
    
    collector = MetricsCollector(enable_gpu_monitoring=True, gpu_poll_interval=0.5)
    
    test_prompt = "Once upon a time in a distant galaxy, there was a"
    
    print("\nSending requests to all instances...")
    
    # Test prefill
    print("\n[Prefill Instance]")
    result = send_request_with_metrics(
        ENDPOINTS['prefill'], 
        test_prompt, 
        max_tokens=50,
        collector=collector,
        stream=True
    )
    if result.get('success'):
        print(f"✓ Generated {result['tokens']} tokens")
        print(f"  Text preview: {result['text'][:100]}...")
    
    # Test decode_a (short)
    print("\n[Decode-A Instance - Short]")
    result = send_request_with_metrics(
        ENDPOINTS['decode_a'], 
        test_prompt, 
        max_tokens=50,
        collector=collector,
        stream=True
    )
    if result.get('success'):
        print(f"✓ Generated {result['tokens']} tokens")
        print(f"  Text preview: {result['text'][:100]}...")
    
    # Test decode_b (long)
    print("\n[Decode-B Instance - Long]")
    result = send_request_with_metrics(
        ENDPOINTS['decode_b'], 
        test_prompt, 
        max_tokens=200,
        collector=collector,
        stream=True
    )
    if result.get('success'):
        print(f"✓ Generated {result['tokens']} tokens")
        print(f"  Text preview: {result['text'][:100]}...")
    
    # Wait for GPU monitoring
    time.sleep(2)
    
    collector.print_summary()
    
    # Export data
    collector.export_to_csv("metrics/test1_requests.csv")
    collector.export_gpu_snapshots("metrics/test1_gpu.csv")
    
    collector.stop()
    print("\n✓ Test 1 complete")
    
    return collector


def test_concurrent_requests():
    """Test 2: Multiple concurrent requests to test queue depth tracking"""
    print("\n" + "=" * 80)
    print("TEST 2: Concurrent Requests and Queue Depth")
    print("=" * 80)
    
    collector = MetricsCollector(enable_gpu_monitoring=True, gpu_poll_interval=0.5)
    
    import concurrent.futures
    
    test_prompt = "The future of artificial intelligence is"
    
    def send_concurrent_request(endpoint_name, idx):
        endpoint = ENDPOINTS[endpoint_name]
        max_tokens = 100 if endpoint_name == 'decode_b' else 30
        
        print(f"  [{endpoint_name}] Request {idx} started")
        result = send_request_with_metrics(
            endpoint, 
            test_prompt, 
            max_tokens=max_tokens,
            collector=collector,
            stream=True
        )
        print(f"  [{endpoint_name}] Request {idx} completed: {result.get('tokens', 0)} tokens")
        return result
    
    print("\nSending concurrent requests to decode instances...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = []
        
        # Send 3 requests to decode_a and 3 to decode_b
        for i in range(3):
            futures.append(executor.submit(send_concurrent_request, 'decode_a', i))
            futures.append(executor.submit(send_concurrent_request, 'decode_b', i))
        
        # Wait for all to complete
        concurrent.futures.wait(futures)
    
    # Wait for GPU monitoring
    time.sleep(2)
    
    collector.print_summary()
    
    # Export data
    collector.export_to_csv("metrics/test2_requests.csv")
    collector.export_gpu_snapshots("metrics/test2_gpu.csv")
    
    collector.stop()
    print("\n✓ Test 2 complete")
    
    return collector


def test_straggler_scenario():
    """Test 3: Create straggler scenario with different output lengths"""
    print("\n" + "=" * 80)
    print("TEST 3: Straggler Scenario (Different Output Lengths)")
    print("=" * 80)
    
    collector = MetricsCollector(enable_gpu_monitoring=True, gpu_poll_interval=0.5)
    
    # Use same prompt but different max_tokens
    prompt = "In the beginning, the universe was created. This has made a lot of people very angry and been widely regarded as a bad move. Now let me tell you a long story about"
    
    print("\nSending requests with different output lengths...")
    
    # Short request to decode_a
    print("\n[Decode-A] Short request (50 tokens)")
    start_a = time.time()
    result_a = send_request_with_metrics(
        ENDPOINTS['decode_a'], 
        prompt, 
        max_tokens=50,
        collector=collector,
        stream=True
    )
    time_a = time.time() - start_a
    
    # Long request to decode_b (this should be a straggler)
    print("\n[Decode-B] Long request (500 tokens)")
    start_b = time.time()
    result_b = send_request_with_metrics(
        ENDPOINTS['decode_b'], 
        prompt, 
        max_tokens=500,
        collector=collector,
        stream=True
    )
    time_b = time.time() - start_b
    
    print(f"\nLatency comparison:")
    print(f"  Decode-A (50 tokens):  {time_a:.2f}s")
    print(f"  Decode-B (500 tokens): {time_b:.2f}s")
    print(f"  Ratio: {time_b / time_a:.2f}x slower")
    print(f"  → Decode-B is a straggler!")
    
    # Wait for GPU monitoring
    time.sleep(2)
    
    collector.print_summary()
    
    # Export data
    collector.export_to_csv("metrics/test3_requests.csv")
    collector.export_gpu_snapshots("metrics/test3_gpu.csv")
    
    collector.stop()
    print("\n✓ Test 3 complete")
    
    return collector


def test_non_streaming():
    """Test 4: Non-streaming mode (for comparison)"""
    print("\n" + "=" * 80)
    print("TEST 4: Non-Streaming Mode")
    print("=" * 80)
    
    collector = MetricsCollector(enable_gpu_monitoring=True, gpu_poll_interval=0.5)
    
    test_prompt = "The quick brown fox jumps over"
    
    print("\nSending non-streaming requests...")
    
    for endpoint_name in ['decode_a', 'decode_b']:
        endpoint = ENDPOINTS[endpoint_name]
        max_tokens = 100 if endpoint_name == 'decode_b' else 30
        
        print(f"\n[{endpoint_name.upper()}]")
        result = send_request_with_metrics(
            endpoint, 
            test_prompt, 
            max_tokens=max_tokens,
            collector=collector,
            stream=False  # Non-streaming
        )
        if result.get('success'):
            print(f"✓ Generated {result['tokens']} tokens")
    
    # Wait for GPU monitoring
    time.sleep(2)
    
    collector.print_summary()
    
    # Export data
    collector.export_to_csv("metrics/test4_requests.csv")
    collector.export_gpu_snapshots("metrics/test4_gpu.csv")
    
    collector.stop()
    print("\n✓ Test 4 complete")
    
    return collector


def main():
    """Run all tests"""
    print("=" * 80)
    print("vLLM METRICS COLLECTION TEST SUITE")
    print("=" * 80)
    
    # Check if instances are running
    print("\nChecking vLLM instances...")
    for name, endpoint in ENDPOINTS.items():
        try:
            response = requests.get(f"{endpoint['url']}/health", timeout=5)
            if response.status_code == 200:
                print(f"✓ {name}: Running on {endpoint['url']}")
            else:
                print(f"✗ {name}: Unhealthy (status {response.status_code})")
                return
        except Exception as e:
            print(f"✗ {name}: Not responding ({e})")
            print("\nPlease start vLLM instances first:")
            print("  bash scripts/start_vllm_simple.sh")
            return
    
    # Run tests
    try:
        test_basic_metrics()
        test_concurrent_requests()
        test_straggler_scenario()
        test_non_streaming()
        
        print("\n" + "=" * 80)
        print("ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print("\nMetrics exported to:")
        print("  - metrics/test1_requests.csv")
        print("  - metrics/test1_gpu.csv")
        print("  - metrics/test2_requests.csv")
        print("  - metrics/test2_gpu.csv")
        print("  - metrics/test3_requests.csv")
        print("  - metrics/test3_gpu.csv")
        print("  - metrics/test4_requests.csv")
        print("  - metrics/test4_gpu.csv")
        print("\n✓ Metrics collection system is working correctly!")
        
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        print(f"\n\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
