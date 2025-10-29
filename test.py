#!/usr/bin/env python3
"""
Demo script for running disaggregated Prefill-Decode (PD) with vLLM.

This demonstrates how to set up and use vLLM's disaggregated serving architecture
where prefill and decode stages run on separate instances for better efficiency.

Requirements:
- vllm >= 0.6.0 (tested with 0.11.0)
- Multiple GPU instances or processes (can simulate with different ports)

Install dependencies:
    pip install -r requirements.txt

requirements.txt:
    vllm>=0.6.0
    openai>=1.0.0
    ray>=2.9.0
"""

import asyncio
import time
from typing import List, Dict
import argparse


def start_prefill_instance(
    model_name: str = "facebook/opt-125m",
    host: str = "localhost",
    port: int = 8100,
    transfer_host: str = "localhost",
    transfer_port: int = 8200,
):
    """
    Start the prefill instance.
    
    Command to run in terminal:
    
    vllm serve {model_name} \\
        --host {host} \\
        --port {port} \\
        --disable-log-requests \\
        --max-model-len 4096 \\
        --distributed-executor-backend ray \\
        --disaggregated-prefill \\
        --kv-transfer-config '{{
            "kv_connector": "PyNcclConnector",
            "kv_role": "producer",
            "kv_rank": 0,
            "kv_parallel_size": 2,
            "kv_buffer_size": 5e9
        }}'
    """
    print(f"""
=== Prefill Instance Configuration ===
Model: {model_name}
API Endpoint: http://{host}:{port}
Role: Prefill (KV Producer)

To start the prefill instance, run:

vllm serve {model_name} \\
    --host {host} \\
    --port {port} \\
    --disable-log-requests \\
    --max-model-len 4096 \\
    --distributed-executor-backend ray \\
    --disaggregated-prefill \\
    --kv-transfer-config '{{"kv_connector": "PyNcclConnector", "kv_role": "producer", "kv_rank": 0, "kv_parallel_size": 2, "kv_buffer_size": 5e9}}'
    """)


def start_decode_instance(
    model_name: str = "facebook/opt-125m",
    host: str = "localhost",
    port: int = 8101,
    transfer_host: str = "localhost",
    transfer_port: int = 8200,
):
    """
    Start the decode instance.
    
    Command to run in terminal:
    
    vllm serve {model_name} \\
        --host {host} \\
        --port {port} \\
        --disable-log-requests \\
        --max-model-len 4096 \\
        --distributed-executor-backend ray \\
        --kv-transfer-config '{{
            "kv_connector": "PyNcclConnector",
            "kv_role": "consumer",
            "kv_rank": 1,
            "kv_parallel_size": 2,
            "kv_buffer_size": 5e9
        }}'
    """
    print(f"""
=== Decode Instance Configuration ===
Model: {model_name}
API Endpoint: http://{host}:{port}
Role: Decode (KV Consumer)

To start the decode instance, run:

vllm serve {model_name} \\
    --host {host} \\
    --port {port} \\
    --disable-log-requests \\
    --max-model-len 4096 \\
    --distributed-executor-backend ray \\
    --kv-transfer-config '{{"kv_connector": "PyNcclConnector", "kv_role": "consumer", "kv_rank": 1, "kv_parallel_size": 2, "kv_buffer_size": 5e9}}'
    """)


async def test_disaggregated_serving(
    prefill_url: str = "http://localhost:8100",
    decode_url: str = "http://localhost:8101",
):
    """Test the disaggregated serving setup with sample requests."""
    try:
        from openai import AsyncOpenAI
    except ImportError:
        print("Error: openai package required. Install with: pip install openai")
        return

    # Create clients for both instances
    prefill_client = AsyncOpenAI(
        base_url=f"{prefill_url}/v1",
        api_key="dummy"  # vLLM doesn't require real API key
    )
    
    decode_client = AsyncOpenAI(
        base_url=f"{decode_url}/v1",
        api_key="dummy"
    )

    print("\n=== Testing Disaggregated Prefill-Decode ===\n")

    # Test prompts
    prompts = [
        "Explain the concept of machine learning in simple terms:",
        "Write a short poem about the ocean:",
        "What are the benefits of distributed systems?",
    ]

    # Send requests to prefill instance (which handles routing to decode)
    tasks = []
    for i, prompt in enumerate(prompts):
        print(f"Request {i+1}: {prompt[:50]}...")
        task = generate_text(prefill_client, prompt, request_id=f"req_{i}")
        tasks.append(task)

    # Execute all requests concurrently
    start_time = time.time()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    end_time = time.time()

    # Display results
    print(f"\n=== Results (Total time: {end_time - start_time:.2f}s) ===\n")
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"Request {i+1} failed: {result}")
        else:
            print(f"Request {i+1}:")
            print(f"  Prompt: {prompts[i][:50]}...")
            print(f"  Response: {result['text'][:100]}...")
            print(f"  Tokens: {result['tokens']}")
            print(f"  Time: {result['time']:.2f}s")
            print()


async def generate_text(client: "AsyncOpenAI", prompt: str, request_id: str) -> Dict:
    """Generate text using the OpenAI-compatible API."""
    start = time.time()
    
    response = await client.completions.create(
        model="facebook/opt-125m",  # Should match the model being served
        prompt=prompt,
        max_tokens=100,
        temperature=0.7,
        extra_body={"request_id": request_id}
    )
    
    end = time.time()
    
    return {
        "text": response.choices[0].text,
        "tokens": response.usage.completion_tokens,
        "time": end - start
    }


def print_architecture_info():
    """Print information about disaggregated PD architecture."""
    print("""
╔══════════════════════════════════════════════════════════════════╗
║         vLLM Disaggregated Prefill-Decode Architecture          ║
╚══════════════════════════════════════════════════════════════════╝

┌─────────────────┐         KV Cache Transfer        ┌─────────────────┐
│                 │ ─────────────────────────────────>│                 │
│  Prefill Node   │         (via NCCL)               │  Decode Node    │
│  (Producer)     │ <─────────────────────────────────│  (Consumer)     │
│                 │                                   │                 │
└─────────────────┘                                   └─────────────────┘
      ↑                                                       ↓
      │                                                       │
   Input Tokens                                         Output Tokens
   (Heavy compute)                                      (Autoregressive)

Benefits:
• Resource Efficiency: Separate GPU resources for prefill vs decode
• Better Throughput: Prefill optimized for batch processing, decode for latency
• Scalability: Independent scaling of prefill and decode capacity
• Cost Optimization: Different instance types for different workload characteristics

Key Parameters:
• kv_connector: PyNcclConnector (uses NCCL for fast GPU-GPU transfer)
• kv_role: kv_producer (prefill), kv_consumer (decode), or kv_both
• kv_rank: Unique rank in the KV transfer group
• kv_parallel_size: Total number of nodes in disaggregated setup
• kv_buffer_size: Size of KV cache transfer buffer
    """)


def main():
    parser = argparse.ArgumentParser(
        description="vLLM Disaggregated Prefill-Decode Demo"
    )
    parser.add_argument(
        "--mode",
        choices=["info", "config", "test"],
        default="info",
        help="Mode: info (show architecture), config (show startup commands), test (run test client)"
    )
    parser.add_argument(
        "--model",
        default="facebook/opt-125m",
        help="Model name to use"
    )
    parser.add_argument(
        "--prefill-url",
        default="http://localhost:8100",
        help="Prefill instance URL"
    )
    parser.add_argument(
        "--decode-url",
        default="http://localhost:8101",
        help="Decode instance URL"
    )

    args = parser.parse_args()

    if args.mode == "info":
        print_architecture_info()
    
    elif args.mode == "config":
        print("\n" + "="*70)
        print("STEP 1: Start Prefill Instance")
        print("="*70)
        start_prefill_instance(model_name=args.model)
        
        print("\n" + "="*70)
        print("STEP 2: Start Decode Instance")
        print("="*70)
        start_decode_instance(model_name=args.model)
        
        print("\n" + "="*70)
        print("STEP 3: Test the Setup")
        print("="*70)
        print(f"\nOnce both instances are running, test with:")
        print(f"python {__file__} --mode test\n")
    
    elif args.mode == "test":
        print("Starting test client...")
        asyncio.run(test_disaggregated_serving(
            prefill_url=args.prefill_url,
            decode_url=args.decode_url
        ))


if __name__ == "__main__":
    main()