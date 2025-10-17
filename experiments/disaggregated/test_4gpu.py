#!/usr/bin/env python3
"""
Full 4-GPU disaggregated system test: 1 prefill + 3 decode GPUs.

Strategy: Load models sequentially with explicit GPU placement and
lower memory utilization to avoid OOM.
"""

import sys
import os
import time
import logging
from pathlib import Path
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.disaggregated.request import Request
from src.disaggregated.prefill_cluster import PrefillCluster
from src.disaggregated.decode_cluster import DecodeCluster
from src.disaggregated.router import create_router
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)
logger = logging.getLogger(__name__)


def create_test_requests(num_requests: int = 12) -> list:
    """Create synthetic test requests with varying input/output lengths"""
    prompts = [
        # Short inputs, short outputs
        "Hi!",
        "Hello there",
        "What's up?",
        # Medium inputs, medium outputs
        "Can you explain what machine learning is?",
        "Tell me about neural networks and how they work.",
        "What are the benefits of using Python for data science?",
        # Longer inputs, longer outputs
        "Explain the concept of distributed systems and how they handle fault tolerance.",
        "Describe the architecture of a modern web application including frontend, backend, and database layers.",
        "What are the key differences between supervised and unsupervised learning in machine learning?",
        # Mix
        "Quick question: how does recursion work?",
        "Give me a brief overview of cloud computing.",
        "Explain quantum computing in simple terms.",
    ]
    
    # Simulated ground truth output lengths (from a dataset)
    output_lengths = [10, 15, 12, 40, 50, 45, 80, 90, 85, 35, 30, 60]
    
    requests = []
    for i in range(min(num_requests, len(prompts))):
        req = Request(
            request_id=f"req_{i:03d}",
            prompt=prompts[i],
            max_tokens=100,
            temperature=0.7,
            top_p=0.9,
            ground_truth_output_tokens=output_lengths[i],
        )
        req.mark_arrived()
        requests.append(req)
    
    return requests


def test_4gpu_system(router_type: str = "load_aware"):
    """Test full 4-GPU disaggregated system"""
    logger.info("="*70)
    logger.info("DISAGGREGATED PREFILL/DECODE SYSTEM - 4 GPUs")
    logger.info("="*70)
    logger.info(f"Router strategy: {router_type}")
    logger.info("")
    
    model_name = "microsoft/DialoGPT-small"
    
    # Lower memory utilization to fit all 4 models
    # Each model needs ~0.24 GB, plus KV cache
    # At 0.25 util: 79.18 * 0.25 = ~20 GB per GPU (should be safe)
    gpu_mem_util = 0.25
    
    # Step 1: Initialize prefill cluster
    logger.info("1. Initializing Prefill Cluster (GPU 0)...")
    logger.info("-" * 70)
    torch.cuda.empty_cache()  # Clear any cached memory
    
    prefill = PrefillCluster(
        gpu_id=0,
        model_name=model_name,
        gpu_memory_utilization=gpu_mem_util,
    )
    logger.info(f"   ✓ Prefill cluster ready on GPU 0")
    logger.info("")
    
    # Step 2: Initialize decode cluster (3 GPUs)
    logger.info("2. Initializing Decode Cluster (GPUs 1, 2, 3)...")
    logger.info("-" * 70)
    
    # Load one GPU at a time to avoid OOM
    decode = DecodeCluster(
        gpu_ids=[1, 2, 3],
        model_name=model_name,
        gpu_memory_utilization=gpu_mem_util,
    )
    logger.info(f"   ✓ Decode cluster ready with {len(decode.gpus)} GPUs")
    logger.info("")
    
    # Step 3: Create router
    router = create_router(router_type, num_gpus=3)
    logger.info(f"3. Router: {router.name}")
    logger.info("")
    
    # Step 4: Create test requests
    logger.info("4. Creating test workload...")
    logger.info("-" * 70)
    requests = create_test_requests(num_requests=12)
    logger.info(f"   Created {len(requests)} test requests")
    
    # Show distribution
    input_lens = [len(r.prompt.split()) for r in requests]
    output_lens = [r.ground_truth_output_tokens for r in requests]
    logger.info(f"   Input lengths: min={min(input_lens)}, max={max(input_lens)}, mean={np.mean(input_lens):.1f}")
    logger.info(f"   Output lengths: min={min(output_lens)}, max={max(output_lens)}, mean={np.mean(output_lens):.1f}")
    logger.info("")
    
    # Step 5: Prefill phase
    logger.info("5. Prefill Phase (processing prompts)...")
    logger.info("-" * 70)
    prefill_start = time.time()
    
    for i, req in enumerate(requests):
        prefill.process_request(req)
        logger.info(
            f"   [{i+1:2d}/{len(requests)}] {req.request_id}: "
            f"{req.input_tokens:3d} tokens, {req.prefill_latency:.3f}s"
        )
    
    prefill_total = time.time() - prefill_start
    logger.info(f"   Prefill complete: {prefill_total:.2f}s total")
    logger.info("")
    
    # Step 6: Routing phase
    logger.info("6. Routing Phase (assigning to decode GPUs)...")
    logger.info("-" * 70)
    
    for req in requests:
        gpu_id = router.route(req, decode)
        req.mark_routed(gpu_id)
        decode.route_and_add(req, gpu_id)
        
        logger.info(
            f"   {req.request_id} → GPU {gpu_id+1} "
            f"(load: {decode.gpus[gpu_id].get_total_load():4d} tokens)"
        )
    
    # Show final queue state
    logger.info("")
    logger.info("   Decode GPU queue state:")
    for i, gpu in enumerate(decode.gpus):
        logger.info(
            f"     GPU {i+1}: queue_depth={gpu.get_queue_depth():2d}, "
            f"total_load={gpu.get_total_load():4d} tokens"
        )
    logger.info("")
    
    # Step 7: Decode phase
    logger.info("7. Decode Phase (generating tokens)...")
    logger.info("-" * 70)
    decode_start = time.time()
    
    import asyncio
    asyncio.run(decode.process_all())
    
    decode_total = time.time() - decode_start
    logger.info(f"   Decode complete: {decode_total:.2f}s total")
    logger.info("")
    
    # Step 8: Results and analysis
    logger.info("8. Results & Metrics")
    logger.info("="*70)
    
    # Per-request results
    logger.info("\nPer-Request Metrics:")
    logger.info("-" * 70)
    logger.info(f"{'ID':<10} {'GPU':<5} {'TTFT':>8} {'TBT':>8} {'E2E':>8} {'Tokens':>7}")
    logger.info("-" * 70)
    
    for req in requests:
        logger.info(
            f"{req.request_id:<10} "
            f"GPU{req.assigned_decode_gpu_id+1:<4} "
            f"{req.ttft:>7.3f}s "
            f"{req.tbt_mean:>7.4f}s " if req.tbt_mean else f"{'N/A':>8} "
            f"{req.e2e_latency:>7.3f}s "
            f"{req.generated_tokens:>7}"
        )
    
    # Aggregate statistics
    logger.info("")
    logger.info("Aggregate Statistics:")
    logger.info("-" * 70)
    
    # Prefill stats
    prefill_stats = prefill.get_stats()
    logger.info("Prefill Cluster:")
    logger.info(f"  Requests:     {prefill_stats['total_requests']}")
    logger.info(f"  Input tokens: {prefill_stats['total_input_tokens']}")
    logger.info(f"  Avg latency:  {prefill_stats.get('avg_prefill_latency', 0):.3f}s")
    logger.info(f"  Throughput:   {prefill_stats.get('prefill_throughput_tokens_per_sec', 0):.1f} tokens/s")
    
    # Decode stats
    cluster_stats = decode.get_cluster_stats()
    logger.info(f"\nDecode Cluster ({len(decode.gpus)} GPUs):")
    logger.info(f"  Total requests: {cluster_stats['total_requests']}")
    logger.info(f"  Total tokens:   {cluster_stats['total_tokens_generated']}")
    logger.info(f"  Throughput:     {cluster_stats['cluster_throughput_tokens_per_sec']:.1f} tokens/s")
    
    logger.info("\n  Per-GPU breakdown:")
    for gpu_stats in cluster_stats['gpu_stats']:
        logger.info(
            f"    GPU {gpu_stats['gpu_id']+1}: "
            f"{gpu_stats['total_requests']:2d} requests, "
            f"{gpu_stats['total_tokens_generated']:4d} tokens, "
            f"{gpu_stats.get('decode_throughput_tokens_per_sec', 0):5.1f} tok/s"
        )
    
    # Latency distribution
    ttfts = [r.ttft for r in requests if r.ttft]
    tbts = [r.tbt_mean for r in requests if r.tbt_mean]
    tbt_p95s = [r.tbt_p95 for r in requests if r.tbt_p95]
    e2e_latencies = [r.e2e_latency for r in requests if r.e2e_latency]
    
    if ttfts:
        logger.info("\nLatency Distribution:")
        logger.info(f"  TTFT:    mean={np.mean(ttfts):.3f}s, p50={np.percentile(ttfts, 50):.3f}s, p95={np.percentile(ttfts, 95):.3f}s")
        if tbts:
            logger.info(f"  TBT:     mean={np.mean(tbts):.4f}s, p50={np.percentile(tbts, 50):.4f}s, p95={np.mean(tbt_p95s):.4f}s")
        logger.info(f"  E2E:     mean={np.mean(e2e_latencies):.3f}s, p50={np.percentile(e2e_latencies, 50):.3f}s, p95={np.percentile(e2e_latencies, 95):.3f}s")
    
    # Load balancing analysis
    requests_per_gpu = [gpu_stats['total_requests'] for gpu_stats in cluster_stats['gpu_stats']]
    tokens_per_gpu = [gpu_stats['total_tokens_generated'] for gpu_stats in cluster_stats['gpu_stats']]
    
    logger.info("\nLoad Balancing:")
    logger.info(f"  Requests per GPU: {requests_per_gpu} (std={np.std(requests_per_gpu):.2f})")
    logger.info(f"  Tokens per GPU:   {tokens_per_gpu} (std={np.std(tokens_per_gpu):.2f})")
    
    # Routing decisions summary
    logger.info(f"\nRouter ({router.name}):")
    logger.info(f"  Total routed: {router.total_routed}")
    
    logger.info("")
    logger.info("="*70)
    logger.info("✅ 4-GPU TEST COMPLETE")
    logger.info("="*70)
    
    return requests, prefill_stats, cluster_stats


if __name__ == "__main__":
    import sys
    
    # Allow router type as command-line argument
    router_type = sys.argv[1] if len(sys.argv) > 1 else "load_aware"
    
    if router_type not in ["input_length", "load_aware", "oracle", "round_robin"]:
        logger.error(f"Unknown router: {router_type}")
        logger.error("Valid options: input_length, load_aware, oracle, round_robin")
        sys.exit(1)
    
    test_4gpu_system(router_type=router_type)
