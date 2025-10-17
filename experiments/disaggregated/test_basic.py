#!/usr/bin/env python3
"""
Simple test script for disaggregated prefill/decode system.

This script tests the basic functionality with a few synthetic requests
before we add ShareGPT dataset and full experiment infrastructure.
"""

import sys
import os
import time
import yaml
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.disaggregated.request import Request
from src.disaggregated.prefill_cluster import PrefillCluster
from src.disaggregated.decode_cluster import DecodeCluster
from src.disaggregated.router import create_router

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)
logger = logging.getLogger(__name__)


def create_test_requests(num_requests: int = 5) -> list:
    """Create synthetic test requests"""
    prompts = [
        "Hello, how are you?",
        "What is the capital of France?",
        "Explain machine learning in simple terms.",
        "Write a haiku about coding.",
        "What is 2+2?",
        "Tell me a joke.",
        "What is the meaning of life?",
        "Describe the color blue.",
    ]
    
    requests = []
    for i in range(num_requests):
        req = Request(
            request_id=f"test_{i}",
            prompt=prompts[i % len(prompts)],
            max_tokens=30,
            temperature=0.7,
            top_p=0.9,
            # Simulate ground truth for testing (in real system, from dataset)
            ground_truth_output_tokens=30,
        )
        req.mark_arrived()
        requests.append(req)
    
    return requests


def test_basic_flow():
    """Test basic request flow through the system"""
    logger.info("="*60)
    logger.info("TESTING DISAGGREGATED PREFILL/DECODE SYSTEM")
    logger.info("="*60)
    
    # Configuration
    model_name = "microsoft/DialoGPT-small"
    
    # Create clusters
    logger.info("\n1. Initializing clusters...")
    prefill = PrefillCluster(
        gpu_id=0,
        model_name=model_name,
        gpu_memory_utilization=0.3,  # Low for testing
    )
    
    decode = DecodeCluster(
        gpu_ids=[1, 2, 3],
        model_name=model_name,
        gpu_memory_utilization=0.3,  # Low for testing
    )
    
    # Create router
    router = create_router("load_aware")
    logger.info(f"   Using router: {router.name}")
    
    # Create test requests
    logger.info("\n2. Creating test requests...")
    requests = create_test_requests(num_requests=6)
    logger.info(f"   Created {len(requests)} test requests")
    
    # Process requests
    logger.info("\n3. Processing requests through prefill...")
    for req in requests:
        prefill.process_request(req)
        logger.info(
            f"   ✓ {req.request_id}: prefill took {req.prefill_latency:.3f}s "
            f"({req.input_tokens} tokens)"
        )
    
    # Route and add to decode queues
    logger.info("\n4. Routing to decode GPUs...")
    for req in requests:
        gpu_id = router.route(req, decode)
        req.mark_routed(gpu_id)
        decode.route_and_add(req, gpu_id)
        logger.info(
            f"   ✓ {req.request_id}: routed to GPU {gpu_id} "
            f"(load={decode.gpus[gpu_id].get_total_load()})"
        )
    
    # Show queue state
    logger.info("\n5. Decode GPU queue state:")
    for gpu in decode.gpus:
        logger.info(
            f"   GPU {gpu.gpu_id}: queue_depth={gpu.get_queue_depth()}, "
            f"load={gpu.get_total_load()}"
        )
    
    # Process decode queues
    logger.info("\n6. Processing decode queues...")
    import asyncio
    asyncio.run(decode.process_all())
    
    # Show results
    logger.info("\n7. Results:")
    logger.info("-" * 60)
    for req in requests:
        logger.info(
            f"   {req.request_id}:"
        )
        logger.info(f"     TTFT:       {req.ttft:.3f}s")
        logger.info(f"     TBT (mean): {req.tbt_mean:.3f}s" if req.tbt_mean else "     TBT (mean): N/A")
        logger.info(f"     TBT (p95):  {req.tbt_p95:.3f}s" if req.tbt_p95 else "     TBT (p95):  N/A")
        logger.info(f"     E2E:        {req.e2e_latency:.3f}s")
        logger.info(f"     GPU:        {req.assigned_decode_gpu_id}")
        logger.info(f"     Tokens:     {req.generated_tokens}")
    
    # Aggregate stats
    logger.info("\n8. Aggregate Statistics:")
    logger.info("-" * 60)
    
    # Prefill stats
    prefill_stats = prefill.get_stats()
    logger.info("   Prefill Cluster:")
    logger.info(f"     Total requests: {prefill_stats['total_requests']}")
    logger.info(f"     Total tokens:   {prefill_stats['total_input_tokens']}")
    logger.info(f"     Avg latency:    {prefill_stats.get('avg_prefill_latency', 0):.3f}s")
    logger.info(f"     Throughput:     {prefill_stats.get('prefill_throughput_tokens_per_sec', 0):.1f} tokens/s")
    
    # Decode stats
    cluster_stats = decode.get_cluster_stats()
    logger.info("\n   Decode Cluster:")
    logger.info(f"     Total requests: {cluster_stats['total_requests']}")
    logger.info(f"     Total tokens:   {cluster_stats['total_tokens_generated']}")
    logger.info(f"     Throughput:     {cluster_stats['cluster_throughput_tokens_per_sec']:.1f} tokens/s")
    
    for gpu_stats in cluster_stats['gpu_stats']:
        logger.info(f"\n     GPU {gpu_stats['gpu_id']}:")
        logger.info(f"       Requests:   {gpu_stats['total_requests']}")
        logger.info(f"       Tokens:     {gpu_stats['total_tokens_generated']}")
        logger.info(f"       Throughput: {gpu_stats.get('decode_throughput_tokens_per_sec', 0):.1f} tokens/s")
    
    # Metrics summary
    ttfts = [r.ttft for r in requests if r.ttft]
    tbts = [r.tbt_mean for r in requests if r.tbt_mean]
    tbt_p95s = [r.tbt_p95 for r in requests if r.tbt_p95]
    
    if ttfts:
        import numpy as np
        logger.info("\n   Latency Metrics:")
        logger.info(f"     TTFT (mean): {np.mean(ttfts):.3f}s")
        logger.info(f"     TTFT (p95):  {np.percentile(ttfts, 95):.3f}s")
        logger.info(f"     TBT (mean):  {np.mean(tbts):.3f}s" if tbts else "     TBT (mean):  N/A")
        logger.info(f"     TBT (p95):   {np.mean(tbt_p95s):.3f}s" if tbt_p95s else "     TBT (p95):   N/A")
    
    logger.info("\n" + "="*60)
    logger.info("✅ TEST COMPLETE")
    logger.info("="*60)


if __name__ == "__main__":
    test_basic_flow()
