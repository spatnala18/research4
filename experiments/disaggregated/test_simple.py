#!/usr/bin/env python3
"""
Simplified test: 1 prefill GPU + 1 decode GPU.

This validates the core concept before scaling to 3 decode GPUs.
We'll use CUDA_VISIBLE_DEVICES to isolate GPUs.
"""

import sys
import os
import time
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.disaggregated.request import Request
from src.disaggregated.prefill_cluster import PrefillCluster
from src.disaggregated.decode_cluster import DecodeGPU
from src.disaggregated.router import LoadAwareRouter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)
logger = logging.getLogger(__name__)


def test_simple_pd():
    """Test with 1 prefill + 1 decode GPU"""
    logger.info("="*60)
    logger.info("SIMPLE PREFILL/DECODE TEST (2 GPUs)")
    logger.info("="*60)
    
    model_name = "microsoft/DialoGPT-small"
    
    # Initialize clusters
    logger.info("\n1. Initializing prefill (GPU 0)...")
    prefill = PrefillCluster(
        gpu_id=0,
        model_name=model_name,
        gpu_memory_utilization=0.4,
    )
    
    logger.info("\n2. Initializing decode (GPU 1)...")
    decode_gpu = DecodeGPU(
        gpu_id=1,
        model_name=model_name,
        gpu_memory_utilization=0.4,
    )
    
    # Create test requests
    logger.info("\n3. Creating test requests...")
    requests = []
    prompts = [
        "Hello, how are you?",
        "What is machine learning?",
        "Explain Python in simple terms.",
    ]
    
    for i, prompt in enumerate(prompts):
        req = Request(
            request_id=f"req_{i}",
            prompt=prompt,
            max_tokens=20,
            temperature=0.7,
            ground_truth_output_tokens=20,
        )
        req.mark_arrived()
        requests.append(req)
    
    logger.info(f"   Created {len(requests)} requests")
    
    # Prefill phase
    logger.info("\n4. Prefill phase...")
    for req in requests:
        prefill.process_request(req)
        logger.info(
            f"   ✓ {req.request_id}: {req.input_tokens} tokens, "
            f"{req.prefill_latency:.3f}s"
        )
    
    # Add to decode queue
    logger.info("\n5. Adding to decode queue...")
    for req in requests:
        decode_gpu.add_request(req)
    
    logger.info(f"   Queue depth: {decode_gpu.get_queue_depth()}")
    
    # Decode phase
    logger.info("\n6. Decode phase...")
    import asyncio
    asyncio.run(decode_gpu.process_queue())
    
    # Results
    logger.info("\n7. Results:")
    logger.info("-" * 60)
    for req in requests:
        logger.info(f"   {req.request_id}:")
        logger.info(f"     TTFT:  {req.ttft:.3f}s")
        logger.info(f"     TBT:   {req.tbt_mean:.4f}s" if req.tbt_mean else "     TBT:   N/A")
        logger.info(f"     E2E:   {req.e2e_latency:.3f}s")
        logger.info(f"     Tokens: {req.generated_tokens}")
    
    logger.info("\n" + "="*60)
    logger.info("✅ TEST COMPLETE")
    logger.info("="*60)


if __name__ == "__main__":
    test_simple_pd()
