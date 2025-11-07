#!/usr/bin/env python3
"""
Launch Decode-B Process on GPU-B
Rescue decode (reserved for migrated long decodes only)
"""

import os
import sys
from vllm import LLM, SamplingParams
import pd_disaggregated_config as config


def main():
    print("=" * 80)
    print("Starting Decode-B Process (GPU-B) - Rescue Decode")
    print("=" * 80)
    
    # Set CUDA device to GPU-B
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config.GPU_DECODE_B)
    
    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Model: {config.MODEL_NAME}")
    print(f"  GPU: {config.GPU_DECODE_B} (GPU-B)")
    print(f"  Quantization: {config.QUANTIZATION}")
    print(f"  Dtype: {config.DTYPE}")
    print(f"  Max Model Length: {config.MAX_MODEL_LEN}")
    print(f"  KV Cache Dtype: {config.KV_CACHE_DTYPE}")
    print(f"  Block Size: {config.BLOCK_SIZE}")
    print(f"  Max Num Seqs: {config.MAX_NUM_SEQS_DECODE_B}")
    print(f"  GPU Memory Utilization: {config.GPU_MEMORY_UTILIZATION}")
    print(f"  Port: {config.DECODE_B_PORT}")
    print(f"  Purpose: Reserved for migrated long decodes")
    
    # Initialize vLLM engine for Decode-B (Rescue)
    llm = LLM(
        model=config.MODEL_NAME,
        quantization=config.QUANTIZATION,
        dtype=config.DTYPE,
        max_model_len=config.MAX_MODEL_LEN,
        max_num_seqs=config.MAX_NUM_SEQS_DECODE_B,
        kv_cache_dtype=config.KV_CACHE_DTYPE,
        block_size=config.BLOCK_SIZE,
        gpu_memory_utilization=config.GPU_MEMORY_UTILIZATION,
        trust_remote_code=config.TRUST_REMOTE_CODE,
        # Disable features
        disable_sliding_window=not config.ENABLE_SLIDING_WINDOW,
    )
    
    print("\n" + "=" * 80)
    print("Decode-B Process Ready")
    print("=" * 80)
    print(f"\nReserved capacity for up to {config.MAX_NUM_SEQS_DECODE_B} migrated sequences")
    print("Waiting for migrated KV caches from Decode-A...")
    
    # Keep process alive
    # In production, this would be a server receiving migrated KV caches
    try:
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down Decode-B process...")
        sys.exit(0)


if __name__ == "__main__":
    main()
