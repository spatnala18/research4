#!/usr/bin/env python3
"""
Launch Decode-A Process on GPU-A
Handles normal decode for all requests with continuous batching.
Receives KV caches from Prefill process via vLLM's KV transfer.
"""

import os
import subprocess
import sys
import json
import pd_disaggregated_config as config


def main():
    print("=" * 80)
    print("Starting Decode-A Process (GPU-A) with KV Transfer")
    print("=" * 80)
    
    # Set CUDA device to GPU-A
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config.GPU_DECODE_A)
    
    # CRITICAL: Enable vLLM V1 (required for KV transfer)
    os.environ["VLLM_USE_V1"] = "1"
    
    # Set HuggingFace cache to scratch directory
    os.environ["HF_HOME"] = "/home/hice1/apandit63/scratch/huggingface_cache"
    os.environ["TRANSFORMERS_CACHE"] = "/home/hice1/apandit63/scratch/huggingface_cache"
    
    # Try to work around CUDA graph issues with V1 + KV transfer
    os.environ["VLLM_TORCH_COMPILE_LEVEL"] = "0"  # Disable torch compile
    os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"  # More verbose output
    
    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Model: {config.MODEL_NAME}")
    print(f"  GPU: {config.GPU_DECODE_A} (GPU-A)")
    print(f"  Quantization: {config.QUANTIZATION}")
    print(f"  Dtype: {config.DTYPE}")
    print(f"  Max Model Length: {config.MAX_MODEL_LEN}")
    print(f"  Max Sequences: {config.MAX_NUM_SEQS_DECODE_A}")
    print(f"  KV Cache Dtype: {config.KV_CACHE_DTYPE}")
    print(f"  Block Size: {config.BLOCK_SIZE}")
    print(f"  GPU Memory Utilization: {config.GPU_MEMORY_UTILIZATION}")
    print(f"  Port: {config.DECODE_A_PORT}")
    print(f"  KV Role: {config.KV_ROLE_DECODE_A} (Consumer)")
    print(f"  KV Rank: {config.KV_RANK_DECODE_A}")
    print(f"  KV Connector: {config.KV_CONNECTOR}")
    
    # Build KV transfer config as JSON
    kv_transfer_config = {
        "kv_connector": config.KV_CONNECTOR,
        "kv_role": config.KV_ROLE_DECODE_A,
        "kv_buffer_size": "8e9",  # Large buffer for consumer
        "kv_port": str(config.KV_PORT_DECODE_A),  # Use decode-a-specific port
        "kv_connector_extra_config": config.KV_CONNECTOR_EXTRA_CONFIG_DECODE_A,
    }
    
    # Build vLLM API server command
    # Use full python path from conda environment
    python_path = "/home/hice1/apandit63/scratch/envs/vllm_research/bin/python3"
    
    cmd = [
        python_path, "-m", "vllm.entrypoints.openai.api_server",
        "--model", config.MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(config.DECODE_A_PORT),
        "--dtype", config.DTYPE,
        "--max-model-len", str(config.MAX_MODEL_LEN),
        "--max-num-seqs", str(config.MAX_NUM_SEQS_DECODE_A),
        "--kv-cache-dtype", config.KV_CACHE_DTYPE,
        "--block-size", str(config.BLOCK_SIZE),
        "--gpu-memory-utilization", str(config.GPU_MEMORY_UTILIZATION),
        "--trust-remote-code",
        "--disable-log-requests",
        "--enforce-eager",  # Disable CUDA graphs (required for KV transfer)
        # KV Transfer configuration
        "--kv-transfer-config", json.dumps(kv_transfer_config),
    ]
    
    # Add quantization if specified
    if config.QUANTIZATION and config.QUANTIZATION.lower() != "none":
        cmd.extend(["--quantization", config.QUANTIZATION])
    
    print("\n" + "=" * 80)
    print("Launching vLLM Decode-A Server...")
    print("=" * 80)
    print(f"\nCommand: {' '.join(cmd)}\n")
    
    try:
        # Launch the server
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nShutting down Decode-A process...")
        sys.exit(0)
    except subprocess.CalledProcessError as e:
        print(f"\nError launching Decode-A server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
