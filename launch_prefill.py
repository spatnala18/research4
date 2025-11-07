#!/usr/bin/env python3
"""
Launch Prefill Process on GPU-C
Handles prompt processing and KV cache generation.
Uses vLLM's OpenAI-compatible API server with KV transfer enabled.
"""

import os
import subprocess
import sys
import json
import pd_disaggregated_config as config


def main():
    print("=" * 80)
    print("Starting Prefill Process (GPU-C) with KV Transfer")
    print("=" * 80)
    
    # Set CUDA device to GPU-C
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config.GPU_PREFILL)
    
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
    print(f"  GPU: {config.GPU_PREFILL} (GPU-C)")
    print(f"  Quantization: {config.QUANTIZATION}")
    print(f"  Dtype: {config.DTYPE}")
    print(f"  Max Model Length: {config.MAX_MODEL_LEN}")
    print(f"  KV Cache Dtype: {config.KV_CACHE_DTYPE}")
    print(f"  Block Size: {config.BLOCK_SIZE}")
    print(f"  GPU Memory Utilization: {config.GPU_MEMORY_UTILIZATION}")
    print(f"  Port: {config.PREFILL_PORT}")
    print(f"  KV Role: {config.KV_ROLE_PREFILL} (Producer)")
    print(f"  KV Rank: {config.KV_RANK_PREFILL}")
    print(f"  KV Connector: {config.KV_CONNECTOR}")
    
    # Build KV transfer config as JSON
    kv_transfer_config = {
        "kv_connector": config.KV_CONNECTOR,
        "kv_role": config.KV_ROLE_PREFILL,
        "kv_buffer_size": "1e1",  # Small buffer for producer
        "kv_port": str(config.KV_PORT_PREFILL),  # Use prefill-specific port
        "kv_connector_extra_config": config.KV_CONNECTOR_EXTRA_CONFIG,
    }
    
    # Build vLLM API server command
    # Use full python path from conda environment
    python_path = "/home/hice1/apandit63/scratch/envs/vllm_research/bin/python3"
    
    cmd = [
        python_path, "-m", "vllm.entrypoints.openai.api_server",
        "--model", config.MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(config.PREFILL_PORT),
        "--dtype", config.DTYPE,
        "--max-model-len", str(config.MAX_MODEL_LEN),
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
    print("Launching vLLM Prefill Server...")
    print("=" * 80)
    print(f"\nCommand: {' '.join(cmd)}\n")
    
    try:
        # Launch the server
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nShutting down Prefill process...")
        sys.exit(0)
    except subprocess.CalledProcessError as e:
        print(f"\nError launching Prefill server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
