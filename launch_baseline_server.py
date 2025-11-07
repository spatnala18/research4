#!/usr/bin/env python3
"""
Launch Baseline vLLM Server

Launches a single vLLM instance with OpenAI-compatible API
for baseline experiments (no PD-disaggregation).

This provides ground-truth performance metrics to compare against
the PD-disaggregated system.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


def launch_baseline_server(
    model: str,
    gpu_id: int = 0,
    host: str = "0.0.0.0",
    port: int = 8000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.85,
    tensor_parallel_size: int = 1,
    quantization: str = None,
    dtype: str = "bfloat16",
    disable_log_stats: bool = False,
    log_file: str = None
):
    """
    Launch vLLM server with OpenAI API
    
    Args:
        model: Model name or path (e.g., "facebook/opt-125m" or "meta-llama/Llama-3-34B")
        gpu_id: GPU device ID to use
        host: Server host address
        port: Server port
        max_model_len: Maximum sequence length
        gpu_memory_utilization: GPU memory utilization (0.0-1.0)
        tensor_parallel_size: Tensor parallel size (1 for single GPU)
        quantization: Quantization method (e.g., "awq", "gptq", None)
        dtype: Data type for computation (auto, float16, bfloat16)
        disable_log_stats: Disable periodic stats logging
        log_file: Path to save server logs
    """
    
    # Set CUDA device
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    # Build command
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--host", host,
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--dtype", dtype,
    ]
    
    # Optional arguments
    if quantization:
        cmd.extend(["--quantization", quantization])
    
    if disable_log_stats:
        cmd.append("--disable-log-stats")
    
    # Print configuration
    print("=" * 80)
    print("BASELINE vLLM SERVER CONFIGURATION")
    print("=" * 80)
    print(f"Model: {model}")
    print(f"GPU: {gpu_id}")
    print(f"Server: http://{host}:{port}")
    print(f"Max sequence length: {max_model_len}")
    print(f"GPU memory utilization: {gpu_memory_utilization}")
    print(f"Tensor parallel size: {tensor_parallel_size}")
    print(f"Quantization: {quantization or 'None'}")
    print(f"Data type: {dtype}")
    print(f"Log file: {log_file or 'stdout'}")
    print("=" * 80)
    print(f"\nCommand: {' '.join(cmd)}")
    print("=" * 80)
    print("\n🚀 Starting vLLM server...\n")
    
    # Launch server
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                cmd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT
            )
    else:
        process = subprocess.Popen(
            cmd,
            env=env
        )
    
    print(f"✓ Server launched (PID: {process.pid})")
    print(f"✓ Waiting for model to load...")
    print(f"\n📝 To check if server is ready:")
    print(f"   curl http://localhost:{port}/v1/models")
    print(f"\n📝 To test with a simple request:")
    print(f"   curl http://localhost:{port}/v1/completions \\")
    print(f"     -H \"Content-Type: application/json\" \\")
    print(f"     -d '{{\"model\": \"{model}\", \"prompt\": \"Hello\", \"max_tokens\": 10}}'")
    print(f"\n📝 To stop the server:")
    print(f"   kill {process.pid}")
    print("\n" + "=" * 80)
    
    # Wait for server to finish (Ctrl+C to stop)
    try:
        process.wait()
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping server...")
        process.terminate()
        process.wait()
        print("✓ Server stopped")


def main():
    parser = argparse.ArgumentParser(
        description="Launch baseline vLLM server with OpenAI API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Small model for testing
  python3 launch_baseline_server.py --model facebook/opt-125m --gpu 0
  
  # Llama-3 34B with quantization
  python3 launch_baseline_server.py \\
    --model meta-llama/Llama-3-34B \\
    --gpu 0 \\
    --quantization awq \\
    --max-model-len 8192
  
  # With specific port and log file
  python3 launch_baseline_server.py \\
    --model facebook/opt-125m \\
    --port 8001 \\
    --log-file logs/baseline_server.log
"""
    )
    
    # Model and GPU
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name or path (e.g., facebook/opt-125m, meta-llama/Llama-3-34B)"
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU device ID (default: 0)"
    )
    
    # Server configuration
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Server host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port (default: 8000)"
    )
    
    # Model configuration
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8192,
        help="Maximum sequence length (default: 8192)"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="GPU memory utilization fraction (default: 0.85)"
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel size (default: 1)"
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        choices=["awq", "gptq", "squeezellm", "fp8"],
        help="Quantization method"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Data type for computation (default: bfloat16)"
    )
    
    # Logging
    parser.add_argument(
        "--disable-log-stats",
        action="store_true",
        help="Disable periodic stats logging"
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to save server logs (default: stdout)"
    )
    
    args = parser.parse_args()
    
    launch_baseline_server(
        model=args.model,
        gpu_id=args.gpu,
        host=args.host,
        port=args.port,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        quantization=args.quantization,
        dtype=args.dtype,
        disable_log_stats=args.disable_log_stats,
        log_file=args.log_file
    )


if __name__ == "__main__":
    main()
