#!/bin/bash

# =============================================================================
# vLLM Disaggregated Serving Script - P2P NCCL 1P1D Architecture
# =============================================================================

# Activate conda environment
CONDA_ENV="/home/hice1/apandit63/scratch/envs/sysml_research4"
export PATH="$CONDA_ENV/bin:$PATH"
PYTHON_BIN="$CONDA_ENV/bin/python3"
VLLM_BIN="$CONDA_ENV/bin/vllm"
# This script demonstrates disaggregated prefill and decode serving using
# P2P NCCL communication with 1P1D configuration:
# - 1 Prefill server + 1 Decode server
#
# Optimized for H100 GPUs
#
# Configuration can be customized via environment variables:
#   MODEL: Model to serve
#   PREFILL_GPU: GPU ID for prefill server
#   DECODE_GPU: GPU ID for decode server
#   PREFILL_PORT: Port for prefill server
#   DECODE_PORT: Port for decode server
#   PROXY_PORT: Proxy server port used to setup connection
#   TIMEOUT_SECONDS: Server startup timeout
# =============================================================================

# Configuration - can be overridden via environment variables
MODEL=${MODEL:-facebook/opt-125m}
# MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-1200}
PROXY_PORT=${PROXY_PORT:-30005}
PROXY_HTTP_PORT=${PROXY_HTTP_PORT:-10005}

# 1P1D configuration (1 Prefill + 1 Decode)
PREFILL_GPU=${PREFILL_GPU:-0}
DECODE_GPU=${DECODE_GPU:-1}
PREFILL_PORT=${PREFILL_PORT:-20011}
DECODE_PORT=${DECODE_PORT:-20012}
PREFILL_KV_PORT=${PREFILL_KV_PORT:-21011}
DECODE_KV_PORT=${DECODE_KV_PORT:-22011}

echo "Warning: P2P NCCL disaggregated prefill 1P1D support for vLLM v1 is experimental and subject to change."
echo ""
echo "Architecture Configuration:"
echo "  Model: $MODEL"
echo "  Prefill GPU: $PREFILL_GPU, Port: $PREFILL_PORT, KV Port: $PREFILL_KV_PORT"
echo "  Decode GPU: $DECODE_GPU, Port: $DECODE_PORT, KV Port: $DECODE_KV_PORT"
echo "  Proxy Port: $PROXY_PORT"
echo "  Proxy HTTP Port: $PROXY_HTTP_PORT"
echo "  Timeout: ${TIMEOUT_SECONDS}s"
echo ""

PIDS=()

# Switch to the directory of the current script
cd "$(dirname "${BASH_SOURCE[0]}")"

check_required_files() {
    local files=("disagg_proxy_p2p_nccl_xpyd.py")
    for file in "${files[@]}"; do
        if [[ ! -f "$file" ]]; then
            echo "Required file $file not found in $(pwd)"
            exit 1
        fi
    done
}

check_hf_token() {
    # Optional: Only needed for gated models like Llama
    if [ -z "$HF_TOKEN" ]; then
        echo "Note: HF_TOKEN is not set. This is only required for gated models."
        echo "Current model ($MODEL) is open-access and doesn't require authentication."
    else
        echo "HF_TOKEN is set."
    fi
}

check_num_gpus() {
    # Check if the number of GPUs are >=2 via nvidia-smi
    num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    if [ "$num_gpus" -lt 2 ]; then
        echo "You need at least 2 GPUs to run disaggregated prefill."
        exit 1
    else
        echo "Found $num_gpus GPUs."
    fi
}

ensure_python_library_installed() {
    echo "Checking if $1 is installed..."
    if ! $PYTHON_BIN -c "import $1" > /dev/null 2>&1; then
        echo "$1 is not installed. Please install it via pip install $1."
        exit 1
    else
        echo "$1 is installed."
    fi
}

cleanup() {
    echo "Stopping everything…"
    trap - INT TERM        # prevent re-entrancy
    pkill -9 -f "disagg_proxy_p2p_nccl_xpyd.py"
    kill -- -$$            # negative PID  ==  "this whole process-group"
    wait                   # reap children so we don't leave zombies
    exit 0
}

wait_for_server() {
  local port=$1
  local timeout_seconds=$TIMEOUT_SECONDS
  local start_time=$(date +%s)

  echo "Waiting for server on port $port..."

  while true; do
    if curl -s "localhost:${port}/v1/completions" > /dev/null; then
      echo "Server on port $port is ready."
      return 0
    fi

    local now=$(date +%s)
    if (( now - start_time >= timeout_seconds )); then
      echo "Timeout waiting for server on port $port"
      return 1
    fi

    sleep 1
  done
}

main() {
    check_required_files
    check_hf_token
    check_num_gpus
    ensure_python_library_installed pandas
    ensure_python_library_installed datasets
    ensure_python_library_installed vllm
    ensure_python_library_installed quart

    trap cleanup INT
    trap cleanup USR1
    trap cleanup TERM

    echo "Launching disaggregated serving components..."
    echo "Please check the log files for detailed output:"
    echo "  - prefill.log: Prefill server log"
    echo "  - decode.log: Decode server log"
    echo "  - proxy.log: Proxy server log"

    # =============================================================================
    # Launch Proxy Server
    # =============================================================================
    echo ""
    echo "Starting proxy server on ports $PROXY_PORT (ZMQ) and $PROXY_HTTP_PORT (HTTP)..."
    PROXY_PORT=$PROXY_PORT PROXY_HTTP_PORT=$PROXY_HTTP_PORT $PYTHON_BIN disagg_proxy_p2p_nccl_xpyd.py > proxy.log 2>&1 &
    PIDS+=($!)
    sleep 2

    # =============================================================================
    # Launch Prefill Server
    # =============================================================================
    echo ""
    echo "Starting prefill server on GPU $PREFILL_GPU, Port $PREFILL_PORT, KV Port $PREFILL_KV_PORT..."
    CUDA_VISIBLE_DEVICES=$PREFILL_GPU $VLLM_BIN serve $MODEL \
    --enforce-eager \
    --host 0.0.0.0 \
    --port $PREFILL_PORT \
    --tensor-parallel-size 1 \
    --seed 1024 \
    --dtype float16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --gpu-memory-utilization 0.85 \
    --disable-sliding-window \
    --kv-cache-dtype auto \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_producer\",\"kv_buffer_size\":\"1e1\",\"kv_port\":\"$PREFILL_KV_PORT\",\"kv_connector_extra_config\":{\"proxy_ip\":\"0.0.0.0\",\"proxy_port\":\"$PROXY_PORT\",\"http_port\":\"$PREFILL_PORT\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"16\"}}" > prefill.log 2>&1 &
    PIDS+=($!)

    # =============================================================================
    # Launch Decode Server
    # =============================================================================
    echo ""
    echo "Starting decode server on GPU $DECODE_GPU, Port $DECODE_PORT, KV Port $DECODE_KV_PORT..."
    CUDA_VISIBLE_DEVICES=$DECODE_GPU $VLLM_BIN serve $MODEL \
    --enforce-eager \
    --host 0.0.0.0 \
    --port $DECODE_PORT \
    --tensor-parallel-size 1 \
    --seed 1024 \
    --dtype float16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --gpu-memory-utilization 0.7 \
    --disable-sliding-window \
    --kv-cache-dtype auto \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_consumer\",\"kv_buffer_size\":\"8e9\",\"kv_port\":\"$DECODE_KV_PORT\",\"kv_connector_extra_config\":{\"proxy_ip\":\"0.0.0.0\",\"proxy_port\":\"$PROXY_PORT\",\"http_port\":\"$DECODE_PORT\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"16\"}}" > decode.log 2>&1 &
    PIDS+=($!)

    # =============================================================================
    # Wait for All Servers to Start
    # =============================================================================
    echo ""
    echo "Waiting for all servers to start..."
    if ! wait_for_server $PREFILL_PORT; then
        echo "Failed to start prefill server on port $PREFILL_PORT"
        cleanup
        exit 1
    fi
    
    if ! wait_for_server $DECODE_PORT; then
        echo "Failed to start decode server on port $DECODE_PORT"
        cleanup
        exit 1
    fi

    echo ""
    echo "All servers are up and ready!"
    echo ""
    echo "You can now send requests to the proxy at http://localhost:$PROXY_HTTP_PORT"
    echo ""
    echo "Example test request:"
    echo "  curl -X POST http://localhost:$PROXY_HTTP_PORT/v1/completions \\"
    echo "    -H 'Content-Type: application/json' \\"
    echo "    -d '{\"model\": \"$MODEL\", \"prompt\": \"San Francisco is a\", \"max_tokens\": 10, \"temperature\": 0}'"
    echo ""
    echo "Press Ctrl+C to stop all servers..."
    
    # Wait for user interrupt
    wait
}

main
