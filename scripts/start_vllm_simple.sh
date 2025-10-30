#!/bin/bash

# Simple script to start vLLM instances for PD disaggregation testing
# Usage: bash scripts/start_vllm_simple.sh

set -e

# Activate conda environment
source activate /home/hice1/apandit63/scratch/envs/vllm_research

MODEL="facebook/opt-125m"
HOST="127.0.0.1"

echo "==================================================="
echo "Starting vLLM PD Disaggregation Test Setup"
echo "==================================================="
echo "Environment: vllm_research"
echo "vLLM version: $(python -c 'import vllm; print(vllm.__version__)')"
echo ""

# Kill any existing vLLM processes
echo "Cleaning up existing vLLM processes..."
pkill -f "vllm.entrypoints" || true
sleep 2

# Start prefill instance (GPU 0)
echo ""
echo "Starting Prefill instance on GPU 0 (port 8000)..."
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL \
    --host $HOST \
    --port 8000 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8 \
    --disable-log-requests \
    > logs/prefill.log 2>&1 &
PREFILL_PID=$!
echo "Prefill PID: $PREFILL_PID"

# Wait for prefill to start
echo "Waiting for prefill instance to be ready..."
sleep 10

# Start decode instance A (GPU 1) - Short outputs
echo ""
echo "Starting Decode-A instance on GPU 1 (port 8001) - max_tokens=200..."
CUDA_VISIBLE_DEVICES=1 vllm serve $MODEL \
    --host $HOST \
    --port 8001 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8 \
    --disable-log-requests \
    > logs/decode_a.log 2>&1 &
DECODE_A_PID=$!
echo "Decode-A PID: $DECODE_A_PID"
echo "NOTE: max_model_len=2048 (same as GPU 2) to allow migration without truncation"

# Wait for decode-a to start
echo "Waiting for decode-a instance to be ready..."
sleep 10

# Start decode instance B (GPU 2) - Long outputs
echo ""
echo "Starting Decode-B instance on GPU 2 (port 8002) - max_tokens=2000..."
CUDA_VISIBLE_DEVICES=2 vllm serve $MODEL \
    --host $HOST \
    --port 8002 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8 \
    --disable-log-requests \
    > logs/decode_b.log 2>&1 &
DECODE_B_PID=$!
echo "Decode-B PID: $DECODE_B_PID"

# Wait for decode-b to start
echo "Waiting for decode-b instance to be ready..."
sleep 10

echo ""
echo "==================================================="
echo "All instances started!"
echo "==================================================="
echo "Prefill:  http://$HOST:8000  (GPU 0) - PID: $PREFILL_PID"
echo "Decode-A: http://$HOST:8001  (GPU 1) - PID: $DECODE_A_PID"
echo "Decode-B: http://$HOST:8002  (GPU 2) - PID: $DECODE_B_PID"
echo ""
echo "Logs:"
echo "  tail -f logs/prefill.log"
echo "  tail -f logs/decode_a.log"
echo "  tail -f logs/decode_b.log"
echo ""
echo "To stop all instances: pkill -f 'vllm.entrypoints'"
echo "==================================================="

# Save PIDs for later cleanup
echo "$PREFILL_PID" > /tmp/vllm_prefill.pid
echo "$DECODE_A_PID" > /tmp/vllm_decode_a.pid
echo "$DECODE_B_PID" > /tmp/vllm_decode_b.pid

# Keep script running
echo ""
echo "Press Ctrl+C to stop all instances..."
wait
