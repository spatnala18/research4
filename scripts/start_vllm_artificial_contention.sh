#!/bin/bash

# Startup script for PD Disaggregation with Artificial Contention Design
# Both GPUs use same configuration, contention created via injector on GPU 2

set -e

# Activate conda environment
source activate /home/hice1/apandit63/scratch/envs/vllm_research

# Configuration
MODEL="mistralai/Mistral-7B-v0.1"  # Or "meta-llama/Llama-2-13b-hf" if you have access
HOST="127.0.0.1"
MAX_MODEL_LEN=2048
GPU_UTIL=0.75  # Leave headroom for contention injector on GPU 2

echo "==================================================="
echo "PD Disaggregation: Artificial Contention Design"
echo "==================================================="
echo "Model: $MODEL"
echo "Config: Uniform requests (max_tokens=2000)"
echo "Contention: Injector on GPU 2 only"
echo ""

# Kill any existing vLLM processes
echo "Cleaning up existing vLLM processes..."
pkill -f "vllm.entrypoints" || true
sleep 2

# Create logs directory
mkdir -p logs

# Start prefill instance (GPU 0)
echo ""
echo "Starting Prefill instance on GPU 0 (port 8000)..."
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL \
    --host $HOST \
    --port 8000 \
    --max-model-len $MAX_MODEL_LEN \
    --gpu-memory-utilization 0.8 \
    --disable-log-requests \
    > logs/prefill.log 2>&1 &
PREFILL_PID=$!
echo "Prefill PID: $PREFILL_PID"

# Wait for prefill to start
echo "Waiting for prefill instance to be ready..."
sleep 15

# Start decode instance A (GPU 1) - CLEAN (no contention)
echo ""
echo "Starting Decode-A instance on GPU 1 (port 8001) - CLEAN..."
CUDA_VISIBLE_DEVICES=1 vllm serve $MODEL \
    --host $HOST \
    --port 8001 \
    --max-model-len $MAX_MODEL_LEN \
    --gpu-memory-utilization 0.8 \
    --disable-log-requests \
    > logs/decode_a.log 2>&1 &
DECODE_A_PID=$!
echo "Decode-A PID: $DECODE_A_PID"
echo "NOTE: GPU 1 is clean (no contention) - fast, stable TPOT"

# Wait for decode-a to start
echo "Waiting for decode-a instance to be ready..."
sleep 15

# Start decode instance B (GPU 2) - CONTENDED (injector will run here)
echo ""
echo "Starting Decode-B instance on GPU 2 (port 8002) - CONTENDED..."
CUDA_VISIBLE_DEVICES=2 vllm serve $MODEL \
    --host $HOST \
    --port 8002 \
    --max-model-len $MAX_MODEL_LEN \
    --gpu-memory-utilization $GPU_UTIL \
    --disable-log-requests \
    > logs/decode_b.log 2>&1 &
DECODE_B_PID=$!
echo "Decode-B PID: $DECODE_B_PID"
echo "NOTE: GPU 2 will have contention injector - degrading TPOT"

# Wait for decode-b to start
echo "Waiting for decode-b instance to be ready..."
sleep 15

echo ""
echo "==================================================="
echo "All instances started!"
echo "==================================================="
echo "Prefill:  http://$HOST:8000  (GPU 0) - PID: $PREFILL_PID"
echo "Decode-A: http://$HOST:8001  (GPU 1) - PID: $DECODE_A_PID - CLEAN"
echo "Decode-B: http://$HOST:8002  (GPU 2) - PID: $DECODE_B_PID - CONTENDED"
echo ""
echo "Configuration:"
echo "  - All requests: max_tokens=2000 (uniform!)"
echo "  - GPU 1: Clean, stable TPOT ~5ms"
echo "  - GPU 2: Contention injector active, TPOT degrades to ~7-9ms"
echo ""
echo "Next steps:"
echo "  1. Start contention injector: python -c 'from src.workload.injector import ContentionInjector; i = ContentionInjector(gpu_id=2, base_intensity=0.4); i.start(); import time; time.sleep(3600)'"
echo "  2. Run test workload with round-robin GPU assignment"
echo "  3. Observe straggler emergence on GPU 2"
echo "  4. Test migration from GPU 2 → GPU 1"
echo ""
echo "To check health:"
echo "  curl http://$HOST:8000/health"
echo "  curl http://$HOST:8001/health"
echo "  curl http://$HOST:8002/health"
echo ""
echo "To stop:"
echo "  kill $PREFILL_PID $DECODE_A_PID $DECODE_B_PID"
echo "  # Or: pkill -f 'vllm.entrypoints'"
echo "==================================================="
