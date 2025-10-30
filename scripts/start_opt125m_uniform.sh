#!/bin/bash
# Quick start script with opt-125m (we know this works)

cd /home/hice1/apandit63/research4
source activate /home/hice1/apandit63/scratch/envs/vllm_research

MODEL="facebook/opt-125m"
mkdir -p logs

echo "Starting 3 vLLM instances with UNIFORM config..."
echo "Model: $MODEL"
echo "Config: All instances max_model_len=2048"
echo "All requests will use max_tokens=2000 (uniform!)"
echo ""

# Kill old processes
pkill -f "vllm.entrypoints" || true
sleep 2

# GPU 0: Prefill
echo "[1/3] Starting Prefill (GPU 0, port 8000)..."
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8 \
    --disable-log-requests \
    > logs/prefill.log 2>&1 &
echo "PID: $!"
sleep 10

# GPU 1: Decode-A (CLEAN - no contention)
echo "[2/3] Starting Decode-A (GPU 1, port 8001) - CLEAN..."
CUDA_VISIBLE_DEVICES=1 vllm serve $MODEL \
    --host 127.0.0.1 --port 8001 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8 \
    --disable-log-requests \
    > logs/decode_a.log 2>&1 &
echo "PID: $!"
sleep 10

# GPU 2: Decode-B (will have CONTENTION via injector)
echo "[3/3] Starting Decode-B (GPU 2, port 8002) - will add contention..."
CUDA_VISIBLE_DEVICES=2 vllm serve $MODEL \
    --host 127.0.0.1 --port 8002 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.75 \
    --disable-log-requests \
    > logs/decode_b.log 2>&1 &
echo "PID: $!"
sleep 10

echo ""
echo "All instances started!"
echo "Checking health..."
curl -s http://127.0.0.1:8000/health && echo " - Prefill OK" || echo " - Prefill FAIL"
curl -s http://127.0.0.1:8001/health && echo " - Decode-A OK" || echo " - Decode-A FAIL"
curl -s http://127.0.0.1:8002/health && echo " - Decode-B OK" || echo " - Decode-B FAIL"

echo ""
echo "Ready! Next: Start contention injector and run tests"
