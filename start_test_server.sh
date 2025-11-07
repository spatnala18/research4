#!/bin/bash
# Simple vLLM server startup script for testing

cd /home/hice1/apandit63/research4
source /home/hice1/apandit63/scratch/envs/vllm_research/bin/activate

export CUDA_VISIBLE_DEVICES=0

echo "Starting vLLM server on port 8001..."
python3 -m vllm.entrypoints.openai.api_server \
  --model facebook/opt-125m \
  --host 0.0.0.0 \
  --port 8001 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16
