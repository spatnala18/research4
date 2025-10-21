#!/bin/bash

# Start vLLM instances
NUM_INSTANCES=4
BASE_PORT=8000

for i in $(seq 0 $((NUM_INSTANCES-1))); do
    PORT=$((BASE_PORT + i))
    echo "Starting vLLM instance $i on port $PORT..."
    python -m vllm.entrypoints.openai.api_server \
        --model facebook/opt-6.7b \
        --port $PORT \
        --tensor-parallel-size 1 &
done

echo "All vLLM instances started"