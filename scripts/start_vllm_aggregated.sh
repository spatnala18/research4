#!/bin/bash
# Start 3 independent vLLM instances for aggregated inference
# Each instance runs on a separate GPU and handles full inference (prefill + decode)
#
# Configuration:
#   GPU 0 (port 8100): Clean instance - baseline performance
#   GPU 1 (port 8200): Primary instance - will have load injector co-located
#   GPU 2 (port 8300): Shadow instance - validates no cross-GPU interference

set -e

# Ensure we're in project root
cd "$(dirname "$0")/.."

# Load configuration
source config/vllm_config.yaml 2>/dev/null || true

# Configuration
MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
MAX_MODEL_LEN=4096
GPU_MEM=0.65
MAX_SEQS=128

# Create log directory
mkdir -p logs/vllm

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo "Starting vLLM instances for aggregated inference..."
echo ""

# Function to check if port is free
check_port_free() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
        echo "Error: Port $port is already in use. Kill the listed process before retrying."
        lsof -i :$port
        return 1
    fi
    return 0
}

# Function to wait for instance to be ready
wait_for_instance() {
    local name=$1
    local port=$2
    local max_wait=180  # 3 minutes
    local elapsed=0
    
    echo -n "Waiting for $name to be ready..."
    while [ $elapsed -lt $max_wait ]; do
        if curl -s http://localhost:$port/health > /dev/null 2>&1; then
            echo -e " ${GREEN}✓${NC}"
            return 0
        fi
        sleep 2
        elapsed=$((elapsed + 2))
        echo -n "."
    done
    
    echo -e " ${RED}✗ Timeout${NC}"
    return 1
}

# Check all ports are free
echo "Checking ports..."
check_port_free 8100 || exit 1
check_port_free 8200 || exit 1
check_port_free 8300 || exit 1

echo -e "${GREEN}✓${NC} All ports available"
echo ""

# Start Instance 1: Clean (GPU 0, port 8100)
echo -e "${BLUE}Starting Clean instance (GPU 0, port 8100)...${NC}"
CUDA_VISIBLE_DEVICES=0 nohup vllm serve \
    "$MODEL" \
    --port 8100 \
    --dtype bfloat16 \
    --max-model-len $MAX_MODEL_LEN \
    --gpu-memory-utilization $GPU_MEM \
    --max-num-seqs $MAX_SEQS \
    --enforce-eager \
    --disable-log-stats \
    > logs/vllm/clean_gpu0.log 2>&1 &

CLEAN_PID=$!
echo $CLEAN_PID > logs/vllm/clean_gpu0.pid
echo "  PID: $CLEAN_PID"
sleep 2

# Start Instance 2: Primary (GPU 1, port 8200) - will have injector
echo -e "${BLUE}Starting Primary instance (GPU 1, port 8200)...${NC}"
CUDA_VISIBLE_DEVICES=1 nohup vllm serve \
    "$MODEL" \
    --port 8200 \
    --dtype bfloat16 \
    --max-model-len $MAX_MODEL_LEN \
    --gpu-memory-utilization $GPU_MEM \
    --max-num-seqs $MAX_SEQS \
    --enforce-eager \
    --disable-log-stats \
    > logs/vllm/primary_gpu1.log 2>&1 &

PRIMARY_PID=$!
echo $PRIMARY_PID > logs/vllm/primary_gpu1.pid
echo "  PID: $PRIMARY_PID"
sleep 2

# Start Instance 3: Shadow (GPU 2, port 8300)
echo -e "${BLUE}Starting Shadow instance (GPU 2, port 8300)...${NC}"
CUDA_VISIBLE_DEVICES=2 nohup vllm serve \
    "$MODEL" \
    --port 8300 \
    --dtype bfloat16 \
    --max-model-len $MAX_MODEL_LEN \
    --gpu-memory-utilization $GPU_MEM \
    --max-num-seqs $MAX_SEQS \
    --enforce-eager \
    --disable-log-stats \
    > logs/vllm/shadow_gpu2.log 2>&1 &

SHADOW_PID=$!
echo $SHADOW_PID > logs/vllm/shadow_gpu2.pid
echo "  PID: $SHADOW_PID"
echo ""

# Wait for all instances to be ready
echo "Waiting for instances to initialize (this may take 1-2 minutes)..."
echo ""

wait_for_instance "Clean (GPU 0)" 8100 || {
    echo "Failed to start clean instance. Check logs/vllm/clean_gpu0.log"
    exit 1
}

wait_for_instance "Primary (GPU 1)" 8200 || {
    echo "Failed to start primary instance. Check logs/vllm/primary_gpu1.log"
    exit 1
}

wait_for_instance "Shadow (GPU 2)" 8300 || {
    echo "Failed to start shadow instance. Check logs/vllm/shadow_gpu2.log"
    exit 1
}

echo ""
echo -e "${GREEN}✓ All instances ready!${NC}"
echo ""
echo "Instance Summary:"
echo "  Clean (GPU 0):   http://localhost:8100  (PID: $CLEAN_PID)"
echo "  Primary (GPU 1): http://localhost:8200  (PID: $PRIMARY_PID)"
echo "  Shadow (GPU 2):  http://localhost:8300  (PID: $SHADOW_PID)"
echo ""
echo "Logs:"
echo "  Clean:   logs/vllm/clean_gpu0.log"
echo "  Primary: logs/vllm/primary_gpu1.log"
echo "  Shadow:  logs/vllm/shadow_gpu2.log"
echo ""
echo "To stop all instances: bash scripts/stop_vllm_instances.sh"
echo ""
echo "Ready for experiments!"
