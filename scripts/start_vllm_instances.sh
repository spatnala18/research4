#!/bin/bash
# Start vLLM instances for disaggregated inference experiments
#
# Usage:
#   ./scripts/start_vllm_instances.sh
#
# This starts:
#   - Prefill instance on GPU 0 (port 8100)
#   - Primary decode on GPU 1 (port 8200)
#   - Shadow decode on GPU 2 (port 8300)
#
# Note: Run this on the Linux cluster, not locally

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting vLLM instances for disaggregated inference...${NC}"

# Configuration (matches config/vllm_config.yaml)
MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
MAX_MODEL_LEN=4096
DTYPE="bfloat16"
KV_CONNECTOR="P2pNcclConnector"
KV_PARALLEL_SIZE=3
KV_BUFFER_SIZE=5000000000

# Ensure no leftover listener still owns a required port
check_port_free() {
    local port=$1
    if output=$(lsof -i TCP:"${port}" -sTCP:LISTEN -nP 2>/dev/null); then
        echo -e "${RED}Port ${port} is already in use. Kill the listed process before retrying.${NC}"
        echo "${output}"
        exit 1
    fi
}

check_port_free 8100
check_port_free 8200
check_port_free 8300
check_port_free 14579
check_port_free 14580
check_port_free 14581

# Function to wait for vLLM instance to be ready
wait_for_ready() {
    local port=$1
    local max_wait=300  # 5 minutes
    local elapsed=0
    
    echo -e "${YELLOW}Waiting for vLLM on port $port to be ready...${NC}"
    
    while [ $elapsed -lt $max_wait ]; do
        if curl -s "http://localhost:$port/health" > /dev/null 2>&1; then
            echo -e "${GREEN}✓ Port $port is ready${NC}"
            return 0
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done
    
    echo -e "${RED}✗ Timeout waiting for port $port${NC}"
    return 1
}

# Check if instances are already running
if pgrep -f "vllm.*8100" > /dev/null; then
    echo -e "${YELLOW}Warning: vLLM instances may already be running${NC}"
    echo "Kill them with: pkill -f vllm"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Create log directory
mkdir -p logs/vllm

echo -e "${GREEN}Starting Prefill instance (GPU 0, port 8100)...${NC}"
CUDA_VISIBLE_DEVICES=0 HF_TOKEN=$HF_TOKEN vllm serve "$MODEL" \
    --port 8100 \
    --max-model-len "$MAX_MODEL_LEN" \
    --dtype "$DTYPE" \
    --gpu-memory-utilization 0.60 \
    --max-num-seqs 128 \
    --enforce-eager \
    --kv-transfer-config "{\"kv_connector\":\"$KV_CONNECTOR\",\"kv_role\":\"kv_producer\",\"kv_rank\":0,\"kv_parallel_size\":$KV_PARALLEL_SIZE,\"kv_buffer_size\":$KV_BUFFER_SIZE,\"kv_port\":14579,\"kv_connector_extra_config\":{\"http_port\":8150}}" \
    > logs/vllm/prefill.log 2>&1 &

PREFILL_PID=$!
echo "  PID: $PREFILL_PID"

# Give prefill a head start to initialize P2P coordinator
sleep 10

echo -e "${GREEN}Starting Primary Decode instance (GPU 1, port 8200)...${NC}"
CUDA_VISIBLE_DEVICES=1 HF_TOKEN=$HF_TOKEN vllm serve "$MODEL" \
    --port 8200 \
    --max-model-len "$MAX_MODEL_LEN" \
    --dtype "$DTYPE" \
    --gpu-memory-utilization 0.65 \
    --max-num-seqs 96 \
    --enforce-eager \
    --kv-transfer-config "{\"kv_connector\":\"$KV_CONNECTOR\",\"kv_role\":\"kv_consumer\",\"kv_rank\":1,\"kv_parallel_size\":$KV_PARALLEL_SIZE,\"kv_buffer_size\":$KV_BUFFER_SIZE,\"kv_port\":14580,\"kv_connector_extra_config\":{\"http_port\":8250}}" \
    > logs/vllm/primary_decode.log 2>&1 &

PRIMARY_PID=$!
echo "  PID: $PRIMARY_PID"

# Give primary decode a short head start before shadow
sleep 5

echo -e "${GREEN}Starting Shadow Decode instance (GPU 2, port 8300)...${NC}"
CUDA_VISIBLE_DEVICES=2 HF_TOKEN=$HF_TOKEN vllm serve "$MODEL" \
    --port 8300 \
    --max-model-len "$MAX_MODEL_LEN" \
    --dtype "$DTYPE" \
    --gpu-memory-utilization 0.60 \
    --max-num-seqs 48 \
    --enforce-eager \
    --kv-transfer-config "{\"kv_connector\":\"$KV_CONNECTOR\",\"kv_role\":\"kv_consumer\",\"kv_rank\":2,\"kv_parallel_size\":$KV_PARALLEL_SIZE,\"kv_buffer_size\":$KV_BUFFER_SIZE,\"kv_port\":14581,\"kv_connector_extra_config\":{\"http_port\":8350}}" \
    > logs/vllm/shadow_decode.log 2>&1 &

SHADOW_PID=$!
echo "  PID: $SHADOW_PID"

# Save PIDs for cleanup
echo "$PREFILL_PID" > logs/vllm/prefill.pid
echo "$PRIMARY_PID" > logs/vllm/primary.pid
echo "$SHADOW_PID" > logs/vllm/shadow.pid

echo ""
echo -e "${YELLOW}Waiting for all instances to be ready (this may take 2-3 minutes)...${NC}"

# Wait for all instances
wait_for_ready 8100 || exit 1
wait_for_ready 8200 || exit 1
wait_for_ready 8300 || exit 1

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}All vLLM instances are ready!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Prefill:        http://localhost:8100  (GPU 0) - PID $PREFILL_PID"
echo "Primary Decode: http://localhost:8200  (GPU 1) - PID $PRIMARY_PID"
echo "Shadow Decode:  http://localhost:8300  (GPU 2) - PID $SHADOW_PID"
echo ""
echo "Logs: logs/vllm/*.log"
echo ""
echo -e "${YELLOW}To stop all instances:${NC}"
echo "  pkill -f 'vllm serve'"
echo "  or: kill \$(cat logs/vllm/*.pid)"
