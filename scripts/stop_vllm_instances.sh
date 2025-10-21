#!/bin/bash
# Stop vLLM instances started by start_vllm_instances.sh

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${YELLOW}Stopping vLLM instances...${NC}"

PID_DIR="logs/vllm"

stop_pid_file() {
    local file=$1
    if [[ -f "$file" ]]; then
        local pid
        pid=$(cat "$file" || true)
        if [[ -n "$pid" ]] && ps -p "$pid" > /dev/null 2>&1; then
            echo -e "${GREEN}Killing PID ${pid} from $(basename "$file")${NC}"
            kill "$pid" || true
        fi
        rm -f "$file"
    fi
}

stop_pid_file "$PID_DIR/prefill.pid"
stop_pid_file "$PID_DIR/primary.pid"
stop_pid_file "$PID_DIR/shadow.pid"

# As a fallback, kill any lingering vllm serve processes for this workspace
if pgrep -f "vllm serve" > /dev/null; then
    echo -e "${YELLOW}Killing lingering 'vllm serve' processes...${NC}"
    pkill -f "vllm serve" || true
fi

# Ensure KV ports are freed
for port in 14579 14580 14581; do
    if lsof -i TCP:"$port" -sTCP:LISTEN -nP >/dev/null 2>&1; then
        echo -e "${RED}Warning: KV port $port is still in use after stop${NC}"
        lsof -i TCP:"$port" -sTCP:LISTEN -nP || true
    fi
done

echo -e "${GREEN}Done.${NC}"
