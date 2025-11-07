#!/bin/bash
# Launch all components for PD-disaggregated system

echo "========================================================================"
echo "Launching PD-Disaggregated vLLM System"
echo "========================================================================"

# Kill any existing servers
echo "Stopping existing servers..."
bash $SCRIPT_DIR/cleanup_vllm.sh > /dev/null 2>&1
sleep 2

# Paths
SCRIPT_DIR=/home/hice1/apandit63/research4
PYTHON=/home/hice1/apandit63/scratch/envs/vllm_research/bin/python
LOG_DIR=$SCRIPT_DIR/logs

# Create logs directory
mkdir -p $LOG_DIR

echo ""
echo "Step 1: Starting proxy server (service discovery on port 30001)..."
cd $SCRIPT_DIR
$PYTHON simple_disagg_proxy.py > $LOG_DIR/proxy.log 2>&1 &
PROXY_PID=$!
echo "  Proxy PID: $PROXY_PID"
sleep 5

echo ""
echo "Step 2: Starting Prefill server (GPU-2, port 8000)..."
$PYTHON launch_prefill.py > $LOG_DIR/prefill.log 2>&1 &
PREFILL_PID=$!
echo "  Prefill PID: $PREFILL_PID"
sleep 10

echo ""
echo "Step 3: Starting Decode-A server (GPU-0, port 8001)..."
$PYTHON launch_decode_a.py > $LOG_DIR/decode_a.log 2>&1 &
DECODE_A_PID=$!
echo "  Decode-A PID: $DECODE_A_PID"

echo ""
echo "Waiting for servers to initialize (60 seconds)..."
sleep 60

echo ""
echo "========================================================================"
echo "Checking server status..."
echo "========================================================================"

# Check Proxy
if curl -s -m 5 http://localhost:10001/health > /dev/null 2>&1; then
    echo "✓ Proxy (port 10001): OK"
else
    echo "✗ Proxy (port 10001): FAILED"
fi

# Check Prefill
if curl -s -m 5 http://localhost:8000/health > /dev/null 2>&1; then
    echo "✓ Prefill (port 8000): OK"
else
    echo "✗ Prefill (port 8000): FAILED"
    echo "  Check logs: tail -50 $LOG_DIR/prefill.log"
fi

# Check Decode-A
if curl -s -m 5 http://localhost:8001/health > /dev/null 2>&1; then
    echo "✓ Decode-A (port 8001): OK"
else
    echo "✗ Decode-A (port 8001): FAILED"
    echo "  Check logs: tail -50 $LOG_DIR/decode_a.log"
fi

echo ""
echo "========================================================================"
echo "System Status"
echo "========================================================================"
echo "Proxy PID: $PROXY_PID"
echo "Prefill PID: $PREFILL_PID"
echo "Decode-A PID: $DECODE_A_PID"
echo ""
echo "Client requests should go to: http://localhost:10001"
echo "  (Proxy will route: Client -> Prefill -> Decode-A)"
echo ""
echo "To stop all servers: pkill -9 python"
echo "========================================================================"
