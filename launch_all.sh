#!/bin/bash

# Launch script for PD-Disaggregated vLLM System
# Starts all three processes: Prefill (GPU-C), Decode-A (GPU-A), Decode-B (GPU-B)

set -e  # Exit on error

echo "=========================================================================="
echo "PD-Disaggregated vLLM System Launcher"
echo "=========================================================================="
echo ""

# Activate conda environment
echo "Activating conda environment: vllm_research"
source /home/hice1/apandit63/miniforge3/etc/profile.d/conda.sh
conda activate /home/hice1/apandit63/scratch/envs/vllm_research
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Create logs directory if it doesn't exist
mkdir -p logs

# Timestamp for log files
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "Starting processes..."
echo ""

# Launch Decode-B (Rescue) first - background process
echo "[1/3] Starting Decode-B (GPU-B - Rescue)..."
python3 launch_decode_b.py > logs/decode_b_${TIMESTAMP}.log 2>&1 &
DECODE_B_PID=$!
echo "  → Decode-B started (PID: $DECODE_B_PID)"
sleep 2

# Launch Decode-A (Normal) - background process
echo "[2/3] Starting Decode-A (GPU-A - Normal)..."
python3 launch_decode_a.py > logs/decode_a_${TIMESTAMP}.log 2>&1 &
DECODE_A_PID=$!
echo "  → Decode-A started (PID: $DECODE_A_PID)"
sleep 2

# Launch Prefill - background process
echo "[3/3] Starting Prefill (GPU-C)..."
python3 launch_prefill.py > logs/prefill_${TIMESTAMP}.log 2>&1 &
PREFILL_PID=$!
echo "  → Prefill started (PID: $PREFILL_PID)"
sleep 2

echo ""
echo "=========================================================================="
echo "All processes started successfully!"
echo "=========================================================================="
echo ""
echo "Process IDs:"
echo "  Prefill (GPU-C):  $PREFILL_PID"
echo "  Decode-A (GPU-A): $DECODE_A_PID"
echo "  Decode-B (GPU-B): $DECODE_B_PID"
echo ""
echo "Log files:"
echo "  Prefill:  logs/prefill_${TIMESTAMP}.log"
echo "  Decode-A: logs/decode_a_${TIMESTAMP}.log"
echo "  Decode-B: logs/decode_b_${TIMESTAMP}.log"
echo ""
echo "To monitor logs in real-time:"
echo "  tail -f logs/prefill_${TIMESTAMP}.log"
echo "  tail -f logs/decode_a_${TIMESTAMP}.log"
echo "  tail -f logs/decode_b_${TIMESTAMP}.log"
echo ""
echo "To stop all processes:"
echo "  kill $PREFILL_PID $DECODE_A_PID $DECODE_B_PID"
echo ""
echo "Press Ctrl+C to stop all processes..."
echo ""

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "Stopping all processes..."
    kill $PREFILL_PID $DECODE_A_PID $DECODE_B_PID 2>/dev/null || true
    echo "All processes stopped."
    exit 0
}

# Trap Ctrl+C and call cleanup
trap cleanup INT TERM

# Wait for all background processes
wait
