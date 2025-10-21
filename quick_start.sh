#!/bin/bash
# Quick Start Script for Research4 Experiments
# Run this after vLLM instances are started

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}=== Research4 Quick Start ===${NC}"
echo ""

# Activate environment
source activate.sh

# Check if vLLM instances are running
echo -e "${YELLOW}Checking vLLM instances...${NC}"
if ! curl -s http://localhost:8100/health > /dev/null 2>&1; then
    echo -e "${RED}✗ Prefill instance (port 8100) not ready${NC}"
    echo "  Run: ./scripts/start_vllm_instances.sh"
    exit 1
fi
if ! curl -s http://localhost:8200/health > /dev/null 2>&1; then
    echo -e "${RED}✗ Primary decode (port 8200) not ready${NC}"
    echo "  Run: ./scripts/start_vllm_instances.sh"
    exit 1
fi
if ! curl -s http://localhost:8300/health > /dev/null 2>&1; then
    echo -e "${RED}✗ Shadow decode (port 8300) not ready${NC}"
    echo "  Run: ./scripts/start_vllm_instances.sh"
    exit 1
fi

echo -e "${GREEN}✓ All vLLM instances are ready!${NC}"
echo ""

# Generate workload if needed
WORKLOAD="data/workloads/synth_50req_seed42.json"
if [ ! -f "$WORKLOAD" ]; then
    echo -e "${YELLOW}Generating workload...${NC}"
    python scripts/generate_workload.py --num-requests 50 --seed 42
else
    echo -e "${GREEN}✓ Workload already exists: $WORKLOAD${NC}"
fi
echo ""

# Run baseline
echo -e "${YELLOW}Running baseline experiment...${NC}"
python experiments/baseline.py --workload "$WORKLOAD"
echo ""

# Run injected
echo -e "${YELLOW}Running injected experiment (medium)...${NC}"
python experiments/run_injected.py --workload "$WORKLOAD" --preset medium
echo ""

# Analyze results
echo -e "${YELLOW}Analyzing results...${NC}"
python analysis/compute_metrics.py --runs data/runs/baseline_* data/runs/injected_medium_*
echo ""

echo -e "${GREEN}=== Experiments Complete! ===${NC}"
echo ""
echo "Results saved to: data/runs/"
echo "To generate plots, run:"
echo "  python analysis/plot_latency.py --baseline data/runs/baseline_* --injected data/runs/injected_medium_* --output-dir data/analysis"
