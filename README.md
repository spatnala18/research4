# Straggler Detection in Disaggregated LLM Inference

This repository contains an experimental framework for proving that **mid-decode stragglers exist and hurt tail latency** in vLLM's disaggregated inference setup. The project uses synthetic workloads and load injection to create GPU contention, measuring the impact on inter-token latency (ITL) percentiles.

## Overview

**Goal:** Prove that stragglers exist during the decode phase and significantly increase p95/p99 ITL under load.

**Approach:**
1. Use vLLM's disaggregated prefill architecture (P2pNcclConnector)
2. Generate synthetic workload with "straggler trigger" requests (long context)
3. Inject competing load on the decode GPU to create contention
4. Measure ITL increase: target ≥30% p95 increase from baseline to injected

**Hardware Requirements:**
- 4x H100 GPUs (80GB HBM3) with NVLink/NVSwitch
- 16 CPU cores
- Linux (tested on cluster environment)

## Prerequisites

- Python 3.10 or 3.11
- CUDA 12.1+
- vLLM ≥0.6.0 (with disaggregated prefill support)
- Access to `meta-llama/Meta-Llama-3.1-8B-Instruct` model (may require HuggingFace token)

## Installation

```bash
# Clone the repository
cd research4

# Install dependencies
pip install -r requirements.txt

# Verify vLLM installation
python -c "import vllm; print(f'vLLM version: {vllm.__version__}')"

# Check GPU topology (ensure NVLink connectivity)
nvidia-smi topo -m
```

## Quick Start

### 1. Generate Workload

```bash
# Generate 200-request workload with seed 42
python scripts/generate_workload.py --num-requests 200 --seed 42

# Output: data/workloads/synth_200req_seed42.json
```

### 2. Start vLLM Instances

```bash
# Launch 3 vLLM instances (prefill, primary decode, shadow decode)
./scripts/start_vllm_instances.sh

# Wait for "All instances are healthy!" message
# PIDs saved to logs/vllm/*.pid
```

### 3. Run Baseline Experiment

```bash
# Run without load injection
python experiments/baseline.py --workload data/workloads/synth_200req_seed42.json

# Results saved to data/runs/baseline_<timestamp>/
```

### 4. Run Injected Experiment

```bash
# Run with medium load injection
python experiments/run_injected.py \
    --workload data/workloads/synth_200req_seed42.json \
    --preset medium

# Results saved to data/runs/injected_medium_<timestamp>/
```

### 5. Analyze Results

```bash
# Compare baseline vs injected
python analysis/compute_metrics.py \
    --runs data/runs/baseline_* data/runs/injected_medium_*

# Expected output: p95 ITL increase ≥30%
```

### 6. Generate Visualizations

```bash
# Create CDF and boxplot figures
python analysis/plot_latency.py \
    --baseline data/runs/baseline_20250101_120000 \
    --injected data/runs/injected_medium_20250101_121000 \
    --output-dir data/analysis

# Outputs:
# - itl_cdf_comparison.png
# - e2e_cdf_comparison.png
# - itl_boxplot_comparison.png
```

## Project Structure

```
research4/
├── DECISIONS.md                # All technical decisions
├── ASSUMPTIONS.md              # Assumptions and validation checklist
├── requirements.txt            # Python dependencies
├── config/
│   ├── vllm_config.yaml       # vLLM instance configs
│   └── experiment_config.yaml # Workload generation params
├── src/
│   ├── common/                # Shared types and utilities
│   │   ├── types.py
│   │   └── utils.py
│   ├── workload/              # Workload generation & injection
│   │   ├── generator.py
│   │   ├── prompts.py
│   │   └── injector.py
│   ├── orchestrator/          # Request orchestration & metrics
│   │   ├── client.py
│   │   └── metrics.py
│   └── checkpoint/            # Future: shadow decode (placeholder)
├── scripts/
│   ├── generate_workload.py  # CLI workload generator
│   └── start_vllm_instances.sh # vLLM launcher
├── experiments/
│   ├── baseline.py           # Baseline runner
│   └── run_injected.py       # Injected runner
├── analysis/
│   ├── compute_metrics.py    # Global statistics
│   └── plot_latency.py       # Visualization
└── data/                      # Generated data (gitignored)
    ├── workloads/
    ├── runs/
    └── analysis/
```

## Configuration

### GPU Allocation
| GPU | Role | vLLM Instance | Port | Memory Util |
|-----|------|---------------|------|-------------|
| 0 | Prefill | kv_producer (rank=0) | 8100 | 0.60 |
| 1 | Primary Decode + Injector | kv_consumer (rank=1) | 8200 | 0.65 + 0.30 |
| 2 | Shadow Decode | kv_consumer (rank=2) | 8300 | 0.60 |
| 3 | Reserved | - | - | - |

### Load Injector Presets
- **Medium:** 128 seqs, 10 QPS (target: 30-50% ITL increase)
- **Heavy:** 256 seqs, 20 QPS (target: 50-100% ITL increase)

## Troubleshooting

### Issue: "Import could not be resolved" errors
- **Cause:** Dependencies not installed on dev machine
- **Fix:** Run `pip install -r requirements.txt` on cluster

### Issue: vLLM health check timeout
- **Cause:** NVLink not available or CUDA version mismatch
- **Fix:** Verify `nvidia-smi topo -m` shows NVLink, check `nvcc --version` ≥12.1

### Issue: Model access denied
- **Cause:** Meta-Llama models are gated
- **Fix:** Accept terms on HuggingFace, then `export HF_TOKEN=<your_token>`

### Issue: Out of memory errors
- **Cause:** Memory util settings too high
- **Fix:** Reduce `gpu_memory_utilization` in `config/vllm_config.yaml`

## Success Criteria

**Hypothesis Proved If:**
- Baseline p95 ITL: ~X ms
- Injected p95 ITL: ~Y ms
- Increase: (Y - X) / X ≥ 30%

## Future Work (Post-Hypothesis)

After proving stragglers exist, implement shadow decode rescue:
1. Real-time straggler detection (`src/orchestrator/detector.py`)
2. KV checkpoint extraction (`src/checkpoint/kv_manager.py`)
3. Shadow decode launcher (`src/checkpoint/shadow_launcher.py`)
4. Ablation studies (`experiments/ablation.py`)

## Authors

- Sanjay (sanjay-dev branch)
- Course: SysML (Fall 2025)

## License

Academic/Research Use Only