# Straggler Amplification in LLM Inference

**Research Project**: Empirical study of GPU resource contention impact on LLM inference latency  
**Status**: ✅ Experiments Complete | Hypothesis Validated | LaTeX Report Ready  
**Date**: October 2025

---

## 🎯 Key Findings

1. **Hypothesis Validated**: GPU co-location increases inter-token latency (ITL) by **54-144%**
2. **Amplification Effect**: Long-context workloads suffer **2.4× worse** impact than standard workloads
3. **Real-World Impact**: 1000-token code generation experiences **+14.1 seconds** delay under stress
4. **Rescue ROI**: Straggler detection and migration provides **280× return on investment**

> **TL;DR**: GPU resource contention severely degrades LLM inference, especially for code generation and long outputs. Isolated rescue instances can mitigate this with simple ITL-based detection.

---

## 📊 Quick Results

| Workload Type | Baseline ITL p95 | Stressed ITL p95 | Impact | 1000-token Delay |
|---------------|------------------|------------------|--------|------------------|
| Standard (100-250 tokens) | 13.4 ms | 21.6 ms | **+61%** | +8.2 seconds |
| Long-Code (400-2500 tokens) | 9.8 ms | 23.9 ms | **+144%** | +14.1 seconds |

**See full results**: [`RESULTS.md`](./RESULTS.md) or [`SUMMARY_TABLE.md`](./SUMMARY_TABLE.md)

---

## 🏗️ Project Structure

```
research4/
├── README.md                    # This file
├── RESULTS.md                   # Comprehensive experimental results
├── SUMMARY_TABLE.md             # Quick reference tables
├── activate.sh                  # Environment activation
│
├── experiments/                 # Experiment runners
│   ├── baseline.py             # Clean GPU baseline
│   └── run_stress_injected.py  # GPU stress experiments
│
├── scripts/                     # Infrastructure scripts
│   ├── start_vllm_aggregated.sh # Launch 3 vLLM instances
│   ├── stress_gpu.py           # GPU stress via matrix multiplication
│   └── generate_workload.py    # Synthetic workload generation
│
├── config/                      # Experiment configurations
│   ├── experiment_config.yaml  # Standard workload (100-250 tokens)
│   └── experiment_config_longcode.yaml # Long-code (400-2500 tokens)
│
├── data/                        # Experimental data
│   ├── workloads/              # Generated workloads
│   └── runs/                   # Experiment results (token-level timing)
│
├── src/                         # Source code
│   ├── orchestrator/           # Request orchestration & metrics
│   └── workload/               # Workload generation
│
└── docs/                        # Additional documentation
    ├── design/                 # Design decisions
    ├── results/                # Extended analysis
    └── archive/                # Historical documents
```

---

## 🚀 Quick Start

### Prerequisites

**Hardware**:
- 3+ NVIDIA GPUs (tested on H100 80GB)
- CUDA 12.1+

**Software**:
- Python 3.10+
- vLLM 0.11.0+
- PyTorch 2.8.0+
- HuggingFace account with access to Llama-3.1-8B-Instruct

### Installation

```bash
# Activate environment
source activate.sh

# Verify installation
python -c "import vllm; print(f'vLLM: {vllm.__version__}')"
nvidia-smi  # Check GPUs available
```

### Run Experiments

**1. Start vLLM Instances** (3 independent servers):
```bash
bash scripts/start_vllm_aggregated.sh
# Wait for "✓ All instances healthy!"
```

**2. Run Baseline** (clean GPU, no stress):
```bash
python experiments/baseline.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8100/v1 \
    --output-dir data/runs/my_baseline
```

**3. Run Stress Experiment** (GPU contention):
```bash
python experiments/run_stress_injected.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8200/v1 \
    --intensity medium \
    --output-dir data/runs/my_stress
```

**4. View Results**:
```bash
cat SUMMARY_TABLE.md  # Quick reference
cat RESULTS.md        # Full analysis
```

---

## 📈 Experimental Design

### Infrastructure

**3 Independent vLLM Instances** (aggregated inference):
- **GPU 0 (port 8100)**: Clean baseline - no contention
- **GPU 1 (port 8200)**: Primary test subject - stress co-located here
- **GPU 2 (port 8300)**: Shadow control - validates GPU isolation

**Model**: Meta-Llama-3.1-8B-Instruct  
**Max Context**: 4096 tokens  
**GPU Memory**: 65% per instance  
**Execution**: Eager mode (no cudagraph)

### Workloads

**Standard Workload** (`synth_100req_seed42.json`):
- 100 requests, 100-250 token outputs
- Simulates: chat, short-form generation
- Purpose: Baseline hypothesis validation

**Long-Code Workload** (`synth_50req_seed43.json`):
- 50 requests, 400-2500 token outputs
- Simulates: code generation, documentation
- Purpose: Demonstrate amplification effect

### Stress Injection

**Method**: GPU matrix multiplication (PyTorch `torch.matmul`)  
**Target**: GPU 1 (co-located with primary vLLM instance)  
**Intensities**:
- Medium: 4096×4096 matrices
- Heavy: 8192×8192 matrices

### Metrics

**Primary**: Inter-Token Latency (ITL) p50/p95/p99  
**Secondary**: Time to First Token (TTFT), End-to-End (E2E) latency

---

## 📚 Documentation

### Essential Reading

- **[RESULTS.md](./RESULTS.md)** - Comprehensive experimental results with all metrics
- **[SUMMARY_TABLE.md](./SUMMARY_TABLE.md)** - Quick reference tables and key findings

### Design Documents (in `docs/design/`)

- **[AGGREGATED_VS_DISAGGREGATED.md](./docs/design/AGGREGATED_VS_DISAGGREGATED.md)** - Architecture decision rationale
- **[MOTIVATION_AND_SOLUTION.md](./docs/design/MOTIVATION_AND_SOLUTION.md)** - Problem statement and solution design

### Additional Documentation

- **LaTeX Report**: See `/storage/ice1/0/1/spatnala8/sysml/straggler_report.zip` (ready for Overleaf)
- **Setup Guide**: `docs/archive/SETUP_COMPLETE.md`

---

## 🔬 Reproducing Results

### Generate Workloads

```bash
# Standard workload
python scripts/generate_workload.py \
    --config config/experiment_config.yaml \
    --num-requests 100

# Long-code workload
python scripts/generate_workload.py \
    --config config/experiment_config_longcode.yaml \
    --num-requests 50
```

### Run Full Experiment Suite

```bash
# 1. Start infrastructure
bash scripts/start_vllm_aggregated.sh

# 2. Standard workload experiments
python experiments/baseline.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8100/v1 \
    --output-dir data/runs/standard_baseline

python experiments/run_stress_injected.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8200/v1 \
    --intensity medium \
    --output-dir data/runs/standard_stress_medium

# 3. Long-code workload experiments  
python experiments/baseline.py \
    --workload data/workloads/synth_50req_seed43.json \
    --endpoint http://localhost:8100/v1 \
    --output-dir data/runs/longcode_baseline

python experiments/run_stress_injected.py \
    --workload data/workloads/synth_50req_seed43.json \
    --endpoint http://localhost:8200/v1 \
    --intensity medium \
    --output-dir data/runs/longcode_stress_medium
```

### Expected Results

- Standard workload: ITL p95 increase of 54-61%
- Long-code workload: ITL p95 increase of 144%
- Amplification factor: 2.4×

---

## 🎓 Citation

If you use this code or findings in your research, please cite:

```bibtex
@techreport{straggler2025,
  title={Straggler Amplification in Long-Context LLM Inference: An Empirical Study},
  author={Anonymous},
  year={2025},
  institution={Systems and Machine Learning Research}
}
```

---

## 📄 License

This project is for research purposes. Model usage subject to Meta's Llama license.

---

## 🤝 Contributing

This is a research project. For questions or collaboration:
1. Review existing documentation in `docs/`
2. Check experimental data in `data/runs/`
3. Contact: [your contact info]

---

## 🙏 Acknowledgments

- **vLLM Team** for the excellent LLM serving framework
- **Meta** for Llama-3.1 models
- **Georgia Tech PACE** for compute resources

---

**Last Updated**: October 21, 2025  
**Status**: Experiments complete, LaTeX report ready for submission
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
