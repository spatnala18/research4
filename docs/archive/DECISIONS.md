# Technical Decisions for Shadow Decode Prototype

**Date**: October 20, 2025  
**Phase**: Hypothesis Proof (Baseline + Load Injection)

## Platform & Hardware
- **Cluster**: College Linux cluster with H100 GPUs
- **GPU Count**: 4 H100s (80GB HBM3 each)
- **CPU Cores**: 16 cores available
- **NVLink**: Single-node NVSwitch fabric (to be confirmed with `nvidia-smi topo -m`)

## Model Configuration
- **Model**: `meta-llama/Meta-Llama-3.1-8B-Instruct`
  - Rationale: H100-optimized, realistic size, good coherence for coding tasks
- **max_model_len**: 
  - Initial: 4096 tokens (safe starting point)
  - Target: 8192 tokens (allows long-context straggler testing)
- **dtype**: bfloat16 (H100-native)

## GPU Allocation (Disaggregated Inference)
- **GPU 0**: Prefill instance (kv_producer)
- **GPU 1**: Primary decode (kv_consumer) + Load injector (co-located)
- **GPU 2**: Shadow decode (kv_consumer, clean)
- **GPU 3**: Reserved for second prefill or overflow (initially idle)

## KV Transfer Configuration
- **Connector**: P2pNcclConnector
  - Rationale: Lowest latency on NVLink/NVSwitch
  - Fallback: SharedStorageConnector (if NCCL issues)
- **KV Parallel Size**: 3 (prefill + 2 decode instances)
- **Buffer Size**: 5e9 bytes (5GB per instance)

## GPU Memory & Batch Sizes
| Instance | GPU | Memory Util | max_num_seqs | Notes |
|----------|-----|-------------|--------------|-------|
| Prefill | 0 | 0.60 | 128 | Handles bursts |
| Primary Decode | 1 | 0.65 | 96 | Moderate batching |
| Shadow Decode | 2 | 0.60 | 48 | Smaller = cleaner |
| Injector | 1 | 0.30 | 128/256 | Co-located with primary |

**Total on GPU 1**: 0.65 + 0.30 = 0.95 (intentional over-subscription for contention)

## Workload Parameters
- **Number of Requests**:
  - Development: 50 requests (~25s runtime)
  - Baseline: 100 requests (~50s runtime)
  - Final runs: 200 requests (~100s runtime)
- **Straggler Ratio**: 15% (15 out of 100 are trigger requests)
- **Seed**: 42 (for reproducibility)

### Request Characteristics
| Type | Prompt Tokens | Output Tokens | Purpose |
|------|---------------|---------------|---------|
| Normal | 50-800 | 100-250 | Typical coding assistant queries |
| Straggler Trigger | 2000-6000 | 350-500 | Long context to stress batch |

### Arrival Pattern
- **Base QPS**: 2.0 requests/sec (moderate load)
- **Burst Windows**: At t=25s and t=50s
- **Burst Intensity**: 12 requests @ 80ms spacing (12.5 req/sec)

## Load Injector Configuration
### Medium Preset (baseline contention)
- Model: facebook/opt-125m
- max_num_seqs: 128
- QPS: 10
- Expected p95 ITL increase: 30-50%

### Heavy Preset (strong contention)
- Model: facebook/opt-125m
- max_num_seqs: 256
- QPS: 20
- Expected p95 ITL increase: 50-100%+

## Detection Thresholds (for analysis)
- **Warmup Tokens**: 5 (ignore first 5 tokens for TTFT jitter)
- **Detection Multiplier**: 2.0× rolling median ITL
- **Consecutive Tokens**: 3 (must sustain for 3 tokens to flag)

## Success Criteria
- **Baseline → Injected (medium)**: p95 ITL increases by ≥30%
- **Baseline → Injected (heavy)**: p95 ITL increases by ≥50%
- **Visual Evidence**: Clear mid-stream ITL spikes in time-series plots for trigger requests

## Python Environment
- **Python Version**: 3.10 or 3.11 (vLLM preferred: 3.10)
- **vLLM Version**: ≥ 0.6.0 (disaggregated prefill support)
- **PyTorch**: ≥ 2.1.0 (CUDA 12.1+ for H100)
- **CUDA**: 12.1+ (H100 optimizations)

## Data Storage
- **Workload Files**: `data/workloads/`
- **Run Results**: `data/runs/{run_type}_{timestamp}/`
- **Analysis Output**: `data/analysis/`
- **Logs**: Per-run directories (JSONL for tokens, JSON for summaries)

## Experiment Workflow
1. Generate synthetic workload → `data/workloads/synth_100req_seed42.json`
2. Run baseline (no injector) → `data/runs/baseline_run1/`
3. Run injected-medium → `data/runs/injected_medium_run1/`
4. Run injected-heavy → `data/runs/injected_heavy_run1/`
5. Analyze & visualize → `data/analysis/`

## Next Phase (Post-Hypothesis)
After proving stragglers exist:
- Implement straggler detection (real-time ITL monitoring)
- Add checkpoint/restart mechanism
- Launch shadow decode for rescue
- Measure tail latency improvements
