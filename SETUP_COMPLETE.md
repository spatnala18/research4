# Setup Complete - Ready to Run Experiments

## ✅ What's Been Done

### 1. Environment Setup
- ✅ Created Python virtual environment at `venv/`
- ✅ Installed all dependencies (vLLM 0.11.0, PyTorch 2.8.0, etc.)
- ✅ Set HuggingFace token for model access
- ✅ Created activation script: `activate.sh`

### 2. Hardware Verification
- ✅ 4x NVIDIA H100 80GB GPUs available
- ✅ NVLink NV18 connectivity confirmed (all GPUs interconnected)
- ✅ CUDA 12.9 available (meets ≥12.1 requirement)
- ✅ Python 3.10.13 (correct version)

### 3. Configuration Fixes
- ✅ Fixed YAML syntax errors in config files
- ✅ Workload generation tested successfully (50 requests)

### 4. Generated Files
- ✅ `data/workloads/synth_50req_seed42.json` - Test workload with 50 requests

## 📋 Next Steps to Run Experiments

### Step 1: Start vLLM Instances (15-20 minutes)
This will launch 3 vLLM instances with disaggregated prefill/decode:

```bash
cd /home/hice1/spatnala8/scratch/sysml/project/research4
source activate.sh
./scripts/start_vllm_instances.sh
```

**What happens:**
- Downloads Llama-3.1-8B model (~16GB) if not cached
- Starts prefill instance on GPU 0 (port 8100)
- Starts primary decode on GPU 1 (port 8200)  
- Starts shadow decode on GPU 2 (port 8300)
- Takes 2-5 minutes per instance to load model

**Monitor logs:**
```bash
tail -f logs/vllm/prefill.log
tail -f logs/vllm/primary_decode.log
tail -f logs/vllm/shadow_decode.log
```

### Step 2: Run Baseline Experiment (~1-2 minutes)
Once all instances are ready, run baseline (no GPU contention):

```bash
source activate.sh
python experiments/baseline.py --workload data/workloads/synth_50req_seed42.json
```

**Output:** Results saved to `data/runs/baseline_<timestamp>/`

### Step 3: Run Injected Experiment (~1-2 minutes)
Run with GPU contention using load injector:

```bash
source activate.sh
python experiments/run_injected.py \
    --workload data/workloads/synth_50req_seed42.json \
    --preset medium
```

**Output:** Results saved to `data/runs/injected_medium_<timestamp>/`

### Step 4: Analyze Results
Compare baseline vs injected to see straggler impact:

```bash
source activate.sh
python analysis/compute_metrics.py \
    --runs data/runs/baseline_* data/runs/injected_medium_*
```

**Expected:**
- Baseline p95 ITL: ~X ms
- Injected p95 ITL: ~Y ms  
- Increase: ≥30% (proves stragglers exist!)

### Step 5: Visualizations
Generate plots:

```bash
source activate.sh
python analysis/plot_latency.py \
    --baseline data/runs/baseline_<timestamp> \
    --injected data/runs/injected_medium_<timestamp> \
    --output-dir data/analysis
```

**Output:** CDF and boxplot PDFs in `data/analysis/`

## 🛠️ Troubleshooting

### If vLLM startup fails:
1. Check GPU availability: `nvidia-smi`
2. Check logs: `tail -100 logs/vllm/*.log`
3. Kill and restart: `pkill -f vllm && ./scripts/start_vllm_instances.sh`

### If out of memory:
1. Reduce `gpu_memory_utilization` in `config/vllm_config.yaml`
2. Change from 0.65 → 0.55 for primary decode
3. Restart vLLM instances

### If model download fails:
1. Check HF token: `echo $HF_TOKEN`
2. Verify model access at https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct
3. Re-source activate.sh to set token

## 📊 Expected Runtime

- **Model download (first time only):** 5-10 minutes
- **vLLM startup (3 instances):** 10-15 minutes
- **Baseline experiment (50 req):** 30 seconds
- **Injected experiment (50 req):** 30 seconds
- **Analysis + plots:** 10 seconds
- **Total (first run):** ~30 minutes
- **Total (subsequent runs):** ~15 minutes

## 🔍 Validation Checklist

Before running experiments, verify:
- [ ] All 4 GPUs show 0% utilization in `nvidia-smi`
- [ ] No existing vLLM processes: `pgrep -f vllm` (should be empty)
- [ ] Disk space available: `df -h .` (need ~20GB free)
- [ ] HF_TOKEN is set: `echo $HF_TOKEN`

## 💡 Tips

1. **Always source activate.sh** before running any command
2. **Monitor GPU usage** during experiments: `watch -n 1 nvidia-smi`
3. **Keep logs** - they're useful for debugging
4. **Start small** - Test with 50 requests before scaling to 100/200
5. **One experiment at a time** - Don't run baseline and injected simultaneously

## 📁 Directory Structure

```
research4/
├── activate.sh              # Source this first!
├── venv/                    # Virtual environment
├── config/                  # Fixed YAML configs
├── data/
│   ├── workloads/          # Generated synthetic workloads
│   ├── runs/               # Experiment results (will be created)
│   └── analysis/           # Plots and aggregated metrics
├── logs/
│   └── vllm/              # vLLM instance logs (will be created)
├── scripts/               # Helper scripts
├── src/                   # Source code
├── experiments/           # Experiment runners
└── analysis/             # Analysis scripts
```

## 🎯 Success Criteria

Experiments are successful if:
1. All 3 vLLM instances start without errors
2. Baseline completes all 50 requests
3. Injected completes all 50 requests  
4. p95 ITL increases by ≥30% (baseline → injected)
5. Plots show clear ITL spikes during injection

---

**Ready to start?** Run this:
```bash
cd /home/hice1/spatnala8/scratch/sysml/project/research4
source activate.sh
./scripts/start_vllm_instances.sh
```

Good luck! 🚀
