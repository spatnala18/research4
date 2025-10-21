#!/bin/bash
# Quick Start - TensorRT-LLM Straggler Detection
# Branch: tensorrt-llm

cat << 'EOF'
╔══════════════════════════════════════════════════════════════════╗
║         TensorRT-LLM Straggler Detection Experiment             ║
╚══════════════════════════════════════════════════════════════════╝

📋 HYPOTHESIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Co-locating workload on decode GPU → ≥30% ITL p95 increase
Shadow decode (clean GPU) → <10% ITL p95 increase
Proves: Stragglers are GPU-local, detectable via tail latency

🏗️  ARCHITECTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
┌──────────┐
│ Prefill  │  GPU 0, Port 8100 (Clean)
└────┬─────┘
     │ KV Cache
     ├─────────────┬─────────────┐
     ▼             ▼             ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│ Primary  │  │   Load   │  │  Shadow  │
│  Decode  │  │ Injector │  │  Decode  │
│  GPU 1   │  │  GPU 1   │  │  GPU 2   │
│Port 8200 │  │Port 9999 │  │Port 8300 │
└──────────┘  └──────────┘  └──────────┘
    ↑ Expect        ↑ Creates     ↑ Control
    Stragglers      Contention    (Flat)

📊 METRICS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• ITL (Inter-Token Latency) p50/p95/p99 ← PRIMARY METRIC
• TTFT (Time to First Token)
• E2E (End-to-End Latency)

🔬 EXPERIMENTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Baseline:  Primary decode, no injection     → ITL_baseline
2. Medium:    Primary decode, 10 QPS injection → ITL ↑ ~20-30%
3. Heavy:     Primary decode, 20 QPS injection → ITL ↑ ~40-50%
4. Shadow:    Shadow decode, heavy injection   → ITL ≈ baseline

✅ SUCCESS = Primary ≥30%, Shadow <10%

📁 KEY FILES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SUMMARY.md              - What we're doing & why
HYPOTHESIS_AND_PLAN.md  - Detailed experimental design
TENSORRT_SETUP.md       - Installation & configuration guide
PROBLEM_ANALYSIS.md     - vLLM issues (why we pivoted)

🚀 QUICK START
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. Install TensorRT-LLM
pip install tensorrt_llm -U --pre --extra-index-url https://pypi.nvidia.com

# 2. Convert model to TRT engines
trtllm-build --checkpoint_dir meta-llama/Meta-Llama-3.1-8B-Instruct \
             --output_dir engines/llama-3.1-8b-prefill \
             --max_batch_size 128 --use_inflight_batching

trtllm-build --checkpoint_dir meta-llama/Meta-Llama-3.1-8B-Instruct \
             --output_dir engines/llama-3.1-8b-decode \
             --max_batch_size 96 --use_inflight_batching

# 3. Start instances
bash scripts/start_trt_instances.sh

# 4. Run experiments
python experiments/baseline_trt.py
python experiments/injected_trt.py --preset medium
python experiments/injected_trt.py --preset heavy

# 5. Analyze results
python scripts/analyze_results.py

⏱️  TIMELINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Phase 1: TRT-LLM Setup       3-4 hours
Phase 2: Orchestration        2-3 hours
Phase 3: Workload & Injection 1-2 hours
Phase 4: Experiments          1 hour
Phase 5: Analysis             2-3 hours
                              ─────────
Total:                        9-13 hours

🎯 NEXT STEPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[ ] Install TensorRT-LLM
[ ] Convert Llama-3.1-8B engines
[ ] Test single request (prefill → decode)
[ ] Implement orchestrator with KV cache
[ ] Generate workload (100 requests)
[ ] Implement load injector
[ ] Run all 4 experiments
[ ] Analyze & validate hypothesis

🔧 TROUBLESHOOTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Check GPUs
nvidia-smi

# Check TRT-LLM
python -c "import tensorrt_llm; print(tensorrt_llm.__version__)"

# View logs
tail -f logs/tensorrt/prefill.log

# Check ports
lsof -ti:8100,8200,8300

For detailed help, see TENSORRT_SETUP.md

EOF
