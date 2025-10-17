# V1 Production Inference System

A clean, production-grade inference system for vLLM with comprehensive GPU monitoring and metrics.

## ✅ What's Working

The system successfully:
- ✅ Loads models with vLLM (tested with DialoGPT-small)
- ✅ Monitors GPU metrics in real-time (utilization, memory, temperature, power)
- ✅ Runs batch inference with per-request metrics
- ✅ Exports comprehensive results (JSON, text summaries)
- ✅ Provides clean error handling and recovery suggestions
- ✅ Uses production-grade logging throughout

## Architecture

```
src/
├── monitoring/
│   └── gpu_monitor.py          # GPU metrics via pynvml
├── serving/
│   ├── vllm_engine.py          # vLLM wrapper with stats
│   └── inference_runner.py     # Main entry point
└── utils/                      # (Future: metrics, config helpers)

configs/
└── inference_config.yaml       # Model, sampling, monitoring config

data/
└── prompts/
    └── test_prompts.txt        # Input prompts

experiments/
└── runs/
    └── YYYYMMDD_HHMMSS/        # Per-run outputs
        ├── config.yaml
        ├── results.json
        ├── stats.json
        ├── gpu_snapshots.json
        ├── gpu_history.json
        └── summary.txt
```

## Quick Start

### 1. Run with config file (recommended)

```bash
python -m src.serving.inference_runner --config configs/inference_config.yaml
```

### 2. Run with CLI args (quick test)

```bash
# Test with gpt2
python -m src.serving.inference_runner \
  --model gpt2 \
  --prompts "Hello!" "What is AI?" \
  --max-tokens 50 \
  --temperature 0.7

# Test with DialoGPT
python -m src.serving.inference_runner \
  --model microsoft/DialoGPT-small \
  --prompts "Tell me a joke" \
  --max-tokens 30 \
  --gpu-mem 0.3
```

## Features

### GPU Monitoring
- **Real-time metrics**: utilization %, memory (used/total), temperature, power, clock speeds
- **Snapshots**: baseline, post-load, post-inference
- **Background monitoring**: continuous sampling during inference
- **Export**: JSON format for analysis

### Inference Engine
- **Production-ready vLLM wrapper** with clean API
- **Error handling**: GPU OOM, model load failures with recovery suggestions
- **Statistics**: per-request latency, tokens/sec, aggregate throughput
- **Warmup**: automatic CUDA graph compilation

### Results Export
Every run creates a timestamped directory with:
- `results.json` - Per-request inference results
- `stats.json` - Aggregate engine statistics
- `gpu_snapshots.json` - GPU state at key points
- `gpu_history.json` - Full monitoring timeline
- `summary.txt` - Human-readable summary
- `config.yaml` - Exact config used

## Configuration

Edit `configs/inference_config.yaml` to customize:

```yaml
model:
  name: "microsoft/DialoGPT-small"
  gpu_memory_utilization: 0.3  # 0.0-1.0
  tensor_parallel_size: 1      # Number of GPUs
  
sampling:
  temperature: 0.7
  max_tokens: 50
  
prompts:
  file: "data/prompts/test_prompts.txt"
  
monitoring:
  gpu:
    monitor_interval: 0.5  # seconds
```

## Example Output

```
================================================================================
Starting inference run: 20251011_182928
================================================================================

--- GPU Initialization ---
GPU0 [NVIDIA H100 80GB HBM3] Util: 0.0% | Mem: 24.5/79.6 GB (30.8%)
  Temp: 42°C | Power: 134.8W/700.0W | SM: 1980 MHz
...

--- Model Loading ---
Loading model: microsoft/DialoGPT-small
✅ Model loaded in 43.34s
✅ Warmup completed in 0.28s

GPU state after model load:
GPU0 [NVIDIA H100 80GB HBM3] Util: 0.0% | Mem: 48.5/79.6 GB (60.9%)

--- Inference ---
Generating 8 prompts with max_tokens=50
✅ Generated 8 responses in 546.76ms

--- Statistics ---
Total requests: 8
Avg latency: 68.34ms per request
Avg throughput: 217.6 tokens/sec

✅ Run completed: 20251011_182928
📁 Results saved to: experiments/runs/20251011_182928
```

## Next Steps

### Scale to Mixtral (multi-GPU)
```yaml
model:
  name: "mistralai/Mixtral-8x7B-Instruct-v0.1"
  gpu_memory_utilization: 0.9
  tensor_parallel_size: 4  # Use all 4 H100s
```

### Enable advanced features
- **Prefix caching**: Set `enable_prefix_caching: true` in engine init
- **Speculative decoding**: Configure draft model
- **Server mode**: Build OpenAI-compatible API server (next phase)

### Analysis
All metrics are exported to JSON. Use Python/pandas for analysis:

```python
import json
import pandas as pd

# Load results
with open("experiments/runs/20251011_182928/results.json") as f:
    results = json.load(f)

df = pd.DataFrame(results)
print(df[["num_generated_tokens", "latency_ms", "tokens_per_second"]].describe())

# Load GPU history
with open("experiments/runs/20251011_182928/gpu_history.json") as f:
    history = json.load(f)
# Plot GPU utilization over time
```

## Troubleshooting

### GPU OOM during model load
- Reduce `gpu_memory_utilization` (e.g., 0.8 → 0.7)
- Increase `tensor_parallel_size` to use more GPUs
- Use a smaller model

### GPU OOM during inference
- Reduce batch size (number of prompts)
- Reduce `max_tokens`
- Reduce `gpu_memory_utilization`

### CUDA graphs errors
- Set `enforce_eager: true` in config (disables CUDA graphs, slower but more stable)

### Slow first run
- CUDA graph compilation takes ~10s on first run
- Subsequent runs are faster
- Warmup is automatic

## Dependencies

```
torch==2.5.1+cu121
vllm==0.7.3
pynvml  (for GPU monitoring)
pyyaml  (for config)
```

Install with:
```bash
uv pip install pynvml pyyaml
```

## Code Quality Features

- ✅ Type hints throughout
- ✅ Dataclasses for structured data
- ✅ Context managers for resource cleanup
- ✅ Comprehensive logging with levels
- ✅ Error handling with recovery suggestions
- ✅ Modular, testable design

## Testing

```bash
# Quick test with small model
python -m src.serving.inference_runner \
  --model gpt2 \
  --prompts "test" \
  --max-tokens 10

# Full config test
python -m src.serving.inference_runner --config configs/inference_config.yaml
```
