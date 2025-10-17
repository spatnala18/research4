# Building LLM Inference Systems from Scratch: A Top-Down Guide

**Author:** Understanding through our V1 Production System  
**Date:** October 12, 2025  
**Context:** This document explains how modern LLM inference systems work, from high-level architecture to low-level GPU mechanics, using our codebase as a working example.

---

## Table of Contents

1. [High-Level: What is an LLM Inference System?](#1-high-level-what-is-an-llm-inference-system)
2. [System Architecture: The Four Pillars](#2-system-architecture-the-four-pillars)
3. [Layer 1: Configuration & Input Management](#3-layer-1-configuration--input-management)
4. [Layer 2: GPU Resource Management](#4-layer-2-gpu-resource-management)
5. [Layer 3: Model Loading & Memory Management](#5-layer-3-model-loading--memory-management)
6. [Layer 4: Inference Execution & Generation](#6-layer-4-inference-execution--generation)
7. [Layer 5: Monitoring & Observability](#7-layer-5-monitoring--observability)
8. [Layer 6: Results & Metrics Export](#8-layer-6-results--metrics-export)
9. [Production Considerations](#9-production-considerations)
10. [Advanced Topics](#10-advanced-topics)

---

## 1. High-Level: What is an LLM Inference System?

### The Fundamental Problem

You have:
- A **trained LLM** (billions of parameters stored as weights)
- **User prompts** (text inputs)
- **GPUs** (powerful but constrained hardware)

You need:
- **Generated text** (model outputs)
- **Fast response times** (low latency)
- **High throughput** (many requests/second)
- **Efficient GPU usage** (maximize hardware utilization)

### The Solution: An Inference System

An inference system is software that:
1. **Loads** the model weights into GPU memory
2. **Manages** GPU resources efficiently
3. **Processes** input prompts through the model
4. **Generates** output tokens autoregressively
5. **Monitors** performance and resource usage
6. **Scales** to handle production workloads

### Our V1 System: A Minimal Production Example

```
User Prompts → Config → GPU Monitor → vLLM Engine → Generation → Results + Metrics
```

This is the simplest production-ready architecture. Everything else (batching, caching, multi-GPU, serving APIs) builds on this foundation.

---

## 2. System Architecture: The Four Pillars

Every LLM inference system has four fundamental components:

### Pillar 1: **Resource Management**
- **What**: Allocate and monitor GPU memory, compute, and bandwidth
- **Why**: GPUs are expensive and constrained; OOM (out-of-memory) crashes are common
- **Our Implementation**: `src/monitoring/gpu_monitor.py`
- **Key Decisions**: 
  - How much GPU memory to allocate to the model vs KV cache?
  - How to detect and recover from OOM?
  - How to monitor utilization in real-time?

### Pillar 2: **Model Serving**
- **What**: Load model weights, manage inference lifecycle
- **Why**: Models are huge (10s of GB), loading is slow, inference is compute-intensive
- **Our Implementation**: `src/serving/vllm_engine.py`
- **Key Decisions**:
  - Which inference framework? (vLLM, TensorRT-LLM, SGLang)
  - FP16, BF16, or INT8 quantization?
  - Eager mode vs CUDA graphs?

### Pillar 3: **Request Processing**
- **What**: Queue, batch, and route user requests
- **Why**: Batching improves throughput; routing enables multi-GPU
- **Our Implementation**: `src/serving/inference_runner.py` (basic batching)
- **Key Decisions**:
  - Continuous batching or static batching?
  - How to handle variable-length sequences?
  - Priority queues for different request types?

### Pillar 4: **Observability**
- **What**: Log, monitor, and export metrics
- **Why**: Production systems need debugging, optimization, and SLA monitoring
- **Our Implementation**: `src/utils/metrics.py` + structured logging
- **Key Decisions**:
  - What metrics to track? (latency, throughput, GPU util, memory)
  - How to export? (logs, JSON, Prometheus, traces)
  - Real-time vs post-hoc analysis?

---

## 3. Layer 1: Configuration & Input Management

### The Configuration Problem

An LLM inference system has dozens of knobs:
- Model selection (`microsoft/DialoGPT-small` vs `mistralai/Mixtral-8x7B`)
- Sampling parameters (temperature, top-p, max tokens)
- Resource limits (GPU memory utilization, timeout)
- Monitoring settings (snapshot interval, metrics export)

**Anti-pattern**: Hardcoding these in the script leads to:
- Rerunning code for every experiment
- No reproducibility (what config produced this result?)
- Difficult debugging (which parameter caused the crash?)

### Our Solution: YAML Configuration

**File**: `configs/inference_config.yaml`

```yaml
model:
  name: "microsoft/DialoGPT-small"
  tensor_parallel_size: 1
  gpu_memory_utilization: 0.3
  trust_remote_code: true

sampling:
  temperature: 0.7
  max_tokens: 100
  top_p: 0.9

monitoring:
  snapshot_interval: 1.0
  enable_live_monitor: true
```

### Why This Works

1. **Separation of Concerns**: Code handles "how", config handles "what"
2. **Version Control**: Git-track configs for reproducibility
3. **Easy Experimentation**: Change one line, rerun, compare results
4. **Validation**: Load config first, fail fast if invalid

### Implementation Pattern

```python
# src/utils/config.py
import yaml
from pathlib import Path

def load_config(config_path: str) -> dict:
    """Load and validate YAML config"""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Validation
    assert "model" in config, "Config must specify model"
    assert config["model"]["tensor_parallel_size"] <= torch.cuda.device_count()
    
    return config
```

### Input Management: Prompt Handling

Prompts can come from:
1. **Files** (`data/prompts/test_prompts.txt`) - batch inference
2. **CLI arguments** - quick testing
3. **API requests** - production serving (not in V1)

**Our approach**: Start with file-based (simplest), add others later.

```python
def load_prompts(prompt_file: str) -> List[str]:
    """Load prompts from file, one per line"""
    with open(prompt_file) as f:
        return [line.strip() for line in f if line.strip()]
```

---

## 4. Layer 2: GPU Resource Management

### The GPU Memory Problem

Modern LLMs are **huge**:
- Mixtral-8x7B (46.7B params): ~93 GB in FP16
- Llama-3-70B: ~140 GB in FP16
- Your H100 has 80 GB per GPU

**Challenge**: Fit model + KV cache + activations in limited memory.

### Memory Breakdown

When you load an LLM, GPU memory is consumed by:

1. **Model Weights** (~2 bytes/param in FP16)
   - Embedding layers
   - Attention weights (Q, K, V, O projections)
   - MLP weights
   - Layer norms

2. **KV Cache** (stores past key/value tensors for autoregressive generation)
   - Size: `batch_size × num_layers × num_heads × seq_len × head_dim × 2 (K+V) × 2 bytes (FP16)`
   - Example: batch=8, layers=32, seq=2048 → ~2-4 GB per batch item

3. **Activations** (intermediate computations during forward pass)
   - Temporary, varies by batch size and sequence length

4. **CUDA Context & Overhead** (~1-2 GB)

### GPU Memory Utilization Parameter

```python
llm = LLM(model="...", gpu_memory_utilization=0.3)
```

**What this means**:
- If GPU has 80 GB total, allocate `80 × 0.3 = 24 GB` to vLLM
- Model weights take ~X GB (fixed)
- Remaining `24 - X` GB is for KV cache (variable)
- Lower value: safer (less OOM), smaller batches
- Higher value: riskier (more OOM), larger batches

**Rule of thumb**:
- Testing/small models: 0.3-0.5
- Production/large models: 0.8-0.95

### GPU Monitoring: Why and How

**Why monitor?**
1. **Debugging**: Is the GPU actually being used? (Or is it running on CPU?)
2. **Optimization**: Are you leaving GPU idle? (Low utilization = wasted money)
3. **Capacity Planning**: When will you OOM? (Memory trending up?)

**What to monitor?**
1. **Utilization %**: How busy is the GPU compute? (0-100%)
2. **Memory Used/Total**: How much VRAM is allocated?
3. **Temperature**: Is cooling adequate? (throttling at ~85°C)
4. **Power Draw**: Actual watts vs TDP (shows real compute load)

### Implementation: `src/monitoring/gpu_monitor.py`

```python
import pynvml
from contextlib import contextmanager

class GPUMonitor:
    def __init__(self, gpu_id: int = 0):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        self.gpu_id = gpu_id
    
    def get_snapshot(self) -> dict:
        """Get current GPU state"""
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
        temp = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
        power = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000  # mW to W
        
        return {
            "gpu_id": self.gpu_id,
            "memory_used_mb": mem_info.used / 1024**2,
            "memory_total_mb": mem_info.total / 1024**2,
            "memory_percent": (mem_info.used / mem_info.total) * 100,
            "utilization_percent": util.gpu,
            "temperature_c": temp,
            "power_watts": power,
        }
```

### Key Insight: Context Managers for Before/After

```python
@contextmanager
def monitor_context(self, label: str):
    """Monitor a code block"""
    before = self.get_snapshot()
    print(f"[{label}] GPU before: {before['memory_used_mb']:.0f} MB")
    
    yield  # Run the code block
    
    after = self.get_snapshot()
    delta = after['memory_used_mb'] - before['memory_used_mb']
    print(f"[{label}] GPU after: {after['memory_used_mb']:.0f} MB (+{delta:.0f} MB)")
```

**Usage**:
```python
with gpu_monitor.monitor_context("Model Loading"):
    llm = LLM(model="...")
# Prints: Model Loading: 500 MB → 12,300 MB (+11,800 MB)
```

---

## 5. Layer 3: Model Loading & Memory Management

### What Happens When You Load a Model?

```python
from vllm import LLM

llm = LLM(
    model="microsoft/DialoGPT-small",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.3,
    trust_remote_code=True
)
```

**Behind the scenes** (vLLM does this):

#### Step 1: Download/Cache Weights (if needed)
- Checks HuggingFace cache (`~/.cache/huggingface/hub/`)
- Downloads missing files (pytorch_model.bin, config.json, tokenizer files)
- For DialoGPT-small: ~350 MB download

#### Step 2: Load Model Config
- Reads `config.json` to get architecture details:
  - `num_layers`, `num_attention_heads`, `hidden_size`, `vocab_size`
- Determines model size and memory requirements

#### Step 3: Initialize Model on CPU
- Allocates CPU memory for the model
- Loads weights from disk (`.safetensors` or `.bin` files)
- At this point: model in RAM, not yet on GPU

#### Step 4: Move Model to GPU
- Calls `model.to("cuda")` or `model.to("cuda:0")`
- Copies all parameter tensors to GPU VRAM
- **This is the slowest step** (10-60 seconds for large models)

#### Step 5: Optimize for Inference
- **Downcasting**: FP32 → FP16 or BF16 (saves 50% memory)
- **Fusion**: Combine ops (e.g., QKV projections into one kernel)
- **CUDA Graphs**: Pre-record kernel launches for fixed shapes (huge speedup)

#### Step 6: Memory Profiling
- vLLM runs a dummy forward pass to measure peak memory
- Calculates how much memory remains for KV cache
- Determines max batch size and max sequence length

#### Step 7: KV Cache Allocation
- Pre-allocates fixed memory blocks for KV cache
- Uses **PagedAttention** (vLLM's key innovation): non-contiguous memory blocks
- Think of it like OS virtual memory: logical sequence → physical GPU memory blocks

### Why vLLM (and not just PyTorch)?

**Raw PyTorch**:
```python
model = AutoModelForCausalLM.from_pretrained("...", torch_dtype=torch.float16)
model = model.to("cuda")
outputs = model.generate(input_ids, max_new_tokens=100)
```

**Problems**:
1. **Slow**: No kernel fusion, no CUDA graphs
2. **Memory inefficient**: KV cache is pre-allocated and contiguous (wastes memory)
3. **No batching**: Can't batch requests with different lengths efficiently
4. **No optimizations**: No FlashAttention, no paged attention

**vLLM fixes all of this**:
- **PagedAttention**: 2-4× more throughput via efficient KV cache
- **CUDA Graphs**: 1.5-2× faster decoding
- **Continuous Batching**: Dynamic batching of variable-length requests
- **FlashAttention**: Memory-efficient attention (essential for long sequences)

### Our Wrapper: `src/serving/vllm_engine.py`

Why wrap vLLM instead of using it directly?

1. **Error Handling**: Catch OOM, provide helpful messages
2. **Metrics**: Track load time, memory footprint, inference stats
3. **Warmup**: Trigger CUDA graph compilation before first "real" request
4. **Abstraction**: Easy to swap vLLM for another engine later

```python
class VLLMEngine:
    def __init__(self, config: dict, gpu_monitor: GPUMonitor):
        self.config = config
        self.gpu_monitor = gpu_monitor
        self.llm = None
        self.load_stats = {}
    
    def load_model(self):
        """Load model with monitoring and error handling"""
        with self.gpu_monitor.monitor_context("Model Load"):
            try:
                self.llm = LLM(
                    model=self.config["model"]["name"],
                    tensor_parallel_size=self.config["model"]["tensor_parallel_size"],
                    gpu_memory_utilization=self.config["model"]["gpu_memory_utilization"],
                    trust_remote_code=self.config["model"].get("trust_remote_code", True),
                )
                print("✅ Model loaded successfully")
            except torch.cuda.OutOfMemoryError:
                print("❌ GPU OOM! Try reducing gpu_memory_utilization in config")
                raise
    
    def warmup(self):
        """Run dummy inference to trigger CUDA graph compilation"""
        print("Running warmup inference...")
        sampling_params = SamplingParams(temperature=0.0, max_tokens=1)
        _ = self.llm.generate(["warmup"], sampling_params)
        print("✅ Warmup complete (CUDA graphs compiled)")
```

### Memory Management Best Practices

1. **Always monitor memory before/after model load**
   - Catches unexpected memory bloat
   - Helps debug OOM issues

2. **Use warmup runs**
   - First inference triggers CUDA graph compilation (slow)
   - Warmup moves this cost out of critical path

3. **Fail fast with clear errors**
   - Catch OOM and suggest fixes (reduce `gpu_memory_utilization`)
   - Validate config before loading (check tensor_parallel_size vs GPU count)

4. **Log everything**
   - Model name, dtype, memory footprint
   - Makes debugging and optimization much easier

---

## 6. Layer 4: Inference Execution & Generation

### How LLM Text Generation Works (Autoregressive Decoding)

LLMs generate text **one token at a time** in a loop:

```python
# Pseudocode for generation
input_tokens = tokenize("Hello, my name is")
output_tokens = []

for _ in range(max_new_tokens):
    logits = model(input_tokens)           # Forward pass
    next_token = sample(logits[-1])        # Sample from distribution
    output_tokens.append(next_token)
    input_tokens = cat(input_tokens, next_token)  # Append for next iteration
    
    if next_token == EOS:
        break

return decode(output_tokens)
```

### Why This is Slow (and How to Fix It)

**Problem 1: Sequential Nature**
- Can't parallelize token generation (each depends on previous)
- **Solution**: Batch multiple requests together (amortize cost)

**Problem 2: Repeated Computation**
- Each step recomputes attention over the entire sequence
- **Solution**: KV Cache (store past key/value tensors, don't recompute)

**Problem 3: Memory Bandwidth**
- Loading model weights from GPU memory is bottleneck (not compute)
- **Solution**: Larger batches (more compute per memory access)

### Batching in vLLM

```python
prompts = ["Hello!", "What is 2+2?", "Explain quantum computing"]
sampling_params = SamplingParams(temperature=0.7, max_tokens=100)

# vLLM automatically batches these
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Output: {output.outputs[0].text}")
```

**What vLLM does**:
1. **Tokenize all prompts** (can be different lengths)
2. **Pad to max length in batch** (for GPU efficiency)
3. **Run forward pass on batch** (single GPU kernel launch)
4. **KV cache management**: PagedAttention handles variable lengths efficiently
5. **Sampling per request**: Each prompt gets its own sampled token
6. **Iterate until all complete**: Requests finish at different times (continuous batching)

### Sampling Parameters: Controlling Generation

```python
SamplingParams(
    temperature=0.7,    # Randomness: 0 = greedy, 1+ = creative
    max_tokens=100,     # Stop after N tokens
    top_p=0.9,          # Nucleus sampling: keep top 90% probability mass
    top_k=50,           # Keep only top 50 tokens
    frequency_penalty=0.0,  # Penalize repeated tokens
    presence_penalty=0.0,   # Penalize tokens that appeared before
)
```

**Temperature**:
- **Low (0.1-0.3)**: Deterministic, focused (good for factual QA)
- **Medium (0.7-0.9)**: Balanced creativity (good for chat)
- **High (1.0-2.0)**: Very random, diverse (good for creative writing)

**Top-p (nucleus sampling)**:
- Sort tokens by probability, keep smallest set with cumulative prob ≥ p
- More robust than temperature for controlling randomness

### Our Implementation: `src/serving/inference_runner.py`

```python
def run_inference(engine: VLLMEngine, prompts: List[str], sampling_params: SamplingParams):
    """Run inference with detailed logging and monitoring"""
    
    print(f"\n=== Running inference on {len(prompts)} prompts ===")
    
    # Start live monitoring in background thread
    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=lambda: engine.gpu_monitor.live_monitor(stop_event),
        daemon=True
    )
    monitor_thread.start()
    
    # Run inference
    start_time = time.time()
    try:
        outputs = engine.llm.generate(prompts, sampling_params)
        elapsed = time.time() - start_time
        
        # Stop monitoring
        stop_event.set()
        monitor_thread.join()
        
        # Process results
        results = []
        total_tokens = 0
        for i, output in enumerate(outputs):
            result = {
                "prompt": output.prompt,
                "generated_text": output.outputs[0].text,
                "num_tokens": len(output.outputs[0].token_ids),
                "finish_reason": output.outputs[0].finish_reason,
            }
            results.append(result)
            total_tokens += result["num_tokens"]
        
        # Calculate metrics
        throughput = total_tokens / elapsed
        avg_latency = elapsed / len(prompts)
        
        print(f"\n✅ Inference complete!")
        print(f"Total time: {elapsed:.2f}s")
        print(f"Avg latency: {avg_latency:.2f}s/prompt")
        print(f"Throughput: {throughput:.1f} tokens/sec")
        
        return results, {
            "total_time_s": elapsed,
            "avg_latency_s": avg_latency,
            "throughput_tokens_per_sec": throughput,
            "total_tokens": total_tokens,
        }
    
    except Exception as e:
        stop_event.set()
        print(f"❌ Inference failed: {e}")
        raise
```

### Key Design Decisions

1. **Live monitoring during inference**
   - Background thread polls GPU metrics every 0.5s
   - Lets you see GPU utilization in real-time
   - Critical for debugging "is GPU actually busy?"

2. **Detailed per-prompt results**
   - Save prompt, output, token count, finish reason
   - Enables post-hoc analysis (which prompts were slow?)

3. **Aggregate metrics**
   - Throughput (tokens/sec): overall efficiency
   - Latency (sec/prompt): user-perceived speed
   - Both matter for production SLAs

4. **Error handling with context**
   - Catch errors, stop monitors, provide actionable messages
   - Prevents zombie threads and resource leaks

---

## 7. Layer 5: Monitoring & Observability

### The Observability Hierarchy

**Level 0: No monitoring** (our notebook)
- "It doesn't work" → no idea why
- "It's slow" → no data to optimize

**Level 1: Basic logging** (print statements)
- See start/end of phases
- No structured data for analysis

**Level 2: Structured metrics** (our V1 system)
- JSON export of timings, GPU stats
- Can analyze trends, compare runs

**Level 3: Real-time dashboards** (production)
- Prometheus + Grafana
- Alerts on anomalies

**Level 4: Distributed tracing** (large scale)
- OpenTelemetry, Jaeger
- Trace request through multiple services

Our V1 is at **Level 2** - enough for development and small production.

### What to Monitor: The RED Method

**Rate**: Requests per second
- How much traffic are we handling?
- Trend over time shows growth/capacity

**Errors**: Error rate (%)
- What fraction of requests fail?
- Which errors? (OOM, timeout, invalid input)

**Duration**: Latency distribution
- P50, P95, P99 latency
- Not just average (averages hide outliers)

### Our Metrics: `src/utils/metrics.py`

```python
@dataclass
class InferenceMetrics:
    """Structured metrics for a single inference run"""
    
    # Request metadata
    timestamp: str
    model_name: str
    num_prompts: int
    
    # Timing
    total_time_s: float
    avg_latency_s: float
    p50_latency_s: float
    p95_latency_s: float
    p99_latency_s: float
    
    # Throughput
    throughput_tokens_per_sec: float
    total_tokens: int
    
    # GPU metrics (before/during/after)
    gpu_memory_used_mb: List[float]
    gpu_utilization_percent: List[float]
    gpu_temperature_c: List[float]
    gpu_power_watts: List[float]
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def save_json(self, output_path: str):
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
```

### Live Monitoring Pattern

```python
class GPUMonitor:
    def live_monitor(self, stop_event: threading.Event, interval: float = 0.5):
        """Monitor GPU in background thread"""
        snapshots = []
        while not stop_event.is_set():
            snapshot = self.get_snapshot()
            snapshots.append(snapshot)
            
            # Print to terminal for real-time feedback
            print(
                f"\rGPU {snapshot['gpu_id']}: "
                f"{snapshot['utilization_percent']:>3}% util | "
                f"{snapshot['memory_used_mb']:.0f}/{snapshot['memory_total_mb']:.0f} MB | "
                f"{snapshot['temperature_c']}°C | "
                f"{snapshot['power_watts']:.0f}W",
                end="",
                flush=True
            )
            
            time.sleep(interval)
        
        print()  # Newline after monitoring ends
        return snapshots
```

**Why this works**:
- Background thread: doesn't block main inference
- `stop_event`: clean shutdown (no zombie threads)
- Flush output: see updates even if stdout is buffered
- Return snapshots: can analyze trends post-hoc

### Logging Best Practices

```python
import logging
from datetime import datetime

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    handlers=[
        logging.FileHandler(f'logs/inference_{datetime.now():%Y%m%d_%H%M%S}.log'),
        logging.StreamHandler()  # Also print to terminal
    ]
)

logger = logging.getLogger(__name__)

# Usage
logger.info(f"Loading model: {model_name}")
logger.debug(f"Config: {config}")  # Only in verbose mode
logger.warning(f"GPU utilization low: {util}%")
logger.error(f"Inference failed: {e}", exc_info=True)  # Include traceback
```

**Benefits**:
1. **Timestamps**: Know when things happened
2. **Levels**: Filter by severity (DEBUG, INFO, WARNING, ERROR)
3. **Context**: See which module logged (helpful in large codebases)
4. **File + Terminal**: Keep persistent logs, see real-time output
5. **Structured**: Easy to parse for analysis

---

## 8. Layer 6: Results & Metrics Export

### The Output Problem

You've run inference. Now what?
- Where are the results?
- How do you compare this run to yesterday's?
- What changed between runs?

**Anti-pattern**: Print to terminal, lose everything on exit.

**Solution**: Structured export to timestamped directories.

### Our Output Structure

```
experiments/runs/<timestamp>/
├── config.yaml           # Exact config used (reproducibility)
├── results.json          # All prompts and outputs
├── metrics.json          # Aggregate metrics
├── gpu_snapshots.json    # GPU state over time
└── inference.log         # Detailed logs
```

**Benefits**:
1. **Reproducibility**: Config + code version = exact reproduction
2. **Comparison**: Easy to diff two runs
3. **Analysis**: Load JSON into pandas/notebooks for plotting
4. **Debugging**: Logs survive crashes

### Implementation: Run Directory Manager

```python
class RunManager:
    def __init__(self, base_dir: str = "experiments/runs"):
        self.base_dir = Path(base_dir)
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.base_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
    
    def save_config(self, config: dict):
        """Save config for reproducibility"""
        with open(self.run_dir / "config.yaml", 'w') as f:
            yaml.dump(config, f)
    
    def save_results(self, results: List[dict]):
        """Save all inference results"""
        with open(self.run_dir / "results.json", 'w') as f:
            json.dump(results, f, indent=2)
    
    def save_metrics(self, metrics: InferenceMetrics):
        """Save aggregate metrics"""
        metrics.save_json(self.run_dir / "metrics.json")
    
    def save_gpu_snapshots(self, snapshots: List[dict]):
        """Save time-series GPU data"""
        with open(self.run_dir / "gpu_snapshots.json", 'w') as f:
            json.dump(snapshots, f, indent=2)
    
    def print_summary(self):
        """Print friendly summary with path"""
        print(f"\n{'='*60}")
        print(f"Run complete! Results saved to:")
        print(f"  {self.run_dir}/")
        print(f"{'='*60}")
```

### Metrics Export Format

```json
{
  "timestamp": "2025-10-12T14:30:45",
  "model_name": "microsoft/DialoGPT-small",
  "num_prompts": 3,
  "total_time_s": 2.34,
  "avg_latency_s": 0.78,
  "throughput_tokens_per_sec": 128.5,
  "total_tokens": 301,
  "gpu_memory_used_mb": [1200, 8400, 8450, 8420],
  "gpu_utilization_percent": [0, 85, 92, 88],
  "gpu_temperature_c": [45, 58, 62, 60],
  "gpu_power_watts": [75, 285, 310, 290]
}
```

**Why JSON?**
- Human-readable (can inspect in text editor)
- Easy to parse in Python (pandas, matplotlib)
- Diffable (git diff shows exactly what changed)
- Universal (works with any language/tool)

### Analysis Script: Compare Runs

```python
# scripts/compare_runs.py
import json
import pandas as pd
from pathlib import Path

def compare_runs(run_ids: List[str]):
    """Compare metrics across multiple runs"""
    data = []
    for run_id in run_ids:
        metrics_path = Path(f"experiments/runs/{run_id}/metrics.json")
        with open(metrics_path) as f:
            metrics = json.load(f)
        data.append({
            "run_id": run_id,
            "model": metrics["model_name"],
            "latency_s": metrics["avg_latency_s"],
            "throughput": metrics["throughput_tokens_per_sec"],
            "gpu_memory_mb": max(metrics["gpu_memory_used_mb"]),
        })
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))
    
    # Visualize
    df.plot(x="run_id", y=["latency_s", "throughput"], subplots=True)
```

**Usage**:
```bash
python scripts/compare_runs.py 20251012_143045 20251012_150230
```

---

## 9. Production Considerations

### What's Missing from V1? (And Why)

Our V1 system is great for **development and testing**, but production needs more:

#### 1. **API Server** (Not in V1)
- **What**: HTTP/gRPC server accepting requests
- **Why**: Users don't run Python scripts; they send HTTP requests
- **Next Step**: Add FastAPI server wrapping our `VLLMEngine`
- **Example**:
  ```python
  from fastapi import FastAPI
  app = FastAPI()
  
  @app.post("/generate")
  async def generate(request: GenerateRequest):
      outputs = engine.llm.generate([request.prompt], request.sampling_params)
      return {"text": outputs[0].outputs[0].text}
  ```

#### 2. **Request Queuing** (Not in V1)
- **What**: Queue to buffer incoming requests
- **Why**: Handle traffic spikes without dropping requests
- **Next Step**: Add asyncio queue with rate limiting
- **Example**: `asyncio.Queue` + worker threads

#### 3. **Multi-GPU / Tensor Parallelism** (Not in V1)
- **What**: Split model across multiple GPUs
- **Why**: Large models don't fit on one GPU
- **Current**: `tensor_parallel_size=1` (single GPU)
- **Next Step**: Change to `tensor_parallel_size=4` for Mixtral
- **Requires**: NCCL, all-reduce communication

#### 4. **Prefix Caching** (vLLM supports, but not enabled)
- **What**: Cache KV for common prompt prefixes
- **Why**: System prompts repeat across requests
- **Example**: "You are a helpful assistant..." appears in every ChatGPT request
- **Next Step**: Enable `enable_prefix_caching=True` in vLLM

#### 5. **Speculative Decoding** (Advanced)
- **What**: Use small "draft" model to predict, large model to verify
- **Why**: 2-3× speedup for long generations
- **Requires**: Two models (e.g., Llama-3-8B draft, Llama-3-70B target)

#### 6. **Load Balancing** (Multi-replica)
- **What**: Run multiple inference instances, route requests
- **Why**: Scale horizontally (more GPUs = more throughput)
- **Tools**: Kubernetes, Nginx, Ray Serve

#### 7. **SLA Monitoring & Alerting**
- **What**: Track P99 latency, error rate; alert if SLA violated
- **Why**: Know about problems before users complain
- **Tools**: Prometheus (metrics) + Alertmanager (alerts) + PagerDuty

### From V1 to Production: The Roadmap

**Phase 1: V1 (Current)**
- ✅ Single GPU, batch inference
- ✅ Basic monitoring
- ✅ Config management
- ✅ Results export

**Phase 2: API Server**
- Add FastAPI server
- Async request handling
- OpenAPI docs
- Health checks

**Phase 3: Multi-GPU**
- Tensor parallelism (model split across GPUs)
- Pipeline parallelism (layers on different GPUs)
- Test scaling laws (2× GPUs = ?× throughput)

**Phase 4: Optimizations**
- Enable prefix caching
- Test speculative decoding
- Benchmark vs TensorRT-LLM, SGLang

**Phase 5: Production Ops**
- Deploy on K8s
- Add load balancer
- Set up monitoring (Prometheus + Grafana)
- Alerts for SLA violations

---

## 10. Advanced Topics

### Topic 1: Continuous Batching (vLLM's Secret Sauce)

**Problem**: Static batching wastes GPU cycles
- If batch has requests [A, B, C] and A finishes first...
- GPU idles while B, C complete (can't add new requests mid-batch)

**Solution**: Continuous batching (Orca scheduler in vLLM)
- When A finishes, immediately add new request D
- GPU always busy (never waiting for batch to complete)

**Implementation**:
- vLLM maintains a queue of pending requests
- Scheduler decides which requests to batch each iteration
- Uses **iteration-level scheduling** (not request-level)

**Impact**: 2-3× higher throughput vs static batching

### Topic 2: PagedAttention (vLLM's Core Innovation)

**Problem**: KV cache is memory-hungry and wasteful
- Traditional approach: pre-allocate contiguous memory for max_seq_len
- If request is shorter, waste memory
- Leads to small batch sizes (low GPU utilization)

**Solution**: PagedAttention
- Split KV cache into fixed-size blocks (like OS pages)
- Map logical sequence positions to physical blocks
- Blocks can be non-contiguous in GPU memory

**Analogy**: Virtual memory in OS
- Logical addresses (what program sees) → Physical addresses (actual RAM)
- Page table maps logical → physical
- Pages can be anywhere in physical memory (no fragmentation)

**Implementation**:
```
Logical KV cache: [Block 0, Block 1, Block 2, ...]
Physical GPU memory: {Block 0 → GPU addr 0x1000,
                       Block 1 → GPU addr 0x3000,  # Not contiguous!
                       Block 2 → GPU addr 0x2000}
```

**Impact**: 2-4× more requests fit in memory → higher throughput

### Topic 3: FlashAttention (Memory-Efficient Attention)

**Problem**: Attention is O(N²) in memory
- Compute attention matrix: Q @ K^T → [batch, heads, seq_len, seq_len]
- For seq_len=2048: 2048² = 4M entries per head
- For 32 heads: 128M floats = 512 MB per batch item

**Solution**: FlashAttention (Tiled Attention)
- Don't materialize full attention matrix
- Compute in tiles that fit in SRAM (GPU's fast on-chip memory)
- Fuse softmax + dropout + matmul into single kernel

**Implementation**:
1. Split Q, K, V into tiles
2. Load one tile at a time into SRAM
3. Compute attention for tile
4. Accumulate results
5. Never write full attention matrix to HBM (slow GPU memory)

**Impact**: 2-4× faster, 10× less memory

### Topic 4: Tensor Parallelism (Multi-GPU)

**Problem**: Large models don't fit on one GPU
- Mixtral-8×7B: 93 GB in FP16
- H100: 80 GB per GPU

**Solution**: Split model across GPUs (tensor parallelism)

**Approach 1: Layer-wise (Pipeline Parallelism)**
```
GPU 0: Layers 0-7
GPU 1: Layers 8-15
GPU 2: Layers 16-23
GPU 3: Layers 24-31
```
- **Pros**: Simple
- **Cons**: Pipeline bubbles (GPU idle time), hard to balance

**Approach 2: Tensor Parallelism (Better)**
```
Each layer split across all GPUs:
  Attention QKV: Split heads across GPUs
  MLP: Split intermediate dim across GPUs
  All-reduce after each layer
```
- **Pros**: All GPUs busy all the time
- **Cons**: Requires fast inter-GPU communication (NVLink)

**vLLM Usage**:
```python
llm = LLM(model="mixtralai/Mixtral-8x7B", tensor_parallel_size=4)
```

**Implementation** (simplified):
```python
# Split linear layer across GPUs
class ColumnParallelLinear:
    def __init__(self, in_features, out_features, world_size):
        self.world_size = world_size
        self.rank = get_rank()
        
        # Each GPU gets a slice of the output
        local_out_features = out_features // world_size
        self.weight = nn.Parameter(torch.randn(local_out_features, in_features))
    
    def forward(self, x):
        # Each GPU computes its slice
        local_output = x @ self.weight.T
        
        # No communication needed (yet)
        return local_output

class RowParallelLinear:
    def forward(self, x):
        local_output = x @ self.weight.T
        
        # All-reduce: sum across GPUs
        output = all_reduce(local_output)
        return output
```

### Topic 5: Quantization (INT8, INT4)

**Problem**: FP16 models are large and slow
- 2 bytes per parameter
- Memory bandwidth bottleneck

**Solution**: Quantize to INT8 (1 byte) or INT4 (0.5 bytes)
- **INT8**: ~2× faster, minimal accuracy loss
- **INT4**: ~4× faster, some accuracy loss

**Approaches**:
1. **Post-Training Quantization (PTQ)**: Convert trained model
2. **Quantization-Aware Training (QAT)**: Train with quantization

**vLLM Support**:
```python
llm = LLM(model="...", quantization="awq")  # Activation-aware quantization
```

**Trade-offs**:
- INT8: 1-2% accuracy loss, 2× speedup
- INT4: 5-10% accuracy loss, 3-4× speedup

### Topic 6: Benchmarking Methodology

**What to measure?**
1. **Latency**: Time per request
   - **Prefill latency**: Time to process input prompt
   - **Decode latency**: Time per output token
2. **Throughput**: Requests/sec or tokens/sec
3. **GPU utilization**: Are you compute-bound or memory-bound?
4. **Cost**: $/token or $/request

**How to benchmark?**
1. **Synthetic**: Fixed prompts, no variation
   - Good for: Comparing frameworks, configs
   - Bad for: Real-world performance
2. **Trace-based**: Replay production traffic
   - Good for: Capacity planning
   - Bad for: Exploring new scenarios

**Key metrics**:
- **TTFT** (Time To First Token): User-perceived latency
- **TPOT** (Time Per Output Token): Sustained generation speed
- **P50, P95, P99**: Latency distribution (not just average)

**Comparison framework**:
```python
def benchmark_engine(engine, prompts, num_runs=10):
    latencies = []
    for _ in range(num_runs):
        start = time.time()
        outputs = engine.generate(prompts)
        latencies.append(time.time() - start)
    
    return {
        "p50": np.percentile(latencies, 50),
        "p95": np.percentile(latencies, 95),
        "p99": np.percentile(latencies, 99),
        "mean": np.mean(latencies),
        "std": np.std(latencies),
    }
```

---

## Summary: The Mental Model

Building an LLM inference system is about **orchestrating constrained resources**:

1. **GPU Memory** is your primary constraint
   - Models are huge, KV cache grows, activations temporary
   - Every optimization is about fitting more in memory

2. **GPU Compute** is your secondary constraint
   - Batch requests to amortize cost
   - Use CUDA graphs and fused kernels to maximize utilization

3. **Autoregressive decoding** is inherently sequential
   - Can't parallelize token generation
   - Must batch across requests, not within requests

4. **Observability** is critical
   - You can't optimize what you don't measure
   - Monitor everything: latency, throughput, GPU, memory

5. **Production is about trade-offs**
   - Latency vs throughput (small batches vs large)
   - Memory vs speed (INT8 vs FP16)
   - Cost vs quality (small model vs large)

### The V1 System: A Foundation

Our V1 system implements the **core loop**:
```
Config → GPU Monitor → Load Model → Run Inference → Export Metrics
```

Everything else (API server, multi-GPU, caching, speculative decoding) is **optimization on top** of this foundation.

**Start here**. Get this working. Measure. Optimize. Scale.

---

## Further Reading

**Papers**:
- [Efficient Memory Management for LLM Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135)
- [Orca: A Distributed Serving System for LLMs](https://arxiv.org/abs/2209.01188)

**Documentation**:
- [vLLM Docs](https://docs.vllm.ai/)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)

**Tools**:
- [Text Generation Inference (HF)](https://github.com/huggingface/text-generation-inference)
- [SGLang](https://github.com/sgl-project/sglang)
- [LMDeploy](https://github.com/InternLM/lmdeploy)

---

**Questions? Ideas?**  
This document is a living resource. As you explore LLM inference, add your learnings here!
