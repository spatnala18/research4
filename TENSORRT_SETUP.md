# TensorRT-LLM Straggler Detection - Setup Guide

**Branch**: `tensorrt-llm`  
**Goal**: Implement disaggregated inference with TensorRT-LLM to prove straggler hypothesis

---

## Prerequisites

### System Requirements
- **GPUs**: 3x NVIDIA GPUs (A100/H100 recommended, V100 minimum)
  - GPU 0: Prefill instance
  - GPU 1: Primary decode (with load injection)
  - GPU 2: Shadow decode (clean)
- **CUDA**: 12.1+ (check with `nvcc --version`)
- **Python**: 3.10+
- **Storage**: ~50GB for model + engines

### Check GPU Availability
```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
```

Expected output: 3 GPUs listed (indices 0, 1, 2)

---

## Installation Steps

### 1. Install TensorRT-LLM

**Option A: Using Docker (Recommended)**
```bash
# Pull official TensorRT-LLM image
docker pull nvidia/cuda:12.1.0-devel-ubuntu22.04

# Run container with GPU access
docker run --gpus all -it --rm \
  -v /home/hice1/spatnala8/scratch/sysml/project/research4:/workspace \
  nvidia/cuda:12.1.0-devel-ubuntu22.04

# Inside container, install TRT-LLM
pip install tensorrt_llm -U --pre --extra-index-url https://pypi.nvidia.com
```

**Option B: Local Installation**
```bash
cd /home/hice1/spatnala8/scratch/sysml/project/research4
source activate.sh

# Install TensorRT-LLM
pip install tensorrt_llm -U --pre --extra-index-url https://pypi.nvidia.com

# Install dependencies
pip install transformers accelerate datasets
```

### 2. Verify Installation
```bash
python -c "import tensorrt_llm; print(tensorrt_llm.__version__)"
```

---

## Model Conversion

### Download Llama-3.1-8B
```bash
# Assuming HF_TOKEN is set in environment
huggingface-cli login --token $HF_TOKEN

# Download model (cached in ~/.cache/huggingface)
python -c "from transformers import AutoModelForCausalLM; \
AutoModelForCausalLM.from_pretrained('meta-llama/Meta-Llama-3.1-8B-Instruct')"
```

### Convert to TensorRT Engine

**For Prefill (optimized for throughput)**:
```bash
trtllm-build \
  --checkpoint_dir meta-llama/Meta-Llama-3.1-8B-Instruct \
  --output_dir engines/llama-3.1-8b-prefill \
  --gemm_plugin bfloat16 \
  --max_batch_size 128 \
  --max_input_len 8192 \
  --max_output_len 1 \
  --use_inflight_batching
```

**For Decode (optimized for latency)**:
```bash
trtllm-build \
  --checkpoint_dir meta-llama/Meta-Llama-3.1-8B-Instruct \
  --output_dir engines/llama-3.1-8b-decode \
  --gemm_plugin bfloat16 \
  --max_batch_size 96 \
  --max_input_len 8192 \
  --max_output_len 512 \
  --use_inflight_batching \
  --paged_kv_cache \
  --use_custom_all_reduce
```

Conversion takes ~15-30 minutes per engine.

---

## Instance Configuration

### Directory Structure
```
research4/
├── engines/
│   ├── llama-3.1-8b-prefill/   # Prefill TRT engine
│   └── llama-3.1-8b-decode/     # Decode TRT engine
├── config/
│   └── tensorrt_config.yaml     # Instance configurations
├── scripts/
│   ├── start_trt_instances.sh   # Launch all instances
│   └── stop_trt_instances.sh    # Graceful shutdown
└── logs/
    └── tensorrt/                # Instance logs
```

### Configuration File (`config/tensorrt_config.yaml`)
```yaml
# Model settings
model:
  name: "meta-llama/Meta-Llama-3.1-8B-Instruct"
  prefill_engine: "engines/llama-3.1-8b-prefill"
  decode_engine: "engines/llama-3.1-8b-decode"
  max_context_len: 8192
  max_output_len: 512

# Prefill instance (GPU 0)
prefill:
  gpu_id: 0
  port: 8100
  max_batch_size: 128
  kv_cache_free_gpu_mem_fraction: 0.6

# Primary decode instance (GPU 1)
primary_decode:
  gpu_id: 1
  port: 8200
  max_batch_size: 96
  kv_cache_free_gpu_mem_fraction: 0.65

# Shadow decode instance (GPU 2)
shadow_decode:
  gpu_id: 2
  port: 8300
  max_batch_size: 48
  kv_cache_free_gpu_mem_fraction: 0.6

# Load injector (co-located on GPU 1)
injector:
  model: "facebook/opt-125m"
  gpu_id: 1
  port: 9999
  presets:
    medium:
      qps: 10
      batch_size: 32
    heavy:
      qps: 20
      batch_size: 64
```

---

## Launch Scripts

### Start Instances (`scripts/start_trt_instances.sh`)
```bash
#!/bin/bash
set -e

PROJECT_ROOT="/home/hice1/spatnala8/scratch/sysml/project/research4"
cd "$PROJECT_ROOT"

echo "Starting TensorRT-LLM instances..."

# Load configuration
source config/tensorrt_config.yaml

# Start prefill (GPU 0)
echo "Starting Prefill instance (GPU 0, port 8100)..."
CUDA_VISIBLE_DEVICES=0 python -m tensorrt_llm.hlapi.llm_serve \
  --engine_dir engines/llama-3.1-8b-prefill \
  --tokenizer_dir meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 8100 \
  --max_batch_size 128 \
  > logs/tensorrt/prefill.log 2>&1 &
echo $! > logs/tensorrt/prefill.pid

sleep 5

# Start primary decode (GPU 1)
echo "Starting Primary Decode instance (GPU 1, port 8200)..."
CUDA_VISIBLE_DEVICES=1 python -m tensorrt_llm.hlapi.llm_serve \
  --engine_dir engines/llama-3.1-8b-decode \
  --tokenizer_dir meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 8200 \
  --max_batch_size 96 \
  > logs/tensorrt/primary_decode.log 2>&1 &
echo $! > logs/tensorrt/primary_decode.pid

sleep 5

# Start shadow decode (GPU 2)
echo "Starting Shadow Decode instance (GPU 2, port 8300)..."
CUDA_VISIBLE_DEVICES=2 python -m tensorrt_llm.hlapi.llm_serve \
  --engine_dir engines/llama-3.1-8b-decode \
  --tokenizer_dir meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 8300 \
  --max_batch_size 48 \
  > logs/tensorrt/shadow_decode.log 2>&1 &
echo $! > logs/tensorrt/shadow_decode.pid

echo "All instances started. Waiting for health checks..."
sleep 10

# Health checks
for port in 8100 8200 8300; do
  if curl -sf http://localhost:$port/health > /dev/null; then
    echo "✓ Port $port healthy"
  else
    echo "✗ Port $port not responding"
  fi
done

echo "TensorRT-LLM instances ready!"
```

---

## TensorRT-LLM API Usage

### Python Client Example
```python
import requests
import json

# Send request to prefill
prefill_response = requests.post(
    "http://localhost:8100/v1/completions",
    json={
        "prompt": "The capital of France is",
        "max_tokens": 1,
        "stream": False,
        "return_kv_cache": True,  # TRT-LLM specific
        "request_id": "test-123"
    }
)

# Get KV cache identifier
kv_cache_id = prefill_response.json()["kv_cache_id"]

# Send to decode with KV cache
decode_response = requests.post(
    "http://localhost:8200/v1/completions",
    json={
        "prompt": "The capital of France is",
        "max_tokens": 10,
        "stream": True,
        "kv_cache_id": kv_cache_id,  # TRT-LLM specific
        "request_id": "test-123"
    },
    stream=True
)

for line in decode_response.iter_lines():
    if line:
        print(line.decode())
```

---

## Key Differences from vLLM

| Feature | vLLM | TensorRT-LLM |
|---------|------|--------------|
| KV Transfer | P2pNcclConnector (complex) | `kv_cache_id` parameter (simple) |
| Request ID | Custom decoration required | Standard OpenAI API |
| Disaggregation | Experimental V1 engine | Production-ready |
| Documentation | Sparse | Comprehensive |
| Performance | Good | Excellent |
| Setup | pip install | Engine conversion required |

---

## Next Steps

1. ✅ Create branch and documentation
2. ⏸️ Install TensorRT-LLM
3. ⏸️ Convert Llama-3.1-8B engines
4. ⏸️ Test single request through prefill→decode
5. ⏸️ Implement orchestrator with KV cache handling
6. ⏸️ Run experiments and validate hypothesis

---

## Troubleshooting

### Issue: "No CUDA-capable device is detected"
```bash
# Check CUDA installation
nvidia-smi
nvcc --version

# Verify GPU visibility
python -c "import torch; print(torch.cuda.is_available())"
```

### Issue: Engine conversion fails
```bash
# Check disk space
df -h engines/

# Verify model downloaded
ls -lh ~/.cache/huggingface/hub/
```

### Issue: Instance won't start
```bash
# Check logs
tail -f logs/tensorrt/prefill.log

# Verify ports free
lsof -ti:8100,8200,8300

# Check GPU memory
nvidia-smi
```

---

## Resources

- [TensorRT-LLM GitHub](https://github.com/NVIDIA/TensorRT-LLM)
- [TensorRT-LLM Documentation](https://nvidia.github.io/TensorRT-LLM/)
- [In-Flight Batching Guide](https://nvidia.github.io/TensorRT-LLM/advanced/inflight-batching.html)
- [Multi-GPU Inference](https://nvidia.github.io/TensorRT-LLM/advanced/multi-gpu.html)
