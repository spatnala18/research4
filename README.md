# Runtime Triage & Migration (RTM)

Dynamic request migration to mitigate decode phase interference in disaggregated LLM serving.

## Setup

### Requirements
- 3x NVIDIA H100 GPUs (80GB)
- Python 3.10+
- CUDA 12.1+

### Installation

```bash
conda create -n disagg_vllm python=3.10 -y
conda activate disagg_vllm
pip install vllm==0.6.4.post1
pip install aiohttp quart pandas numpy
```

## Running Experiments

### 1. Start Servers

Launch disaggregated infrastructure (1 Prefill + 2 Decode instances):

```bash
bash disagg_example_p2p_nccl_1p1d.sh
```

Wait ~2 minutes for model loading. This starts:
- Prefill server on GPU 0 (BF16, port 20011)
- Main Decode on GPU 1 (BF16, port 20012) 
- Rescue Decode on GPU 2 (FP8, port 20013)
- Proxy with auto-migration (port 10005)

Verify system is ready:
```bash
curl http://localhost:10005/migration_status
```

### 2. Table 2: TBT vs Batch Size

Run batch size sweep (16, 32, 48, 64, 80 requests):

```bash
python experiments/simple_batch_test.py
```

Results saved to `data/results/simple_batch_TIMESTAMP.json`

Expected: TBT improvement scales from 22% at batch 16 to 65% at batch 80.

### 3. Table 3: E2E Latency Impact

Measure end-to-end latency for migrated vs remaining requests:

```bash
python experiments/migration_e2e_latency.py
```

Expected: Migrated requests +2.5%, remaining requests -25.4%.

### 4. Prompt Length Scaling

Test TBT improvement across prompt lengths (256, 512, 1024, 2048 tokens):

```bash
python experiments/output_length_ablation.py
```

Expected: TBT improvement increases with longer prompts, reaching 58% at 2048 tokens.

### 5. Poisson Workload

Simulate realistic arrival pattern at 5 req/s:

```bash
python experiments/continuous_load_proof.py
```

Expected: Baseline TBT ~74ms, RTM reduces to ~31ms.

## Configuration

Change migration threshold (default 25ms):
```bash
curl -X POST http://localhost:10005/migration_config \
  -H "Content-Type: application/json" \
  -d '{"tbt_threshold_ms": 25.0}'
```

## Architecture

- **Prefill → Main Decode**: P2P NCCL KV cache transfer
- **Rescue Instance**: Standalone (no KV transfer), receives full prompt
- **FP8 Quantization**: Rescue uses FP8 (14GB vs 28GB), 50% memory reduction
- **Migration Policy**: Analytical TBT-KV model, greedy selection of largest requests
- **Auto-migration**: Runs every 500ms

## Key Files

- `disagg_proxy_p2p_nccl_xpyd.py` - Proxy with migration logic
- `src/orchestrator/slo_migration_policy.py` - Migration decision policy  
- `src/orchestrator/tbt_kv_model.py` - Analytical TBT prediction
- `experiments/` - All experiment scripts

## Troubleshooting

If servers fail to start:
```bash
pkill -9 -f "vllm serve"
pkill -9 -f "disagg_proxy"
sleep 5
bash disagg_example_p2p_nccl_1p1d.sh
```

Check logs: `prefill.log`, `decode.log`, `rescue_decode.log`, `proxy.log`
