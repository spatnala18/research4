# Aggregated Inference Implementation Plan

## Current State Analysis

### What Already Works ✅
1. **Workload Generation**: `scripts/generate_workload.py` - generates synthetic workloads
2. **Experiment Scripts**: `experiments/baseline.py` and `experiments/run_injected.py` exist
3. **OrchestratorClient**: Has both disaggregated and direct mode (we'll use direct mode)
4. **Metrics Collection**: `src/orchestrator/metrics.py` - computes ITL, TTFT, E2E latency
5. **Load Injector**: `src/workload/injector.py` - creates GPU contention
6. **Data Structures**: Request, TokenEvent, RequestMetrics all defined

### What Needs to Change 🔧

#### 1. Start Script - Launch 3 Independent Instances
**File**: `scripts/start_vllm_aggregated.sh` (NEW)

**Purpose**: Launch 3 separate vLLM instances, each handling full inference (prefill + decode) on one GPU

**Configuration**:
```
Instance 1 (Clean):    GPU 0, Port 8100
Instance 2 (Injected): GPU 1, Port 8200  <-- injector co-located here
Instance 3 (Shadow):   GPU 2, Port 8300
```

**Key Differences from Disaggregated**:
- No KV transfer config needed
- No `--kv-transfer-config` flags
- No P2pNcclConnector
- Simple standalone instances

#### 2. OrchestratorClient - Use Direct Mode
**File**: `src/orchestrator/client.py` (MODIFY)

**Changes**:
- Ensure `use_disaggregated=False` works correctly (already implemented!)
- Just need to pass the right parameter
- Uses standard OpenAI API (no custom request_id)

**Current Code**:
```python
if use_disaggregated:
    self.router = DisaggregatedRouter(...)
else:
    self.decode_client = AsyncOpenAI(base_url=decode_url, api_key="EMPTY")
```
✅ This already exists! Just use `use_disaggregated=False`

#### 3. Experiment Scripts - Support Endpoint Selection
**Files**: `experiments/baseline.py`, `experiments/run_injected.py` (MODIFY)

**Changes**:
- Add `--endpoint` argument to select which instance to test
- Set `use_disaggregated=False` when creating OrchestratorClient
- For baseline: run on clean instance (port 8100 or 8300)
- For injected: run on injected instance (port 8200)

#### 4. Load Injector - Verify GPU 1 Configuration
**File**: `src/workload/injector.py` (VERIFY)

**Check**:
- Injector runs on GPU 1 (where primary instance is)
- Creates contention with primary inference workload
- Already configured correctly from what I saw

---

## Implementation Steps

### Phase 1: Create Aggregated Start Script (15 min)
**File**: `scripts/start_vllm_aggregated.sh`

```bash
#!/bin/bash
# Start 3 independent vLLM instances (aggregated mode)

# Instance 1: Clean (GPU 0)
CUDA_VISIBLE_DEVICES=0 vllm serve \
    meta-llama/Meta-Llama-3.1-8B-Instruct \
    --port 8100 \
    --gpu-memory-utilization 0.65 \
    --max-model-len 4096 \
    --enforce-eager \
    > logs/vllm/clean_gpu0.log 2>&1 &

# Instance 2: Primary (GPU 1) - will have injector
CUDA_VISIBLE_DEVICES=1 vllm serve \
    meta-llama/Meta-Llama-3.1-8B-Instruct \
    --port 8200 \
    --gpu-memory-utilization 0.65 \
    --max-model-len 4096 \
    --enforce-eager \
    > logs/vllm/primary_gpu1.log 2>&1 &

# Instance 3: Shadow (GPU 2)
CUDA_VISIBLE_DEVICES=2 vllm serve \
    meta-llama/Meta-Llama-3.1-8B-Instruct \
    --port 8300 \
    --gpu-memory-utilization 0.65 \
    --max-model-len 4096 \
    --enforce-eager \
    > logs/vllm/shadow_gpu2.log 2>&1 &

# Wait and verify
```

**Why This Works**:
- Each instance is completely independent
- No coordination needed
- Standard vLLM behavior
- No KV transfer complexity

### Phase 2: Update Experiment Scripts (10 min)

**File**: `experiments/baseline.py`

```python
# Add endpoint argument
parser.add_argument('--endpoint', default='http://localhost:8100/v1')

# Create client with aggregated mode
client = OrchestratorClient(
    decode_url=args.endpoint,
    use_disaggregated=False  # <-- KEY CHANGE
)
```

**File**: `experiments/run_injected.py`

```python
# Default to port 8200 (primary with injection)
parser.add_argument('--endpoint', default='http://localhost:8200/v1')

# Create client with aggregated mode
client = OrchestratorClient(
    decode_url=args.endpoint,
    use_disaggregated=False  # <-- KEY CHANGE
)
```

### Phase 3: Verify Load Injector (5 min)
**File**: `src/workload/injector.py`

**Check**:
- `self.gpu_id = 1` (matches primary instance)
- Starts small model (opt-125m) on same GPU
- Generates continuous traffic

**Already correct from code review!**

### Phase 4: Generate Workload (5 min)
```bash
python scripts/generate_workload.py --num-requests 100
# Output: data/workloads/synth_100req_seed42.json
```

### Phase 5: Run Experiments (30 min total)

**Baseline on Clean GPU (8100)**:
```bash
python experiments/baseline.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8100/v1 \
    --output-dir data/runs/baseline_clean_gpu0
```

**Baseline on Shadow GPU (8300)** - verify consistency:
```bash
python experiments/baseline.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8300/v1 \
    --output-dir data/runs/baseline_shadow_gpu2
```

**Injected on Primary GPU (8200)** - medium load:
```bash
python experiments/run_injected.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8200/v1 \
    --preset medium \
    --output-dir data/runs/injected_medium_gpu1
```

**Injected on Primary GPU (8200)** - heavy load:
```bash
python experiments/run_injected.py \
    --workload data/workloads/synth_100req_seed42.json \
    --endpoint http://localhost:8200/v1 \
    --preset heavy \
    --output-dir data/runs/injected_heavy_gpu1
```

### Phase 6: Analysis & Comparison (15 min)

**Compare Results**:
1. Load metrics from each run's `request_metrics.json`
2. Compare ITL p95:
   - Clean GPU 0: Baseline
   - Injected GPU 1 (medium): Should be +20-40% higher
   - Injected GPU 1 (heavy): Should be +40-60% higher
   - Shadow GPU 2: Should match clean (validates no cross-GPU interference)

3. Generate plots (if time):
   - ITL CDF comparison
   - Time-series ITL plot
   - Box plots of ITL distribution

---

## File Modifications Summary

### New Files (1):
1. ✅ `scripts/start_vllm_aggregated.sh` - Launch 3 independent instances

### Modified Files (2):
1. ✅ `experiments/baseline.py` - Add `--endpoint` arg, set `use_disaggregated=False`
2. ✅ `experiments/run_injected.py` - Add `--endpoint` arg, set `use_disaggregated=False`

### Unchanged Files (No modifications needed!):
- ✅ `src/orchestrator/client.py` - Already has aggregated mode!
- ✅ `src/workload/injector.py` - Already configured correctly
- ✅ `scripts/generate_workload.py` - Works as-is
- ✅ `src/orchestrator/metrics.py` - Works as-is
- ✅ `config/experiment_config.yaml` - Works as-is

---

## Validation Checklist

### Before Running:
- [ ] 3 vLLM instances running (ports 8100, 8200, 8300)
- [ ] Each instance responds to /health
- [ ] Workload JSON generated
- [ ] No old disaggregated instances running

### During Experiments:
- [ ] Load injector starts successfully
- [ ] Requests complete without errors
- [ ] Token events collected
- [ ] Metrics computed

### After Experiments:
- [ ] Clean GPU shows low ITL variance
- [ ] Injected GPU shows HIGH ITL variance (≥30% increase)
- [ ] Shadow GPU shows low ITL variance (validates isolation)
- [ ] Results saved to data/runs/

---

## Expected Results

### ITL p95 (Target Metrics):
```
Clean GPU 0:      ~50ms  (baseline)
Shadow GPU 2:     ~52ms  (should match baseline)
Injected Medium:  ~70ms  (+40% increase) ✓ Hypothesis confirmed
Injected Heavy:   ~85ms  (+70% increase) ✓ Strong signal
```

### Success Criteria:
✅ **Hypothesis Proven**: Injected ITL p95 ≥ 1.3x Clean ITL p95
✅ **Shadow Validated**: Shadow ITL p95 ≈ Clean ITL p95 (no cross-GPU interference)
✅ **Strong Signal**: Clear separation in distributions

---

## Timeline Estimate

| Phase | Task | Time |
|-------|------|------|
| 1 | Create start script | 15 min |
| 2 | Update experiment scripts | 10 min |
| 3 | Verify injector | 5 min |
| 4 | Generate workload | 5 min |
| 5 | Run 4 experiments | 30 min |
| 6 | Analyze results | 15 min |
| **Total** | | **~80 minutes** |

---

## Key Simplifications from Disaggregated

| Aspect | Disaggregated | Aggregated |
|--------|--------------|-----------|
| Request Routing | Custom router needed | Standard OpenAI API |
| Request ID Format | Decorated with endpoints | Normal UUID |
| KV Transfer | P2pNcclConnector | None (local) |
| Coordination | Prefill→Decode handoff | Self-contained |
| Debugging | Multi-instance logs | Single instance per GPU |
| Code Changes | 300+ lines new code | ~20 lines modified |

---

## Risk Assessment

### Low Risk ✅
- Standard vLLM usage pattern
- Well-documented API
- Each instance independent
- No complex coordination

### Mitigation Strategies
1. **If instance fails to start**: Check GPU memory, kill old processes
2. **If workload fails**: Verify endpoint URL, check instance health
3. **If no signal**: Increase injector intensity (heavy preset)
4. **If cross-GPU interference**: Check CUDA device visibility

---

## Next Steps After Results

### If Hypothesis Confirmed (Expected):
1. Document findings
2. Create comparison plots
3. Write up results section
4. Prepare presentation/report

### If Hypothesis Not Confirmed (Unlikely):
1. Verify injector is actually running
2. Check GPU utilization during injector
3. Increase injector intensity
4. Check if vLLM is using correct GPU

---

## Bottom Line

**What we're doing**: Proving GPU co-location causes stragglers in LLM inference

**How**: Run same workload on 3 GPUs:
- GPU 0: Clean (baseline)
- GPU 1: Injected (straggler expected)
- GPU 2: Shadow (validates isolation)

**Why aggregated is better**: 90% less complexity, same scientific validity, results in hours not days.

**Confidence**: HIGH - This is standard vLLM usage with minimal code changes. Should work on first try.
