# Summary: Straggler Detection in Disaggregated LLM Inference

**Status**: Pivoting from vLLM → TensorRT-LLM  
**Branch**: `tensorrt-llm`  
**Date**: October 21, 2025

---

## What We're Proving

**Hypothesis**: When a decode GPU is shared with other workloads (multi-tenancy), it creates performance stragglers that are observable through increased tail latency (p95 ITL), while a clean decode GPU maintains baseline performance.

**Why It Matters**: 
- Cloud providers co-locate workloads to maximize GPU utilization
- Tail latency (p95/p99) matters for user experience
- Detecting stragglers enables automatic mitigation (workload migration)

---

## Experimental Design

```
Workload → Orchestrator
              ↓
    ┌─────────┼─────────┐
    ▼         ▼         ▼
 Prefill   Primary   Shadow
 (GPU 0)   (GPU 1)   (GPU 2)
           + Load      Clean
           Inject
```

**3 Runs**:
1. **Baseline**: Primary decode, no injection → Measure clean ITL p95
2. **Injected**: Primary decode, with GPU load → Expect ITL p95 ↑ ≥30%
3. **Shadow**: Shadow decode, no injection → Expect ITL p95 stays flat

**Success = Primary shows ≥30% increase, Shadow shows <10% increase**

---

## Metrics

- **ITL (Inter-Token Latency)**: Time between consecutive output tokens
  - p50 (median), p95 (tail), p99 (extreme tail)
- **TTFT (Time to First Token)**: Prefill latency
- **E2E (End-to-End)**: Total request duration

**Primary Metric**: ITL p95 (captures stragglers)

---

## Why TensorRT-LLM Instead of vLLM?

### vLLM Issues (Previous Attempt)
❌ P2pNcclConnector requires custom request_id decoration (`___prefill_addr_IP:PORT___`)  
❌ OpenAI client incompatible with custom request_id parameter  
❌ Undocumented coordination protocol  
❌ Requests timeout (60s) on prefill  
❌ Experimental V1 engine, sparse documentation  

### TensorRT-LLM Advantages
✅ Simple KV cache API: `kv_cache_id` parameter  
✅ Standard OpenAI-compatible endpoints  
✅ Production-ready disaggregated inference  
✅ Comprehensive documentation  
✅ Better performance (optimized CUDA kernels)  
✅ Used at scale by NVIDIA  

---

## Implementation Plan

### Phase 1: Setup (3-4 hours)
1. Install TensorRT-LLM
2. Convert Llama-3.1-8B to TRT engines (prefill + decode)
3. Start 3 instances (prefill, primary, shadow)
4. Test end-to-end request flow

### Phase 2: Orchestration (2-3 hours)
1. Build coordinator to handle prefill→decode routing
2. Implement KV cache ID propagation
3. Collect token timestamps (ITL calculation)
4. Aggregate metrics (p50/p95/p99)

### Phase 3: Workload & Injection (1-2 hours)
1. Generate synthetic workload (100 requests)
   - 85% normal: 50-800 token prompts, 100-250 token outputs
   - 15% triggers: 2000-6000 token prompts, 350-500 token outputs
2. Implement load injector (small LLM on GPU 1)
   - Medium preset: 10 QPS, batch 32
   - Heavy preset: 20 QPS, batch 64

### Phase 4: Experiments (1 hour)
1. Baseline run (primary, no injection)
2. Injected run (medium intensity)
3. Injected run (heavy intensity)
4. Shadow run (control group)

### Phase 5: Analysis (2-3 hours)
1. Compute ITL percentiles for each run
2. Calculate % change (injected vs baseline)
3. Generate plots (CDFs, time-series, box plots)
4. Validate hypothesis (≥30% increase? Shadow flat?)

**Total Estimate**: 9-13 hours

---

## Key Technical Differences

### vLLM Request Flow (Broken)
```python
# Had to manually decorate request_id
request_id = f"req-123___prefill_addr_{prefill_ip}:8100______decode_addr_{decode_ip}:8200"

# OpenAI client rejected custom request_id
response = await client.completions.create(
    request_id=request_id  # ❌ TypeError
)
```

### TensorRT-LLM Request Flow (Clean)
```python
# Step 1: Prefill (compute KV cache)
prefill_resp = requests.post("/v1/completions", json={
    "prompt": "Hello",
    "max_tokens": 1,
    "return_kv_cache": True,  # ✅ Simple flag
})
kv_id = prefill_resp.json()["kv_cache_id"]

# Step 2: Decode (use KV cache)
decode_resp = requests.post("/v1/completions", json={
    "prompt": "Hello",
    "max_tokens": 10,
    "kv_cache_id": kv_id,  # ✅ Clean reference
    "stream": True
})
```

---

## Files Created

### Documentation
- `HYPOTHESIS_AND_PLAN.md` - Detailed hypothesis, experimental design, timeline
- `TENSORRT_SETUP.md` - Installation guide, configuration, API usage
- `PROBLEM_ANALYSIS.md` - vLLM issues encountered, lessons learned

### Code (To Be Implemented)
- `scripts/start_trt_instances.sh` - Launch prefill/decode instances
- `scripts/stop_trt_instances.sh` - Graceful shutdown
- `src/orchestrator/trt_coordinator.py` - Request routing with KV cache
- `src/orchestrator/trt_client.py` - TRT-LLM API client
- `scripts/generate_workload.py` - Synthetic workload generator (reuse)
- `scripts/load_injector.py` - Background GPU load
- `experiments/baseline_trt.py` - Baseline experiment runner
- `experiments/injected_trt.py` - Injected experiment runner
- `config/tensorrt_config.yaml` - Instance configurations

---

## Current Status

✅ **Completed**:
- Hypothesis documented
- Experimental design defined
- vLLM issues analyzed
- TensorRT-LLM setup guide created
- Git branch `tensorrt-llm` created
- Task breakdown planned

⏸️ **Next Steps**:
1. Install TensorRT-LLM dependencies
2. Convert Llama-3.1-8B model
3. Test single request end-to-end
4. Implement orchestrator
5. Run experiments
6. Validate hypothesis

---

## Success Criteria Recap

**Hypothesis Validated If**:
- ✅ Primary decode ITL p95 increases ≥30% under load injection
- ✅ Shadow decode ITL p95 increases <10% (proves isolation)
- ✅ Correlation with load intensity (heavy > medium > baseline)
- ✅ Straggler triggers show amplified effect

**Hypothesis Rejected If**:
- ❌ Primary and shadow both increase (external factor)
- ❌ ITL p95 change <10% (insufficient contention)
- ❌ No correlation with load intensity

---

## Questions & Clarifications

**Q: Why disaggregated inference?**  
A: Separating prefill (compute-bound) and decode (memory-bound) stages on different GPUs is a common production optimization. We want to prove that decode stragglers are detectable.

**Q: Why 3 GPUs?**  
A: GPU 0 (prefill) is control, GPU 1 (primary decode) is experimental with injection, GPU 2 (shadow decode) is control to prove the issue is GPU-local, not network/prefill-related.

**Q: Why ITL instead of TTFT or E2E?**  
A: ITL (inter-token latency) is most sensitive to decode-stage contention. TTFT measures prefill (which is clean), E2E averages over both stages.

**Q: What if TensorRT-LLM also has issues?**  
A: Fallback to PyTorch native with manual KV cache management, or use synthetic GPU load without actual LLM inference.

---

## Ready to Proceed?

Branch created: `tensorrt-llm`  
Documentation complete: ✅  
Next action: Install TensorRT-LLM and start Phase 1
