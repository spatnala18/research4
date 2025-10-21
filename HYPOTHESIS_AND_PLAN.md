# Straggler Detection Hypothesis & Experimental Plan

**Date**: October 21, 2025  
**Status**: Pivoting from vLLM to TensorRT-LLM for better disaggregated inference support

---

## Research Hypothesis

**Primary Hypothesis**: In disaggregated LLM inference systems where prefill and decode stages run on separate GPU instances, co-locating additional computational workload on the decode GPU causes measurable performance degradation (stragglers) observable through increased inter-token latency (ITL) variance.

**Specific Prediction**: When load injection is active on the primary decode GPU (GPU 1), the p95 inter-token latency will increase by ≥30% compared to baseline conditions, while a shadow decode instance on a clean GPU (GPU 2) maintains baseline performance.

---

## Why This Matters

1. **Cloud Multi-Tenancy**: In production, decode instances often share GPUs with other workloads or co-located services
2. **Resource Contention**: GPU memory bandwidth, compute contention, and PCIe bottlenecks can create stragglers
3. **Tail Latency**: p95/p99 latencies matter for user experience, but averages hide stragglers
4. **Detection & Mitigation**: Proving we can detect stragglers enables:
   - Automatic workload migration (primary → shadow)
   - Dynamic resource allocation
   - SLA violation prevention

---

## Experimental Design

### Architecture

```
┌─────────────┐
│  Workload   │
│  Generator  │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  Orchestrator   │
│  (Coordinator)  │
└────────┬────────┘
         │
         ├──────────────────────┬──────────────────────┐
         ▼                      ▼                      ▼
    ┌─────────┐          ┌──────────┐          ┌──────────┐
    │ Prefill │          │ Primary  │          │  Shadow  │
    │ GPU 0   │──KV────▶ │  Decode  │          │  Decode  │
    │ Port    │  Cache   │  GPU 1   │          │  GPU 2   │
    │ 8100    │          │  Port    │          │  Port    │
    └─────────┘          │  8200    │          │  8300    │
                         │          │          │          │
                         │ ┌──────┐ │          │          │
                         │ │Load  │ │          │          │
                         │ │Inject│ │          │  (Clean) │
                         │ └──────┘ │          │          │
                         └──────────┘          └──────────┘
                            ↑ Straggler           ↑ Baseline
                              Expected            Performance
```

### Components

1. **Prefill Instance** (GPU 0):
   - Processes prompt tokens
   - Computes KV cache
   - Transfers KV to decode instances
   - Not under test (clean)

2. **Primary Decode Instance** (GPU 1):
   - Receives KV cache from prefill
   - Generates output tokens
   - **Co-located with load injector** (contention source)
   - Expected to show stragglers

3. **Shadow Decode Instance** (GPU 2):
   - Identical configuration to primary
   - Receives same KV cache
   - **No co-located workload** (control group)
   - Should maintain baseline performance

4. **Load Injector** (GPU 1):
   - Small LLM (e.g., OPT-125M) running concurrent requests
   - Configurable intensity (medium/heavy)
   - Creates GPU memory bandwidth + compute contention

### Workload Characteristics

**Normal Requests** (85%):
- Prompt length: 50-800 tokens (uniform distribution)
- Output length: 100-250 tokens
- Arrival pattern: Poisson with target QPS
- Expected ITL: Baseline distribution

**Straggler Triggers** (15%):
- Prompt length: 2000-6000 tokens (long context)
- Output length: 350-500 tokens (longer generation)
- Purpose: Stress test - should be more sensitive to contention
- Expected ITL: Higher baseline, amplified under load

### Metrics

**Primary Metrics**:
- **ITL (Inter-Token Latency)**: Time between consecutive tokens
  - p50 (median): Represents typical performance
  - p95: Captures tail latency / stragglers
  - p99: Extreme stragglers
- **TTFT (Time to First Token)**: Prefill latency (should be stable - prefill is clean)
- **E2E (End-to-End Latency)**: Total request duration

**Comparison Points**:
1. Baseline: Primary decode without load injection
2. Injected (Medium): Primary with moderate GPU contention
3. Injected (Heavy): Primary with high GPU contention
4. Shadow (All Conditions): Control - should stay flat

### Success Criteria

**Hypothesis Validated If**:
1. **Primary ITL p95 increases ≥30%**: Injected vs Baseline
2. **Shadow ITL p95 increases <10%**: Proves isolation
3. **Correlation with load intensity**: Heavy > Medium > Baseline
4. **TTFT remains stable**: Confirms prefill unaffected
5. **Straggler triggers amplify effect**: Higher ITL increase than normal requests

**Hypothesis Rejected If**:
- Primary and shadow show similar ITL increases (implies external factor)
- ITL p95 change <10% (contention insufficient or not observable)
- No correlation with injector intensity

---

## Implementation Tasks

### Phase 1: TensorRT-LLM Setup
- [ ] Install TensorRT-LLM and dependencies
- [ ] Convert Llama-3.1-8B to TensorRT engine format
- [ ] Configure disaggregated prefill/decode (in-flight batching)
- [ ] Test KV cache transfer between instances
- [ ] Verify all 3 instances can start and serve requests

### Phase 2: Orchestration Layer
- [ ] Implement coordinator to route requests to prefill → decode
- [ ] Handle request_id propagation for KV lookup
- [ ] Build token-level timing collection (timestamp per token)
- [ ] Implement metrics aggregation (ITL percentiles, TTFT, E2E)

### Phase 3: Workload Generation
- [ ] Synthetic workload generator:
  - Configurable request count, arrival pattern
  - Normal vs straggler trigger distribution
  - Prompt/output length sampling
- [ ] Load injector:
  - Small model for background load
  - Intensity presets (medium/heavy)
  - Co-location on GPU 1

### Phase 4: Experiment Execution
- [ ] **Baseline Run**: Primary decode, no injection
  - Establish clean ITL distribution
  - N=100 requests, record all metrics
- [ ] **Injected Run (Medium)**: Primary with moderate load
  - Same workload, medium injector preset
  - Compare ITL p95 vs baseline
- [ ] **Injected Run (Heavy)**: Primary with heavy load
  - Same workload, heavy injector preset
  - Expect larger ITL p95 increase
- [ ] **Shadow Run**: Route to GPU 2 during injection
  - Prove clean GPU maintains baseline performance

### Phase 5: Analysis & Validation
- [ ] Compute comparative metrics:
  - ITL p50/p95/p99 for each condition
  - Percentage change (injected vs baseline)
  - Statistical significance tests
- [ ] Generate visualizations:
  - ITL CDF plots (overlay all conditions)
  - Time-series ITL scatter plots
  - Box plots showing p50/p95/p99 comparison
- [ ] Validate hypothesis:
  - Primary ≥30% increase? ✓/✗
  - Shadow <10% increase? ✓/✗
  - Intensity correlation? ✓/✗
- [ ] Document findings

---

## Why TensorRT-LLM?

**Advantages over vLLM**:
1. **Native Disaggregation**: First-class support for prefill/decode separation
2. **Better Documentation**: Clear APIs for KV cache management
3. **Production-Ready**: Used at scale by NVIDIA, more mature
4. **Performance**: Optimized kernels, better GPU utilization
5. **Debugging**: Clearer error messages, better observability

**vLLM Issues Encountered**:
- P2pNcclConnector requires custom request_id decoration
- Undocumented coordination protocol
- OpenAI API wrapper incompatible with custom request_ids
- Timeout issues with prefill requests
- Experimental V1 engine with limited docs

---

## Expected Timeline

- **Phase 1** (TRT-LLM Setup): 3-4 hours
  - Model conversion: 1 hour
  - Instance configuration: 1 hour  
  - Testing: 1-2 hours

- **Phase 2** (Orchestration): 2-3 hours
  - Coordinator implementation: 1-2 hours
  - Metrics collection: 1 hour

- **Phase 3** (Workload): 1-2 hours
  - Generator: 1 hour
  - Injector: 30 min - 1 hour

- **Phase 4** (Experiments): 1 hour
  - 4 runs × 10-15 min each

- **Phase 5** (Analysis): 2-3 hours
  - Metrics computation: 30 min
  - Visualization: 1 hour
  - Documentation: 1-1.5 hours

**Total**: 9-13 hours (1-2 days of focused work)

---

## Risk Mitigation

**Risk 1**: TensorRT-LLM harder to set up than expected
- **Mitigation**: Use Docker image with pre-installed TRT-LLM
- **Fallback**: Use PyTorch native disaggregation (simpler but less optimized)

**Risk 2**: Load injector doesn't create sufficient contention
- **Mitigation**: Multiple injector instances, memory-intensive operations
- **Fallback**: Use synthetic GPU load (matrix multiplications in tight loop)

**Risk 3**: ITL variance too high to detect signal
- **Mitigation**: Increase sample size (N=500 requests), use statistical tests
- **Fallback**: Focus on TTFT or other more stable metrics

**Risk 4**: Shadow decode shows contamination
- **Mitigation**: Verify GPU isolation (nvidia-smi, PCIe topology)
- **Fallback**: Use 3rd GPU if available, or separate node

---

## Deliverables

1. **Code Repository**:
   - TensorRT-LLM setup scripts
   - Orchestrator implementation
   - Workload generator + injector
   - Experiment runners

2. **Data**:
   - Raw request logs with token timestamps
   - Aggregated metrics (ITL/TTFT/E2E distributions)
   - Run manifests (config, workload, results)

3. **Analysis**:
   - Comparison tables (baseline vs injected)
   - Visualization plots (CDFs, time-series, box plots)
   - Statistical test results

4. **Documentation**:
   - This hypothesis document
   - Setup guide (how to reproduce)
   - Results summary (hypothesis validated or rejected)
   - Lessons learned

---

## Next Steps

1. ✅ Document hypothesis and plan (this file)
2. 🔄 Create `tensorrt-llm` git branch
3. ⏸️ Install TensorRT-LLM and dependencies
4. ⏸️ Convert Llama-3.1-8B model
5. ⏸️ Set up disaggregated prefill/decode instances
6. ⏸️ Implement coordinator and metrics collection
7. ⏸️ Generate workload and run experiments
8. ⏸️ Analyze results and validate hypothesis

**Current Status**: Planning complete, ready to start TensorRT-LLM branch
