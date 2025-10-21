# Assumptions & Open Questions

**Last Updated**: October 20, 2025

## Platform Assumptions
### ✅ To Be Confirmed
- [ ] **NVLink Topology**: Assuming GPUs 0-1-2 are connected via NVSwitch
  - **Action**: Run `nvidia-smi topo -m` on cluster to verify
  - **Impact**: If no NVLink, must use SharedStorageConnector (higher latency)

- [ ] **CUDA Version**: Assuming CUDA 12.1+ is installed
  - **Action**: Run `nvidia-smi` or `nvcc --version` to confirm
  - **Impact**: H100 optimizations require CUDA 12.1+; older versions may work but slower

- [ ] **vLLM Version**: Assuming vLLM ≥ 0.6.0 is available
  - **Action**: Check `pip show vllm` or install if needed
  - **Impact**: Disaggregated prefill requires v0.6.0+; P2pNccl needs recent versions

### ✅ Model Access
- [ ] **Hugging Face Access**: Assuming access to `meta-llama/Meta-Llama-3.1-8B-Instruct`
  - **Action**: Check if model is gated; may need HF token
  - **Impact**: If gated, need to accept terms and set HF_TOKEN env var

### ✅ Storage
- [ ] **Scratch Space**: Assuming writable storage for logs/results
  - **Action**: Determine if using `/scratch/`, `/tmp/`, or home directory
  - **Impact**: Logs can be ~100-500MB per run; need sufficient space

## Implementation Assumptions
### Workload Generation
- **Assumption**: Llama tokenizer produces ~1.3 tokens per English word
  - **Impact**: Prompt generation targets may vary by ±20%
  - **Mitigation**: Will validate actual token counts in generated workload

- **Assumption**: Coding-style prompts (function descriptions, code context) are representative
  - **Impact**: Real user traffic may have different patterns
  - **Mitigation**: Using varied prompt templates; can add real datasets later

### Load Injection
- **Assumption**: Co-locating injector on GPU 1 creates sufficient contention
  - **Impact**: If contention too weak, may need to increase injector intensity
  - **Mitigation**: Have medium/heavy presets; can tune further if needed

- **Assumption**: opt-125m model is small enough to not dominate GPU 1
  - **Impact**: If injector too aggressive, may completely starve primary decode
  - **Mitigation**: Monitor GPU utilization; adjust gpu_memory_utilization if needed

### vLLM Behavior
- **Assumption**: vLLM's disaggregated prefill transfers KV once after prefill completes
  - **Impact**: Prefill latency adds to TTFT; decode ITL is isolated
  - **Verification**: Will measure TTFT separately from decode ITL

- **Assumption**: P2pNccl connector has <10ms overhead for KV transfer
  - **Impact**: If transfer is slow, may conflate transfer latency with decode slowness
  - **Mitigation**: Check vLLM logs for transfer timing; use SharedStorage as fallback

### Metrics Collection
- **Assumption**: Client-side timestamps (Python time.time()) have sufficient precision
  - **Impact**: ITL measurements accurate to ~1ms (sufficient for detecting 10ms+ spikes)
  - **Mitigation**: Use monotonic clock; single client process avoids clock skew

- **Assumption**: vLLM streams tokens incrementally (not buffered)
  - **Impact**: Per-token ITL reflects real decode timing
  - **Verification**: Check vLLM streaming behavior in logs

## Known Limitations (Prototype Phase)
### Scope Constraints
1. **Single-node only**: Not testing multi-node disaggregated inference
   - **Impact**: Results specific to NVLink/NVSwitch latency profile

2. **Synthetic workload**: Not using real user traces
   - **Impact**: May miss production-specific patterns
   - **Future**: Can integrate ShareGPT or internal logs later

3. **No concurrent users**: Requests arrive according to schedule, not live clients
   - **Impact**: No network variability or client-side delays
   - **Acceptable**: Focus is on GPU-side stragglers, not network effects

4. **Fixed model**: Only testing Llama-3.1-8B
   - **Impact**: Results may not generalize to larger/smaller models
   - **Future**: Can test 70B or 405B if needed

### Implementation Simplifications
1. **No retry logic**: Assume vLLM instances stay healthy during runs
   - **Risk**: If instance crashes, experiment fails
   - **Mitigation**: Health checks before starting; can add retries later

2. **No dynamic QPS adjustment**: Fixed arrival schedule
   - **Risk**: May not fully saturate or may over-saturate GPU
   - **Mitigation**: Can tune mean QPS in config; start conservative (2.0 QPS)

3. **Injector runs continuously**: No intelligent start/stop
   - **Risk**: May waste resources if run ends early
   - **Acceptable**: Experiments are short (50-100s); manual shutdown is fine

## Open Questions
### Pre-Implementation
1. **Q**: Should we test SharedStorageConnector first before P2pNccl?
   - **Trade-off**: Easier setup vs higher latency baseline
   - **Recommendation**: Try P2pNccl first; fall back if issues

2. **Q**: Should warmup runs be separate experiments or built into each run?
   - **Trade-off**: Cleaner data vs more manual steps
   - **Recommendation**: Built-in warmup phase (5-10 requests, not logged)

3. **Q**: How to handle OOM if GPU 1 over-subscription fails?
   - **Mitigation**: Reduce primary to 0.60 and injector to 0.25
   - **Alternative**: Move injector to GPU 3 (but loses co-location benefit)

### Post-Implementation
1. **Q**: If medium injector doesn't show strong effect, should we skip to heavy?
   - **Decision**: Run medium first; if p95 increase <20%, escalate to heavy

2. **Q**: Should control runs (shadow without injection) be mandatory?
   - **Decision**: Optional for midpoint; useful for showing "clean GPU" baseline

3. **Q**: What if natural variance is high (>30% CV in ITL)?
   - **Mitigation**: Increase sample size to 200 requests; multiple runs

## Validation Checklist (Before First Run)
- [ ] Verify NVLink topology supports P2pNccl
- [ ] Confirm CUDA 12.1+ installed
- [ ] Verify vLLM version ≥ 0.6.0
- [ ] Test model download (may need HF token)
- [ ] Check available storage space (≥5GB for logs)
- [ ] Verify Python 3.10 or 3.11
- [ ] Test manual vLLM instance startup (one instance as sanity check)
- [ ] Validate client can connect to vLLM HTTP API

## Risk Mitigation Summary
| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| No NVLink | Low | High | Use SharedStorageConnector |
| vLLM version too old | Medium | High | Install/upgrade vLLM |
| OOM on GPU 1 | Medium | Medium | Reduce memory utilization |
| Weak contention effect | Medium | Medium | Increase injector intensity |
| Model access gated | Low | Low | Obtain HF token |
| High natural variance | Low | Medium | Increase sample size |
