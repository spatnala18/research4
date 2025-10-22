# Problem Analysis: Disaggregated Inference & Straggler Experiments

**Date**: October 21, 2025  
**Status**: Systematic debugging & path to completion

---

## Final Goal

**Hypothesis**: Load injection on co-located GPU causes stragglers in the primary decode instance, observable through increased inter-token latency (ITL) variance.

**Success Criteria**:
- Baseline run: Clean ITL p95 distribution
- Injected run: ≥30% increase in ITL p95 
- Shadow decode (clean GPU): Minimal ITL increase
- Conclusion: Proves resource contention from co-location causes stragglers

---

## Current State Assessment

### ✅ What Works

1. **Infrastructure Setup**
   - 3 vLLM instances start successfully with `--enforce-eager` flag
   - Prefill (GPU 0, port 8100): Healthy, `/health` responds 200 OK
   - Primary decode (GPU 1, port 8200): Healthy startup, API server listening
   - Shadow decode (GPU 2, port 8300): Healthy startup, API server listening
   - All KV connector ports bound correctly (14579/14580/14581)
   - P2pNcclConnector initialized on all instances without NCCL errors

2. **Scripts & Tooling**
   - `scripts/start_vllm_instances.sh`: Launches trio with preflight port checks
   - `scripts/stop_vllm_instances.sh`: Gracefully stops all PIDs, verifies port cleanup
   - `scripts/generate_workload.py`: Creates synthetic workload with straggler triggers
   - Experiment framework: `experiments/baseline.py`, `experiments/run_injected.py` ready
   - Metrics collector: Computes TTFT, ITL percentiles, E2E latency from token events

3. **Codebase Quality**
   - Type-safe dataclasses for Request, TokenEvent, RequestMetrics
   - YAML-based configuration (experiment_config.yaml, vllm_config.yaml)
   - Structured data paths (data/workloads/, data/runs/, data/analysis/)

### ❌ What Fails

1. **Request Handling in Disaggregated Mode**
   - **Symptom**: Direct call to decode endpoint crashes the engine
   - **Error**: `ValueError: Request id chatcmpl-4835807a68144e29b36f5848e7f370fe does not contain hostname and port`
   - **Location**: `vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py:475`
   - **Root Cause**: P2pNcclConnector expects request_id to contain embedded endpoint metadata:
     - Prefill (producer) expects pattern: `___decode_addr_<ip>:<http_port>`
     - Decode (consumer) expects pattern: `___prefill_addr_<ip>:<http_port>___`
   - **Impact**: OpenAI-style requests generate vanilla IDs (e.g., "chatcmpl-..."), causing parse failure

2. **Current Client Implementation**
   - `src/orchestrator/client.py` sends requests only to decode endpoint
   - No mechanism to decorate request_id with P2P metadata
   - No prefill→decode coordination in request flow

### 🔍 Root Cause Deep Dive

According to vLLM's P2pNcclConnector implementation:

```python
# vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py:460-475
@staticmethod
def parse_request_id(request_id: str, is_prefill=True) -> tuple[str, int]:
    if is_prefill:
        pattern = r"___decode_addr_(.*):(\d+)"
    else:
        pattern = r"___prefill_addr_(.*):(\d+)___"
    
    match = re.search(pattern, request_id)
    if match:
        ip = match.group(1)
        port = int(match.group(2))
        return ip, port
    raise ValueError(
        f"Request id {request_id} does not contain hostname and port")
```

**Implication**: The connector uses request_id as the **routing key** for KV cache transfer. The prefill instance parses the decode address to know where to send KV; the decode instance parses the prefill address to know where to receive from.

**Why this design**: In a distributed setup, instances don't have global knowledge of topology. The request_id carries the routing information from the coordinator/scheduler that knows the full topology.

---

## Documentation Insights

### vLLM Disaggregated Inference Architecture

From the PyTorch blog and vLLM docs:

1. **Separation of Concerns**:
   - Prefill: Computes KV cache for prompt tokens (compute-bound)
   - Decode: Generates output tokens using transferred KV (memory-bound)
   - KV Transfer: NCCL-based peer-to-peer or distributed storage connectors

2. **Supported Connectors**:
   - `PyNcclConnector`: Direct GPU-to-GPU over NVLink/IB (lowest latency)
   - `VllmMooncakeConnector`: Distributed KV cache via Mooncake storage
   - `SimpleConnector`: For testing/single-node

3. **Expected Request Flow** (from docs):
   - External scheduler/router receives request
   - Scheduler assigns prefill and decode instances
   - Scheduler decorates request_id with routing metadata
   - Prefill processes prompt, saves KV to connector
   - Decode loads KV from connector, generates tokens
   - Both use the same request_id for coordination

4. **Key Insight**: vLLM's OpenAI API endpoints are **not** designed to be called directly in disaggregated mode. They expect an external orchestrator to:
   - Manage topology
   - Route requests
   - Decorate request IDs
   - Handle failures

---

## Gap Analysis

### Missing Component: Request Router/Orchestrator

**What we need**:
- A coordinator that knows the prefill and decode endpoints
- Decorates each request_id with both addresses
- Sends prefill request first (non-streaming, just for KV compute)
- Then sends decode request (streaming for output tokens)
- Returns decode output to client

**What we have**:
- Direct OpenAI client calls to decode endpoint
- No request_id decoration
- No prefill coordination

**Why the existing client fails**:
1. Sends to decode only → no KV available
2. Uses default request_id format → parse error
3. No prefill→decode handoff

---

## Solution Design

### Option 1: Build Custom Router (Recommended)

**Approach**:
1. Create `src/orchestrator/disagg_router.py`:
   - Accepts standard prompt/params
   - Generates decorated request_id: `req-{uuid}___prefill_addr_{prefill_ip}:{prefill_http}______decode_addr_{decode_ip}:{decode_http}`
   - Sends non-streaming request to prefill (with `max_tokens=0` or prefill-only flag)
   - Waits for prefill completion (monitors KV save)
   - Sends streaming request to decode with same request_id
   - Streams output back to caller

2. Update `src/orchestrator/client.py`:
   - Add `use_router=True` flag
   - Route through disagg_router when enabled
   - Fall back to direct decode for non-disaggregated mode

**Pros**:
- Clean separation of concerns
- Works with existing vLLM instances
- Full control over request flow

**Cons**:
- Extra hop adds ~1-2ms latency (negligible)
- Need to implement prefill completion detection

### Option 2: Patch vLLM Request ID Generation (Not Recommended)

**Approach**:
- Modify vLLM's OpenAI serving layer to auto-decorate request_ids
- Requires forking and maintaining vLLM

**Pros**:
- No router needed

**Cons**:
- High maintenance burden
- vLLM updates will break our patches
- Upstream vLLM expects external orchestrator

### Option 3: Use vLLM's Experimental Scheduler API (Future)

**Approach**:
- Wait for vLLM's native disaggregated scheduler
- Documented in roadmap but not yet released

**Pros**:
- Official support

**Cons**:
- Not available now
- Timeline unclear

---

## Recommended Path Forward

### Phase 1: Implement Router (Priority 1)

1. **Create disaggregated router** (`src/orchestrator/disagg_router.py`):
   ```python
   class DisaggregatedRouter:
       def __init__(self, prefill_url, decode_url):
           # Store endpoints, get IPs/ports from config
       
       def generate_request_id(self, base_id: str) -> str:
           # Format: base___prefill_addr_IP:PORT______decode_addr_IP:PORT
       
       async def send_request(self, prompt, max_tokens, **kwargs):
           # Step 1: Prefill (non-streaming, just KV)
           # Step 2: Decode (streaming, with KV from prefill)
           # Return: async generator of tokens
   ```

2. **Update client.py** to use router:
   - Add router mode selection
   - Wire into existing token event collection

3. **Test with single request**:
   ```bash
   # Generate test workload
   python scripts/generate_workload.py --num-requests 5
   
   # Run with router
   python experiments/baseline.py --workload data/workloads/synth_5req_seed42.json
   ```

4. **Verify in logs**:
   - Prefill log: `start_save_kv`, `send_tensor` with request_id
   - Decode log: `start_load_kv`, `recv_tensor` with same request_id
   - No `ValueError` about request_id parsing

### Phase 2: Run Experiments (Priority 2)

1. **Generate full workload**:
   ```bash
   python scripts/generate_workload.py --num-requests 100
   ```

2. **Baseline run** (no load injection):
   ```bash
   python experiments/baseline.py \
       --workload data/workloads/synth_100req_seed42.json \
       --output-dir data/runs/baseline_clean
   ```

3. **Injected runs** (with load):
   ```bash
   # Medium injection
   python experiments/run_injected.py \
       --workload data/workloads/synth_100req_seed42.json \
       --preset medium
   
   # Heavy injection
   python experiments/run_injected.py \
       --workload data/workloads/synth_100req_seed42.json \
       --preset heavy
   ```

4. **Shadow decode comparison**:
   - Modify `run_injected.py` to use shadow endpoint (8300)
   - Run same workload, verify minimal ITL increase

### Phase 3: Analyze Results (Priority 3)

1. **Compute comparative metrics**:
   - Load metrics from `data/runs/*/request_metrics.json`
   - Compare ITL p50/p95/p99 across runs
   - Generate plots (ITL CDF, time-series)

2. **Validate hypothesis**:
   - Baseline ITL p95: ~X ms
   - Injected ITL p95: ~Y ms (expect Y ≥ 1.3X)
   - Shadow ITL p95: ~X ms (minimal change)
   - Conclusion: Load injection causes stragglers on primary, shadow is immune

---

## Success Metrics

### Technical Success
- [ ] Router successfully decorates request_ids
- [ ] Prefill logs show KV save for each request
- [ ] Decode logs show KV load for each request
- [ ] No request_id parse errors
- [ ] Token streaming works end-to-end

### Experiment Success
- [ ] Baseline run completes with N=100 requests
- [ ] Injected run shows ≥30% ITL p95 increase
- [ ] Shadow run shows <10% ITL p95 increase
- [ ] Data saved to `data/runs/` with manifests

### Research Success
- [ ] Hypothesis validated: Co-location causes stragglers
- [ ] Quantified impact: X% ITL increase under load
- [ ] Demonstrated: Shadow decode provides clean alternative

---

## Timeline Estimate

- **Router implementation**: 2-3 hours
- **Integration & testing**: 1 hour
- **Workload generation**: 10 minutes
- **Baseline experiment**: 5-10 minutes runtime
- **Injected experiments**: 10-15 minutes each
- **Analysis & plots**: 1 hour

**Total**: ~5-6 hours active work, ~30 minutes compute time

---

## Risks & Mitigations

### Risk 1: Prefill-Decode Coordination Complex
- **Mitigation**: Start with simple sequential calls, optimize later
- **Fallback**: Use completion API instead of streaming for prefill

### Risk 2: KV Transfer Doesn't Work
- **Symptoms**: Decode generates garbage or crashes
- **Debug**: Check NCCL logs, verify connector initialization
- **Fallback**: Use SimpleConnector for testing

### Risk 3: Load Injector Insufficient
- **Symptoms**: ITL increase <30%
- **Mitigation**: Increase injector intensity (heavy preset)
- **Alternative**: Add more injector instances

---

## Next Immediate Actions

1. ✅ Document current state (this file)
2. 🔄 Implement `DisaggregatedRouter` class
3. 🔄 Update `OrchestratorClient` to use router
4. 🔄 Test with 1 request, verify logs
5. ⏸️ Scale to 5 requests, verify no errors
6. ⏸️ Run full baseline experiment
7. ⏸️ Run injected experiments
8. ⏸️ Analyze & validate hypothesis

---

## References

- [vLLM Disaggregated Prefill Docs](https://docs.vllm.ai/en/stable/features/disagg_prefill.html)
- [PyTorch Blog: Disaggregated Inference](https://pytorch.org/blog/disaggregated-inference-at-scale-with-pytorch-vllm/)
- vLLM P2pNcclConnector source: `venv/lib/python3.10/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/p2p/`
- Project config: `config/vllm_config.yaml`, `config/experiment_config.yaml`

---

**Status**: Ready to implement router. All infrastructure in place, clear path to completion.
