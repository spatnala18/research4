# Prefill-Decode (PD) Disaggregation Baseline Design for Straggler Rescue

## Executive Summary

This document outlines the design for a 4-GPU H100 baseline system to evaluate mid-flight straggler rescue through risk-triggered KV cache migration in vLLM's disaggregated prefill-decode architecture. The baseline establishes measurement infrastructure for comparing standard PD disaggregation against the proposed adaptive migration mechanism.

---

## 1. Hardware Configuration & Topology

### 1.1 Physical Setup: 4x H100 GPUs

**Decision: 3 Decode Workers + 1 Prefill Worker**

**Justification:**
- **Decode-heavy workload characteristics**: After initial prefill, most GPU cycles are spent in decode phase (generating tokens one at a time). A 3:1 decode-to-prefill ratio reflects real-world LLM serving workloads where decode is the bottleneck.
- **Straggler observation space**: With 3 decode workers, we have sufficient diversity to observe performance variance, detect stragglers, and measure migration benefits. A single decode worker would eliminate the migration target space.
- **Prefill capacity**: Modern H100s can handle prefill batching efficiently. One dedicated prefill GPU can sustain throughput for 3 decode workers under typical request rates (assuming prompt lengths of 512-2048 tokens).
- **Migration target availability**: With 3 decode workers, at any given time, 1-2 GPUs will likely have spare capacity to serve as migration targets, enabling realistic rescue scenarios.

**Alternative Considered (2+2 split):** Rejected because it over-provisions prefill capacity and reduces the decode worker pool, limiting straggler diversity and migration opportunities.

### 1.2 NVLink/NVSwitch Topology

**Assumption:** H100 instance has NVLink/NVSwitch fabric with all-to-all connectivity (typical for DGX H100 or HGX H100 configurations).

**Validation Required:**
```bash
nvidia-smi topo -m
```

**Critical for KV Migration:**
- **Bandwidth**: NVLink 4.0 provides 900 GB/s bidirectional per GPU (25 links × 25 GB/s per link)
- **Latency**: Sub-microsecond GPU-to-GPU communication for peer memory access
- **Page migration**: vLLM's PagedAttention stores KV cache in 16KB-1MB pages (configurable). With 300 GB/s effective bandwidth, migrating 1GB of KV cache takes ~3-4ms, which is acceptable compared to decode iteration time (10-50ms depending on model size).

**Design Implication:** KV migration will use CUDA peer-to-peer memory copy via `cudaMemcpyPeerAsync` to leverage NVLink fabric.

---

## 2. vLLM Instance Architecture

### 2.1 Disaggregation Mode: Separate Prefill and Decode Instances

**Decision: Run 2 separate vLLM instances**
1. **Prefill Instance** (GPU 0): Handles only prompt processing
2. **Decode Instance** (GPUs 1-3): Handles only token generation

**Justification:**
- **Clear separation of concerns**: Isolates prefill and decode phases, preventing interference and simplifying metrics collection.
- **Independent scaling**: Allows different batch sizes, scheduling policies, and memory configurations for each phase.
- **KV cache transfer protocol**: vLLM's disaggregated mode already implements KV cache serialization/deserialization between prefill and decode, which we'll extend for mid-flight migration.
- **Baseline fidelity**: Mirrors production-grade disaggregated serving architectures (e.g., Splitwise, DistServe).

**Configuration Parameters:**

**Prefill Instance (GPU 0):**
```python
vllm_prefill_config = {
    "model": "meta-llama/Llama-2-13b-hf",  # or 70b if memory allows
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.85,
    "max_num_seqs": 16,  # Higher batch size for prefill efficiency
    "disable_log_stats": False,
    "enable_prefix_caching": False,  # Disable for baseline clarity
}
```

**Decode Instance (GPUs 1-3):**
```python
vllm_decode_config = {
    "model": "meta-llama/Llama-2-13b-hf",
    "tensor_parallel_size": 1,  # Each GPU is independent
    "pipeline_parallel_size": 3,  # 3-way pipeline across GPUs
    "gpu_memory_utilization": 0.90,  # Higher utilization for KV cache
    "max_num_seqs": 8,  # Per-GPU, total 24 concurrent sequences
    "disable_log_stats": False,
}
```

**Justification for Model Choice:**
- **Llama-2-13B**: Fits comfortably on a single H100 (40GB/80GB), leaving headroom for KV cache. Provides realistic inference latency (20-40ms per token) where stragglers are observable.
- **Alternative (Llama-2-70B with TP=2)**: Would require tensor parallelism across 2 GPUs per worker, reducing decode worker count to 1-2. Rejected for baseline due to reduced migration target space.

### 2.2 Request Routing and Scheduling

**Decision: Centralized orchestrator with round-robin + capacity-aware scheduling**

**Architecture:**
```
Client → Orchestrator (CPU host process) → Prefill GPU 0
                ↓
           Decode GPUs 1-3 (sticky assignment)
```

**Orchestrator Responsibilities:**
1. Receives incoming requests
2. Routes to prefill instance (GPU 0)
3. Once prefill completes, assigns request to one of GPUs 1-3 using:
   - **Initial assignment**: Round-robin with capacity check (reject if all GPUs at max_num_seqs)
   - **Sticky routing**: Request stays on assigned GPU until completion (baseline behavior)
4. Collects per-request metrics (TTFT, TPOT, E2E latency)

**Justification:**
- **Baseline must show "no migration" behavior**: This establishes the ground truth for straggler-induced tail latency.
- **Round-robin simplicity**: Avoids premature optimization; any load imbalance will surface as stragglers, which is exactly what we want to measure.
- **Capacity awareness**: Prevents overload crashes while still allowing queuing to create realistic load conditions.

**Alternative Considered (Least-loaded scheduling):** Rejected for baseline because it actively mitigates stragglers, obscuring the problem we're trying to solve.

---

## 3. Workload Design for Straggler Induction

### 3.1 Request Generation

**Objective**: Create realistic workloads that naturally induce stragglers due to:
1. **Variability in sequence length** (short vs. long decodes)
2. **Bursty arrival patterns** (creates load imbalance)
3. **Memory pressure** (triggers KV cache eviction/reallocation)

**Workload Characteristics:**

**Trace-based or Synthetic:**
- **Decision**: Use synthetic workload with configurable distributions
- **Justification**: Provides reproducibility and control over straggler-inducing factors

**Request Distribution:**
```python
workload_config = {
    "arrival_pattern": "poisson",  # Models real-world burstiness
    "rate_requests_per_second": [5, 10, 15, 20],  # Sweep load
    
    "prompt_length_distribution": {
        "type": "bimodal",
        "short_mode": {"mean": 512, "std": 128},  # Quick prefills
        "long_mode": {"mean": 2048, "std": 256},  # Expensive prefills
        "mix_ratio": 0.7,  # 70% short, 30% long
    },
    
    "output_length_distribution": {
        "type": "zipf",  # Heavy-tailed: few long sequences, many short
        "alpha": 1.2,
        "min": 16,
        "max": 1024,
    },
    
    "duration_seconds": 300,  # 5-minute runs
}
```

**Justification:**
- **Poisson arrivals**: Captures real-world burstiness where multiple requests can arrive simultaneously, creating transient overload on one GPU.
- **Bimodal prompt lengths**: Short prompts finish prefill quickly, while long prompts delay decode start, creating temporal load imbalance.
- **Zipf output lengths**: Mirrors real LLM workloads (e.g., chatbots have short responses, document generation has long responses). Long sequences occupy GPU resources for extended periods, making them prime straggler candidates.
- **Rate sweep**: Tests system under low, medium, and high load to identify regime where stragglers emerge.

### 3.2 Straggler Induction Mechanisms

**Natural Stragglers:**
1. **Load imbalance from round-robin**: Random clustering of long sequences on one GPU
2. **Memory pressure**: GPU with many concurrent long sequences may hit KV cache capacity, triggering swapping
3. **Attention computation variance**: Longer sequences have higher attention cost (O(n²) or O(n) with optimizations)

**Synthetic Stragglers (for controlled experiments):**
- **Artificial slowdown injection**: Periodically inject `torch.cuda.synchronize()` + `time.sleep(5ms)` on one GPU to simulate kernel launch failures, CUDA context issues, or thermal throttling
- **Decision**: Implement as optional flag for reproducibility
- **Justification**: Real-world stragglers are stochastic; synthetic injection provides deterministic test cases

---

## 4. Baseline Metrics Collection

### 4.1 Per-Request Metrics

**Primary Metrics:**
- **TTFT (Time to First Token)**: Time from request arrival to first generated token
  - Includes: queuing delay + prefill time + assignment overhead
- **TPOT (Time Per Output Token)**: Per-token decode latency
  - Measure per token, aggregate as mean/P50/P95/P99 per request
- **E2E Latency**: Total request completion time
- **Goodput**: Successfully completed tokens per second

**Straggler Indicators:**
- **TPOT variance over time**: Sudden drops in token rate signal stragglers
- **Request age percentile**: Requests in P95+ age are straggler candidates
- **Per-GPU queue depth**: Imbalanced queues indicate stragglers

**Implementation:**
```python
class RequestMetrics:
    request_id: str
    arrival_time: float
    prefill_start: float
    prefill_end: float
    assigned_gpu: int
    first_token_time: float
    token_timestamps: List[float]  # Per-token generation times
    completion_time: float
    output_length: int
    
    @property
    def ttft(self) -> float:
        return self.first_token_time - self.arrival_time
    
    @property
    def tpot_sequence(self) -> List[float]:
        return np.diff(self.token_timestamps)
    
    @property
    def tpot_mean(self) -> float:
        return np.mean(self.tpot_sequence)
```

**Justification:**
- **Granular timestamps**: Enables post-hoc analysis of when stragglers occur within a request's lifetime
- **Per-GPU attribution**: Critical for identifying which GPU is the straggler source
- **Token-level resolution**: TPOT variance is the primary signal for risk-based migration

### 4.2 System-Level Metrics

**GPU Utilization:**
- **SM Utilization**: `nvidia-smi dmon -s u` (every 100ms)
- **Memory Usage**: Active KV cache size per GPU
- **PCIe/NVLink Traffic**: `nvidia-smi nvlink` (for future migration measurement)

**vLLM Internal Metrics:**
- **Batch size per iteration**: Number of sequences decoded together
- **KV cache hit rate**: Prefix caching hits (disabled in baseline)
- **Scheduling overhead**: Time spent in scheduler per iteration

**Justification:**
- **Correlation analysis**: Links request-level stragglers to system-level resource contention
- **Capacity planning**: Informs when GPUs are near saturation (prime migration conditions)

---

## 5. Baseline Experiment Protocol

### 5.1 Experiment Matrix

**Variables to Sweep:**
1. **Request rate**: [5, 10, 15, 20] req/s
2. **Workload type**: [uniform, bimodal, heavy-tailed]
3. **Model size**: [Llama-2-13B, optionally Llama-2-7B for higher throughput]

**Fixed Parameters (Baseline):**
- No migration (sticky GPU assignment)
- No hedging/shadow decode
- No speculative decoding

**Runs per Configuration:**
- **3 independent runs** with different random seeds
- **Duration**: 5 minutes per run (sufficient for steady-state)

**Success Criteria:**
- Observe P99 TPOT > 2× P50 TPOT (indicates tail latency problem)
- Identify at least 10% of requests as "stragglers" (defined as TPOT variance > 50%)

### 5.2 Data Collection

**Log Structure:**
```json
{
  "experiment_id": "baseline_13b_rate10_run1",
  "timestamp": "2025-10-28T10:00:00Z",
  "config": {...},
  "requests": [
    {
      "request_id": "req_001",
      "metrics": {...}
    }
  ],
  "system_stats": {
    "gpu_0": [...],
    "gpu_1": [...],
    ...
  }
}
```

**Storage:**
- **Format**: JSON Lines (newline-delimited JSON) for streaming writes
- **Location**: `results/baseline/{experiment_id}/`
- **Size estimate**: ~10KB per request × 3000 requests = 30MB per run

**Justification:**
- **JSON Lines**: Fault-tolerant (partial writes don't corrupt file), easy to parse incrementally
- **Structured logs**: Enables automated analysis pipeline

---

## 6. Baseline Implementation Roadmap

### Phase 1: Infrastructure Setup (Week 1)

1. **vLLM Installation & Verification**
   - Install vLLM with disaggregation support
   - Verify NVLink topology with `nvidia-smi topo -m`
   - Test basic prefill-decode split with toy model

2. **Orchestrator Skeleton**
   - Implement request router (round-robin + capacity check)
   - Set up metrics collection hooks
   - Integrate with vLLM's async API

3. **Workload Generator**
   - Implement Poisson arrival process
   - Implement bimodal/Zipf distributions for prompt/output lengths
   - Add replay capability for reproducibility

### Phase 2: Baseline Experiments (Week 2)

1. **Sanity Checks**
   - Run low-load experiments (5 req/s) to verify correctness
   - Check GPU utilization is balanced initially
   - Validate metrics collection (no missing timestamps)

2. **Straggler Induction**
   - Increase load to 15-20 req/s
   - Observe tail latency growth
   - Identify root causes (long sequences, memory pressure, etc.)

3. **Data Analysis**
   - Compute P50/P95/P99 latencies
   - Plot TPOT over time per GPU
   - Generate straggler heatmaps (request ID × GPU × time)

### Phase 3: Baseline Report (Week 3)

1. **Characterization**
   - Quantify straggler frequency and severity
   - Establish baseline goodput and tail latency
   - Document failure modes (e.g., OOM under high load)

2. **Design Validation**
   - Confirm baseline reproduces known PD disaggregation issues
   - Identify optimal migration trigger thresholds (for future work)

---

## 7. Key Design Decisions Summary

| Decision | Choice | Justification |
|----------|--------|---------------|
| **GPU Split** | 3 Decode + 1 Prefill | Reflects decode-heavy workload, provides migration target diversity |
| **vLLM Mode** | Disaggregated (separate instances) | Enables KV cache transfer, mirrors production setups |
| **Scheduling** | Round-robin (no migration) | Baseline must show "no rescue" behavior to measure improvement |
| **Workload** | Synthetic (Poisson + bimodal/Zipf) | Reproducible, controllable straggler induction |
| **Model** | Llama-2-13B | Fits single GPU, realistic latency, sufficient for observation |
| **Metrics** | Per-token timestamps + system stats | Granular enough to detect mid-flight stragglers |
| **NVLink Usage** | Peer-to-peer memory copy | Leverages hardware for fast KV migration (future work) |

---

## 8. Success Criteria for Baseline

The baseline is successful if it:

1. **Demonstrates the problem**: P99 latency is ≥2× P50 latency under moderate load (15 req/s)
2. **Identifies stragglers**: At least 10-20% of requests show mid-flight TPOT degradation (>50% variance)
3. **Stable measurement**: Metrics collection overhead <5% (no observer effect)
4. **Reproducible**: Independent runs with same config show consistent trends (within 10% variance)
5. **Provides migration opportunity**: At any given time, ≥1 decode GPU has <80% utilization (migration target available)

---

## 9. Future Work: Migration System Design

*This section outlines how the baseline will be extended (not implemented yet):*

### 9.1 Risk Score Computation

**Inputs:**
- Rolling window TPOT (last 10 tokens)
- Request age percentile (compared to cohort)
- Target GPU "freeness" (inverse of utilization)

**Risk Function:**
```python
risk_score = (
    w1 × tpot_degradation_ratio +  # Current TPOT / baseline TPOT
    w2 × age_percentile +           # P90 → 0.9, P99 → 0.99
    w3 × neighbor_context_jump      # Sudden attention cost spike
)
```

**Threshold:** Migrate if `risk_score > 0.7` and target GPU has `freeness > 0.3`

### 9.2 KV Cache Migration Protocol

**Steps:**
1. **Trigger**: Orchestrator detects high risk score
2. **Target selection**: Choose GPU with highest freeness
3. **KV transfer**: 
   - Stream sealed pages via NVLink (asynchronous)
   - Pause decode, transfer final open page (synchronous, <5ms)
4. **Handoff**: Update page table, resume decode on target GPU
5. **Metrics**: Record migration overhead (transfer time, pause duration)

**Expected Benefit:** Reduce P99 latency by 30-50% compared to baseline (hypothesis to test)

---

## 10. Appendix: Alternative Designs Considered

### A. 2 Prefill + 2 Decode Split
**Rejected**: Over-provisions prefill capacity, reduces decode worker diversity.

### B. Tensor Parallelism for Larger Models
**Rejected for baseline**: Reduces independent GPU count, limiting migration targets. Consider for future large-scale experiments.

### C. Hedging (Shadow Decode)
**Rejected for baseline**: Doubles compute cost. Compare as separate experiment, not baseline.

### D. Dynamic Batching (vLLM's Continuous Batching)
**Included**: vLLM's default scheduler uses continuous batching, which is standard. No modification needed for baseline.

---

## Contact & Collaboration

- **Person A (Orchestrator & Metrics)**: Implement orchestrator, detector, and metrics collection
- **Person B (Checkpoint & Workload)**: Implement KV manager, shadow launcher, and workload generator

**Critical Dependencies:**
- Both teams need agreed-upon metrics format (see Section 4.1)
- Orchestrator must expose hooks for risk score computation (Person A → Person B interface)
- KV manager must support page-level serialization (Person B → migration protocol)

---

**Document Version**: 1.0  
**Last Updated**: 2025-10-28  
**Status**: Design Review → Ready for Implementation
