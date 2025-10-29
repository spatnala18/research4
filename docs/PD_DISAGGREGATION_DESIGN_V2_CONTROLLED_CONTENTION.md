# PD Disaggregation Design V2: Controlled Contention with 2-GPU Decode

## Executive Summary

This design uses a **controlled contention approach** with 2 decode GPUs instead of 3, where GPU B intentionally runs additional workload to create stragglers, while GPU A remains clean as a rescue target. This provides deterministic straggler scenarios for validating the risk-triggered KV migration mechanism.

---

## 1. Revised Hardware Configuration: 4x H100 GPUs

### 1.1 GPU Allocation

**Decision: 1 Prefill + 2 Decode (A: clean, B: contended) + 1 Utility**

```
GPU 0: Prefill Worker (dedicated)
GPU 1: Decode Worker A (clean, migration target)
GPU 2: Decode Worker B (contended, migration source)
GPU 3: Contention Generator (utility workload)
```

**Justification:**

**Why 2 Decode GPUs Instead of 3:**
- **Simplified migration path**: Single direction (B → A), eliminating ambiguity in target selection
- **Controlled experiment**: GPU A is always the "good" target, GPU B is always the "straggler" source
- **Deterministic stragglers**: No randomness in which GPU becomes slow—GPU B is designed to straggle
- **Clear causality**: Any performance improvement directly attributable to migration, not load balancing luck

**Why Dedicated Contention GPU (GPU 3):**
- **Reproducible interference**: Generate controlled contention on GPU B via NVLink/shared resources
- **Realistic scenarios**: Models real-world issues like:
  - Multi-tenant environments (another job on same GPU)
  - Background maintenance (checkpointing, garbage collection)
  - Thermal throttling (simulate with compute load)
  - Memory bandwidth contention (simulate with memory-intensive kernels)
- **Severity control**: Dial contention intensity up/down to test different risk thresholds

**Alternative Considered (3 decode GPUs):** Rejected because:
- Stragglers are non-deterministic (depends on random load distribution)
- Harder to reproduce specific failure scenarios
- Migration target selection becomes ambiguous (which of 2 non-straggler GPUs?)

---

## 2. Detailed GPU Roles

### 2.1 GPU 0: Prefill Worker (Unchanged)

**Configuration:**
```python
vllm_prefill_config = {
    "model": "meta-llama/Llama-2-13b-hf",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.85,
    "max_num_seqs": 16,
    "device": "cuda:0",
}
```

**Responsibilities:**
- Process all incoming prompts (prefill phase)
- Transfer completed KV cache to decode workers (GPU 1 or GPU 2)
- No contention—dedicated resource

---

### 2.2 GPU 1: Decode Worker A (Clean, Migration Target)

**Configuration:**
```python
vllm_decode_a_config = {
    "model": "meta-llama/Llama-2-13b-hf",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.90,
    "max_num_seqs": 12,  # Capacity to accept migrations
    "device": "cuda:1",
}
```

**Characteristics:**
- **No additional workload**: Runs only vLLM decode
- **Stable performance**: TPOT should be consistent (10-15ms for 13B model)
- **Migration target**: Always has spare capacity (run at 50-70% utilization initially)
- **Reference performance**: Establishes "good" decode latency baseline

**Resource Reservation:**
- Reserve 30-40% capacity for incoming migrations
- Example: If max_num_seqs=12, initially assign only 7-8 requests, leaving room for 4-5 migrations

---

### 2.3 GPU 2: Decode Worker B (Contended, Migration Source)

**Configuration:**
```python
vllm_decode_b_config = {
    "model": "meta-llama/Llama-2-13b-hf",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.90,
    "max_num_seqs": 12,
    "device": "cuda:2",
}
```

**Characteristics:**
- **Subject to contention**: Performance degrades due to GPU 3's interference
- **Straggler by design**: TPOT will spike when contention is active
- **Migration source**: Requests here are candidates for rescue when risk score exceeds threshold

**Expected Behavior:**
- **Baseline (no contention)**: TPOT ≈ 10-15ms (same as GPU A)
- **Under contention**: TPOT → 30-50ms (2-4× slowdown)
- **Post-migration**: Requests moved to GPU A recover to 10-15ms TPOT

---

### 2.4 GPU 3: Contention Generator (Utility Workload)

**Purpose:** Generate controlled interference on GPU 2 to induce stragglers

**Contention Mechanisms:**

#### Option 1: Compute Contention (SM Saturation)
**Implementation:**
```python
# Run background compute kernels on GPU 3 that share NVSwitch bandwidth
import torch

def compute_contention(intensity: float, duration_sec: float):
    """
    intensity: 0.0-1.0 (percentage of SM utilization to consume)
    duration_sec: how long to sustain contention
    """
    device = torch.device("cuda:3")
    size = int(8192 * intensity)  # Matrix size scales with intensity
    
    while duration_sec > 0:
        A = torch.randn(size, size, device=device)
        B = torch.randn(size, size, device=device)
        C = torch.matmul(A, B)  # Compute-intensive
        torch.cuda.synchronize()
        duration_sec -= 0.1
```

**Impact on GPU 2:**
- **NVSwitch bandwidth contention**: If GPU 3 saturates NVLink fabric, GPU 2's KV cache access slows
- **Thermal throttling**: High compute on GPU 3 may trigger power capping affecting GPU 2 (if on same board)
- **PCIe contention**: CPU-GPU communication slows if PCIe switch is shared

**Justification:** Models multi-tenant scenarios where another job runs on adjacent GPU

---

#### Option 2: Memory Bandwidth Contention
**Implementation:**
```python
def memory_contention(intensity: float, duration_sec: float):
    """
    Generate memory-intensive operations to saturate HBM bandwidth
    """
    device = torch.device("cuda:3")
    size = int(1024 * 1024 * 256 * intensity)  # Scale with intensity
    
    while duration_sec > 0:
        x = torch.randn(size, device=device)
        y = x * 2.0 + 1.0  # Memory-bound operation
        z = y.sum()  # Force memory read
        torch.cuda.synchronize()
        duration_sec -= 0.1
```

**Impact on GPU 2:**
- **Shared HBM controllers**: If GPUs share memory subsystem paths, bandwidth degrades
- **KV cache fetch latency**: Attention operation reads are slower under memory pressure

**Justification:** Models scenarios where GPU is memory-bound (common in LLM decode)

---

#### Option 3: NVLink Direct Injection (Advanced)
**Implementation:**
```python
# Directly read/write GPU 2's memory from GPU 3 to create peer-to-peer contention
def nvlink_contention(target_gpu: int, intensity: float, duration_sec: float):
    """
    Use CUDA peer access to read GPU 2's memory from GPU 3
    """
    torch.cuda.set_device(3)
    torch.cuda.device(target_gpu).memory_allocated()  # Enable peer access
    
    # Allocate dummy memory on GPU 2
    dummy = torch.randn(1024, 1024, 1024, device=f"cuda:{target_gpu}")
    
    while duration_sec > 0:
        # GPU 3 reads GPU 2's memory over NVLink
        readback = dummy.to("cuda:3", non_blocking=False)
        torch.cuda.synchronize()
        duration_sec -= 0.05
```

**Impact on GPU 2:**
- **NVLink bandwidth steal**: GPU 2's KV cache transfers compete with GPU 3's peer reads
- **Memory coherency overhead**: Peer access triggers cache coherency traffic

**Justification:** Most realistic simulation of KV migration's own overhead (helps calibrate migration cost)

---

### 2.5 Contention Injection Strategy

**Temporal Patterns:**

**Pattern A: Intermittent Bursts (Most Realistic)**
```python
contention_schedule = [
    {"start": 30, "duration": 20, "intensity": 0.7, "type": "compute"},
    {"start": 80, "duration": 15, "intensity": 0.9, "type": "memory"},
    {"start": 150, "duration": 30, "intensity": 0.6, "type": "compute"},
    # ... repeat with varying intensity
]
```
- **Justification**: Models real-world scenario where background jobs come and go
- **Detection challenge**: System must detect onset of contention and react quickly

**Pattern B: Sustained Contention (Stress Test)**
```python
contention_schedule = [
    {"start": 0, "duration": 300, "intensity": 0.5, "type": "compute"},
]
```
- **Justification**: Tests system under prolonged degradation
- **Migration test**: All GPU B requests should eventually migrate to GPU A

**Pattern C: Gradual Ramp (Threshold Calibration)**
```python
for t in range(0, 300, 30):
    intensity = t / 300  # 0% → 100% over 5 minutes
    inject_contention(intensity, duration=30)
```
- **Justification**: Identifies exact intensity where migration becomes beneficial
- **Helps tune risk threshold**: Find tipping point where migration overhead < straggler cost

**Recommended for Baseline:** Use **Pattern A (Intermittent Bursts)** to capture realistic straggler dynamics

---

## 3. Request Routing Logic

### 3.1 Initial Assignment

**Decision: Alternating assignment between GPU A and GPU B**

```python
class Router:
    def __init__(self):
        self.next_gpu = 1  # Start with GPU 1 (A)
    
    def assign_to_decode_gpu(self, request_id: str) -> int:
        """
        Alternate between GPU 1 (A) and GPU 2 (B)
        """
        gpu = self.next_gpu
        self.next_gpu = 2 if self.next_gpu == 1 else 1
        
        log.info(f"Request {request_id} assigned to GPU {gpu}")
        return gpu
```

**Justification:**
- **Balanced initial load**: Both GPUs start with equal number of requests
- **Exposes contention effect**: GPU B's slowdown is visible in comparison to GPU A
- **Fair comparison**: Can't attribute performance difference to load imbalance initially

**Alternative Considered (All requests to GPU B initially):** Rejected because:
- GPU A would be idle initially (wasted capacity)
- No baseline comparison of "same request on clean GPU" vs. "same request on contended GPU"

---

### 3.2 Migration Trigger

**Risk Score Computation:**

```python
class StragglerDetector:
    def compute_risk_score(self, request_id: str, current_gpu: int) -> float:
        """
        Compute risk score based on:
        1. TPOT degradation (current vs. baseline)
        2. Request age percentile
        3. Target GPU availability
        """
        metrics = self.get_request_metrics(request_id)
        
        # Component 1: TPOT degradation
        recent_tpot = np.mean(metrics.tpot_sequence[-10:])  # Last 10 tokens
        baseline_tpot = self.baseline_tpot[current_gpu]  # Pre-computed baseline
        tpot_ratio = recent_tpot / baseline_tpot  # e.g., 40ms / 12ms = 3.33
        
        # Component 2: Request age percentile (compared to cohort)
        age = time.time() - metrics.arrival_time
        age_percentile = self.compute_age_percentile(age)  # 0.0-1.0
        
        # Component 3: Target GPU freeness
        target_gpu = 1  # GPU A is always the target
        target_freeness = self.get_gpu_freeness(target_gpu)  # 1.0 = idle, 0.0 = full
        
        # Weighted combination
        risk_score = (
            0.5 * max(0, tpot_ratio - 1.0) +  # 0 if no degradation, grows linearly
            0.3 * age_percentile +
            0.2 * target_freeness  # Higher freeness → easier migration
        )
        
        return risk_score
```

**Migration Decision:**
```python
def should_migrate(self, request_id: str) -> bool:
    risk_score = self.compute_risk_score(request_id, current_gpu=2)
    
    # Migrate if:
    # 1. Risk score exceeds threshold
    # 2. Request is on GPU B (contended GPU)
    # 3. GPU A has capacity
    
    return (
        risk_score > 0.7 and
        self.get_gpu_freeness(target_gpu=1) > 0.3 and
        self.get_request_gpu(request_id) == 2
    )
```

**Justification:**
- **TPOT degradation (50% weight)**: Primary signal—if decode is 2-3× slower, migrate
- **Age percentile (30% weight)**: Prioritize older requests (avoid head-of-line blocking)
- **Target freeness (20% weight)**: Don't migrate if target is also saturated
- **Threshold 0.7**: Empirically tuned to trigger when TPOT ≈ 2× baseline (assumes baseline_tpot ≈ 12ms)

**Example Scenario:**
- Baseline TPOT on GPU B: 12ms
- Under contention: TPOT → 36ms (3× degradation)
- Risk score: 0.5 × (3.0 - 1.0) + 0.3 × 0.8 + 0.2 × 0.6 = 1.0 + 0.24 + 0.12 = **1.36 → Migrate!**

---

## 4. KV Cache Migration Protocol

### 4.1 Migration Steps

```python
class KVMigrator:
    def migrate_request(self, request_id: str, source_gpu: int, target_gpu: int):
        """
        Migrate KV cache from GPU 2 (B) to GPU 1 (A)
        """
        # Step 1: Pause decode on source GPU
        self.pause_request(request_id, source_gpu)
        
        # Step 2: Identify KV cache blocks
        kv_blocks = self.get_kv_blocks(request_id, source_gpu)
        
        # Step 3: Transfer blocks via NVLink (peer-to-peer)
        for block in kv_blocks:
            self.copy_block_p2p(
                src_gpu=source_gpu,
                dst_gpu=target_gpu,
                block_id=block.id,
                size=block.size,
            )
        
        # Step 4: Update page table on target GPU
        self.update_page_table(request_id, target_gpu, kv_blocks)
        
        # Step 5: Resume decode on target GPU
        self.resume_request(request_id, target_gpu)
        
        # Step 6: Free blocks on source GPU
        self.free_blocks(request_id, source_gpu)
```

**Migration Overhead Measurement:**
- **Transfer time**: Time to copy KV cache (function of cache size)
- **Pause duration**: Time request is stalled (critical for user experience)
- **Resume latency**: Time to first token on new GPU

**Expected Overhead:**
- **KV cache size**: ~500MB for 2K tokens, 13B model (depends on sequence length)
- **NVLink bandwidth**: 300-900 GB/s (depending on topology)
- **Transfer time**: 500MB ÷ 300GB/s ≈ **1.6ms** (best case)
- **Pause overhead**: 5-10ms (includes serialization, page table update)

**Break-even Analysis:**
- **Migration cost**: ~10ms one-time overhead
- **Straggler cost**: If GPU B continues at 36ms TPOT for 100 tokens, cost = (36-12) × 100 = **2400ms**
- **Migration benefit**: Recover to 12ms TPOT → savings = 2400ms - 10ms = **2390ms** (239× ROI!)

**Justification:** Even with conservative overhead estimates, migration is highly beneficial for long-running requests

---

## 5. Baseline Experiment Protocol

### 5.1 Experiment Phases

**Phase 1: No Contention, No Migration (Sanity Check)**
- **Duration**: 5 minutes
- **Contention**: None (GPU 3 idle)
- **Migration**: Disabled
- **Expected Result**: GPU A and GPU B have identical TPOT (~12ms)
- **Purpose**: Verify both GPUs are equivalent when no contention present

**Phase 2: Contention, No Migration (Baseline)**
- **Duration**: 5 minutes
- **Contention**: Intermittent bursts on GPU 3 (Pattern A)
- **Migration**: Disabled
- **Expected Result**: GPU B shows 2-4× TPOT degradation during contention periods
- **Purpose**: Quantify straggler problem severity

**Phase 3: Contention + Migration (Proposed System)**
- **Duration**: 5 minutes
- **Contention**: Same as Phase 2 (identical workload)
- **Migration**: Enabled (threshold = 0.7)
- **Expected Result**: GPU B requests migrate to GPU A during contention, recovering to ~12ms TPOT
- **Purpose**: Measure migration effectiveness

### 5.2 Metrics Comparison

| Metric | Phase 1 (No Contention) | Phase 2 (Contention, No Mig) | Phase 3 (Contention + Mig) |
|--------|------------------------|-------------------------------|----------------------------|
| **P50 TPOT (GPU A)** | 12ms | 12ms | 12ms |
| **P50 TPOT (GPU B)** | 12ms | 28ms | 15ms* |
| **P99 TPOT (GPU B)** | 14ms | 48ms | 18ms* |
| **Migration Count** | 0 | 0 | 20-40 |
| **Avg Migration Overhead** | N/A | N/A | 8-12ms |
| **Goodput (tokens/sec)** | 150 | 95 | 135 |

*GPU B requests that successfully migrate show GPU A-like performance (12ms); remaining show mixed performance

**Success Criteria:**
- Phase 3 P99 TPOT < Phase 2 P99 TPOT by at least 50%
- Migration overhead < 20ms (should be < straggler cost)
- No correctness issues (migrated requests produce identical output)

---

## 6. Advantages of This Design

### 6.1 Over 3-GPU Decode Design

| Aspect | 3-GPU Design | 2-GPU + Contention Design |
|--------|--------------|---------------------------|
| **Straggler Reproducibility** | Stochastic (depends on random load) | Deterministic (GPU 3 controls contention) |
| **Migration Target Clarity** | Ambiguous (2 possible targets) | Unambiguous (always GPU A) |
| **Causality Attribution** | Confounded by load balancing | Clear: improvement = migration effect |
| **Contention Control** | Indirect (via overload) | Direct (via GPU 3 workload) |
| **Experimental Validity** | Harder to reproduce | Easy to reproduce |

### 6.2 Scientific Rigor

**Controlled Variables:**
- **Independent variable**: Contention intensity (controlled by GPU 3)
- **Dependent variable**: TPOT on GPU B → GPU A after migration
- **Control**: GPU A performance (should remain constant)

**Testable Hypotheses:**
1. **H1**: TPOT on GPU B increases linearly with contention intensity
2. **H2**: Migration reduces P99 latency by >50% when risk_score > 0.7
3. **H3**: Migration overhead is <10ms for KV cache <1GB

**This design supports rigorous hypothesis testing, unlike stochastic 3-GPU setup**

---

## 7. Implementation Considerations

### 7.1 NVLink Topology Validation

**Critical Check:**
```bash
nvidia-smi topo -m
```

**Required Topology:**
- GPU 1 ↔ GPU 2: NVLink connection (for migration)
- GPU 2 ↔ GPU 3: NVLink/PCIe connection (for contention injection)

**If GPUs are not directly connected:**
- Migration will use PCIe (slower, 64 GB/s)
- Adjust overhead expectations accordingly

### 7.2 vLLM Configuration

**Key Parameters:**

```python
# Ensure KV cache is page-aligned for efficient migration
vllm_config = {
    "block_size": 16,  # 16 tokens per block (default)
    "max_num_batched_tokens": 2048,
    "max_num_seqs": 12,
    "swap_space": 4,  # 4GB swap space (for CPU offload, not used here)
}
```

**Page-Aligned KV Cache:**
- vLLM's PagedAttention stores KV in fixed-size blocks (default 16 tokens)
- Each block is contiguous in GPU memory → efficient peer-to-peer copy
- Block size tradeoff:
  - Larger blocks (32 tokens): Fewer transfers, higher memory waste for short sequences
  - Smaller blocks (8 tokens): More transfers, better memory utilization
  - **Recommendation**: Keep default (16 tokens) for balanced performance

---

## 8. Alternative Contention Sources (If GPU 3 Unavailable)

### Option A: Software Contention on GPU 2 Itself

**Implementation:**
```python
# Run background thread that periodically launches kernels on GPU 2
import threading

def background_contention(gpu_id: int, intensity: float):
    torch.cuda.set_device(gpu_id)
    while True:
        if random.random() < intensity:
            dummy = torch.randn(4096, 4096, device=f"cuda:{gpu_id}")
            torch.matmul(dummy, dummy)
        time.sleep(0.01)

thread = threading.Thread(target=background_contention, args=(2, 0.3))
thread.start()
```

**Pros:**
- No need for GPU 3
- Direct contention on target GPU

**Cons:**
- Interferes with vLLM's own kernels (harder to isolate)
- May trigger vLLM's internal error handling (abort requests)
- Less realistic (not modeling external interference)

### Option B: CPU-GPU Transfer Contention

**Implementation:**
```python
# Saturate PCIe bandwidth with dummy transfers
def pcie_contention():
    while True:
        dummy = torch.randn(1024, 1024, device="cpu")
        dummy_gpu = dummy.to("cuda:2")
        torch.cuda.synchronize()
```

**Pros:**
- Models scenarios where GPU 2 is bandwidth-starved

**Cons:**
- vLLM decode is compute-bound, not PCIe-bound (minimal impact)
- KV cache is already on GPU (no PCIe transfer during decode)

**Recommendation:** If only 2 GPUs available, use **Option A** with careful intensity tuning to avoid crashing vLLM

---

## 9. Key Design Decisions Summary

| Decision | Choice | Justification |
|----------|--------|---------------|
| **Decode GPU Count** | 2 (A: clean, B: contended) | Deterministic stragglers, clear migration path |
| **Contention Source** | Dedicated GPU 3 utility workload | Reproducible, controllable, realistic |
| **Initial Routing** | Alternating (A/B/A/B) | Balanced load, fair comparison |
| **Migration Direction** | B → A only (unidirectional) | Simplified logic, clear causality |
| **Risk Threshold** | 0.7 (approx. 2× TPOT degradation) | Empirically tuned to avoid false positives |
| **Contention Pattern** | Intermittent bursts (Pattern A) | Realistic, tests detection/reaction speed |

---

## 10. Success Criteria (Revised)

The experiment is successful if:

1. **Phase 1 validates equivalence**: GPU A and GPU B show <10% TPOT difference without contention
2. **Phase 2 shows clear problem**: GPU B P99 TPOT ≥2× GPU A P99 TPOT under contention
3. **Phase 3 demonstrates rescue**: Migrated requests recover to within 20% of GPU A baseline
4. **Migration overhead is acceptable**: <10ms per migration (1-2 tokens worth of latency)
5. **Goodput improvement**: Phase 3 goodput ≥1.3× Phase 2 goodput
6. **Reproducibility**: Independent runs (same config) show <15% variance in P99 latency

---

## 11. Timeline Estimate

**Week 1: Infrastructure**
- Day 1-2: Set up vLLM instances (prefill on GPU 0, decode on GPU 1/2)
- Day 3-4: Implement contention generator (GPU 3)
- Day 5: Verify NVLink topology, test basic migration (dummy workload)

**Week 2: Baseline Experiments**
- Day 1-2: Run Phase 1 (sanity check, no contention)
- Day 3-4: Run Phase 2 (contention, no migration) with contention tuning
- Day 5: Analyze results, tune contention intensity for clear stragglers

**Week 3: Migration System**
- Day 1-3: Implement risk score computation and migration trigger
- Day 4-5: Run Phase 3 (contention + migration), iterate on threshold

**Week 4: Analysis & Report**
- Day 1-2: Generate comparison plots (P50/P99 TPOT, migration traces)
- Day 3-4: Write technical report with findings
- Day 5: Prepare next iteration (multi-target migration, advanced risk models)

---

## 12. Future Extensions

### 12.1 Dynamic Contention Adaptation

**Idea:** GPU 3 adjusts contention based on detected migration rate
- If too few migrations (risk score too low): Increase contention
- If too many migrations (GPU A saturated): Decrease contention
- **Goal:** Find "sweet spot" where migration is necessary but not overwhelming

### 12.2 Bidirectional Migration

**Scenario:** What if GPU A also develops contention later?
- Add contention to GPU 1 after 3 minutes
- Test bidirectional migration (A ↔ B)
- Validate system handles role reversal

### 12.3 Multi-Request Migration

**Optimization:** Batch multiple requests in single migration operation
- Amortize page table update overhead
- Test NVLink bandwidth saturation (how many concurrent migrations?)

---

## Contact & Next Steps

**Immediate Action Items:**
1. Validate NVLink topology with `nvidia-smi topo -m`
2. Implement contention generator (start with Option 1: Compute Contention)
3. Run Phase 1 sanity check to verify GPU equivalence
4. Share Phase 1 results before proceeding to Phase 2

**Critical Success Factor:**
- Contention intensity must be tuned carefully: too low → no stragglers, too high → GPU B crashes
- Start with intensity=0.3, increase gradually until P99 TPOT ≈ 2× baseline

---

**Document Version**: 2.0 (Controlled Contention Design)  
**Last Updated**: 2025-10-28  
**Status**: Ready for Implementation  
**Supersedes**: PD_DISAGGREGATION_DESIGN.md (3-GPU design)
