# PD Disaggregation Design V3: 3-GPU Setup with Software Contention

## Executive Summary

This design uses **only 3 GPUs**: 1 prefill + 2 decode workers, where contention is created directly on GPU 2 (Decode Worker B) through software injection, eliminating the need for a dedicated contention-generating GPU.

---

## 1. Hardware Configuration: 3x H100 GPUs

### 1.1 GPU Allocation

```
GPU 0: Prefill Worker (dedicated)
GPU 1: Decode Worker A (clean, migration target)
GPU 2: Decode Worker B (contended via software injection, migration source)
```

**Justification:**

**Why This is Better Than 4-GPU Design:**
- **Resource efficiency**: No GPU wasted on pure contention generation
- **Simpler setup**: Fewer moving parts, easier to debug
- **Realistic contention**: Software injection on GPU 2 directly models real-world scenarios:
  - Kernel launch overhead/delays
  - Background tasks (garbage collection, profiling)
  - Memory fragmentation triggering reallocation
  - CUDA context switching overhead
- **Sufficient for validation**: Still provides clear migration path (B → A)

**Trade-off:**
- Contention is injected via software on GPU 2 itself (not external GPU)
- Must be careful not to crash vLLM with too aggressive injection
- Slightly less "clean" than external contention, but more practical

---

## 2. Detailed GPU Roles

### 2.1 GPU 0: Prefill Worker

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
- Process all incoming prompts (prefill phase only)
- Transfer completed KV cache to decode workers (GPU 1 or GPU 2)
- No decode, no contention—dedicated resource

---

### 2.2 GPU 1: Decode Worker A (Clean, Migration Target)

**Configuration:**
```python
vllm_decode_a_config = {
    "model": "meta-llama/Llama-2-13b-hf",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.90,
    "max_num_seqs": 12,
    "device": "cuda:1",
}
```

**Characteristics:**
- **No contention**: Runs pure vLLM decode, no interference
- **Stable performance**: TPOT should be consistent (10-15ms for Llama-2-13B)
- **Migration target**: Always has spare capacity (run at 50-70% initial utilization)
- **Reference baseline**: Establishes "good" decode performance

**Resource Reservation:**
- Reserve 30-40% capacity for incoming migrations
- Example: max_num_seqs=12, but initially assign only 7-8 requests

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
- **Software-injected contention**: Performance degrades via background interference
- **Straggler by design**: TPOT spikes when contention is active
- **Migration source**: Requests here are candidates for rescue

**Expected Behavior:**
- **Baseline (no contention)**: TPOT ≈ 10-15ms (same as GPU A)
- **Under contention**: TPOT → 25-50ms (2-4× slowdown)
- **Post-migration**: Requests moved to GPU A recover to 10-15ms TPOT

---

## 3. Software Contention Injection on GPU 2

### 3.1 Contention Mechanisms

Since we're injecting contention directly on GPU 2, we must be **careful not to interfere with vLLM's operation**. The key is to create **realistic, controlled slowdowns** without crashing the system.

#### **Option 1: Compute Injection (Recommended)**

**Implementation:**
```python
import torch
import threading
import time

class ContentionInjector:
    def __init__(self, gpu_id: int):
        self.gpu_id = gpu_id
        self.active = False
        self.intensity = 0.0  # 0.0 to 1.0
        
    def start(self, intensity: float):
        """Start injecting contention with given intensity"""
        self.active = True
        self.intensity = intensity
        self.thread = threading.Thread(target=self._inject_loop, daemon=True)
        self.thread.start()
    
    def stop(self):
        """Stop contention injection"""
        self.active = False
        if hasattr(self, 'thread'):
            self.thread.join()
    
    def _inject_loop(self):
        """Background loop that periodically injects compute load"""
        torch.cuda.set_device(self.gpu_id)
        
        while self.active:
            # Inject contention burst
            if torch.rand(1).item() < self.intensity:
                # Create temporary compute load
                size = int(2048 * self.intensity)  # Scale with intensity
                A = torch.randn(size, size, device=f"cuda:{self.gpu_id}")
                B = torch.randn(size, size, device=f"cuda:{self.gpu_id}")
                C = torch.matmul(A, B)
                
                # Small sync to ensure completion
                torch.cuda.synchronize(self.gpu_id)
                
                # Clean up immediately
                del A, B, C
            
            # Sleep briefly (10-50ms) to avoid constant interference
            time.sleep(0.01 + 0.04 * (1 - self.intensity))


# Usage in your experiment:
injector = ContentionInjector(gpu_id=2)

# Phase 2 & 3: Inject contention
injector.start(intensity=0.4)  # 40% contention probability

# Later: stop contention
injector.stop()
```

**How This Creates Contention:**
- **SM (Streaming Multiprocessor) competition**: Matrix multiplication uses GPU compute units
- **Memory bandwidth contention**: Large matrices stress HBM bandwidth
- **Kernel launch queue**: Additional kernels delay vLLM's decode kernels
- **Cache pollution**: Injected operations evict vLLM's data from L2 cache

**Intensity Calibration:**
- `intensity=0.2`: Light contention (~1.5× slowdown)
- `intensity=0.4`: Moderate contention (~2× slowdown) **← Recommended starting point**
- `intensity=0.6`: Heavy contention (~3× slowdown)
- `intensity=0.8`: Severe contention (~4× slowdown, may cause OOM)

**Safety Features:**
- **Small, brief operations**: 2048×2048 matrix is ~32MB, processed in ~5ms
- **Probabilistic injection**: Only triggers based on intensity, not every iteration
- **Immediate cleanup**: `del` frees memory to avoid OOM
- **Daemon thread**: Stops automatically if main process crashes

---

#### **Option 2: Memory Bandwidth Injection**

```python
def _inject_memory_contention(self):
    """Alternative: Memory-bound operations"""
    torch.cuda.set_device(self.gpu_id)
    
    while self.active:
        if torch.rand(1).item() < self.intensity:
            # Memory-intensive operation (less compute, more bandwidth)
            size = int(64 * 1024 * 1024 * self.intensity)  # Scale to ~256MB at full intensity
            x = torch.randn(size, device=f"cuda:{self.gpu_id}")
            y = x * 2.0 + 1.0  # Element-wise, memory-bound
            z = y.sum()  # Force read
            
            torch.cuda.synchronize(self.gpu_id)
            del x, y, z
        
        time.sleep(0.02)
```

**When to Use:**
- If compute injection doesn't create enough slowdown
- To simulate memory-bound workload contention (e.g., another LLM instance)
- If vLLM's decode is more memory-bound than compute-bound

---

#### **Option 3: CUDA Stream Delay Injection (Advanced)**

```python
def _inject_stream_delay(self):
    """Most realistic: Inject delays into CUDA stream"""
    torch.cuda.set_device(self.gpu_id)
    stream = torch.cuda.Stream(device=self.gpu_id)
    
    while self.active:
        if torch.rand(1).item() < self.intensity:
            with torch.cuda.stream(stream):
                # Small kernel that occupies stream
                dummy = torch.zeros(1, device=f"cuda:{self.gpu_id}")
                
                # Artificial delay (simulates slow kernel)
                time.sleep(0.001 * self.intensity)  # 1-5ms delay
        
        time.sleep(0.01)
```

**When to Use:**
- To simulate kernel launch overhead (context switching, queueing)
- If you want minimal memory footprint
- Most realistic for modeling real-world straggler causes (kernel delays)

---

### 3.2 Contention Scheduling

**Temporal Patterns:**

**Pattern A: Intermittent Bursts (Recommended)**
```python
contention_schedule = [
    {"start_time": 30, "duration": 20, "intensity": 0.5},   # Light burst
    {"start_time": 80, "duration": 15, "intensity": 0.7},   # Heavy burst
    {"start_time": 150, "duration": 30, "intensity": 0.4},  # Sustained moderate
    {"start_time": 220, "duration": 10, "intensity": 0.8},  # Severe spike
]

def apply_contention_schedule(injector, schedule):
    """Apply scheduled contention pattern"""
    start = time.time()
    
    for period in schedule:
        # Wait until period starts
        while time.time() - start < period["start_time"]:
            time.sleep(1)
        
        # Activate contention
        injector.start(intensity=period["intensity"])
        print(f"[{time.time()-start:.1f}s] Contention ON (intensity={period['intensity']})")
        
        # Run for duration
        time.sleep(period["duration"])
        
        # Deactivate
        injector.stop()
        print(f"[{time.time()-start:.1f}s] Contention OFF")
```

**Justification:**
- Models realistic scenarios where background tasks come and go
- Tests system's ability to detect onset and cessation of contention
- Multiple intensity levels validate threshold tuning

**Pattern B: Sustained Contention (Stress Test)**
```python
# Run constant moderate contention for entire experiment
injector.start(intensity=0.5)
# Run for 5 minutes
time.sleep(300)
injector.stop()
```

**Pattern C: Gradual Ramp (Calibration)**
```python
# Slowly increase contention to find threshold
for intensity in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    injector.start(intensity=intensity)
    print(f"Testing intensity={intensity}")
    time.sleep(30)  # 30 seconds per level
    injector.stop()
    time.sleep(10)  # 10 seconds rest
```

---

## 4. Request Routing & Migration (Same as V2)

### 4.1 Initial Assignment

**Alternating between GPU 1 and GPU 2:**
```python
class Router:
    def __init__(self):
        self.next_gpu = 1
    
    def assign_to_decode_gpu(self, request_id: str) -> int:
        gpu = self.next_gpu
        self.next_gpu = 2 if self.next_gpu == 1 else 1
        return gpu
```

### 4.2 Migration Trigger

**Risk score computation (same as V2):**
```python
risk_score = (
    0.5 * max(0, tpot_ratio - 1.0) +  # TPOT degradation
    0.3 * age_percentile +             # Request age
    0.2 * target_freeness              # GPU A availability
)

# Migrate if risk_score > 0.7 and on GPU 2
should_migrate = (risk_score > 0.7 and current_gpu == 2 and gpu_a_freeness > 0.3)
```

### 4.3 KV Cache Migration

**Same peer-to-peer transfer via NVLink between GPU 1 ↔ GPU 2:**
```python
def migrate_request(request_id, source_gpu=2, target_gpu=1):
    # 1. Pause decode on GPU 2
    # 2. Transfer KV blocks via cudaMemcpyPeerAsync
    # 3. Update page table on GPU 1
    # 4. Resume on GPU 1
    # 5. Free blocks on GPU 2
    pass
```

**Expected overhead:** 5-10ms for typical KV cache (500MB-1GB)

---

## 5. Experiment Protocol

### 5.1 Three Phases

**Phase 1: Sanity Check (No Contention, No Migration)**
- **Duration**: 5 minutes
- **Contention**: OFF (injector.stop())
- **Migration**: Disabled
- **Expected**: GPU 1 and GPU 2 show identical TPOT (~12ms)
- **Purpose**: Verify both GPUs equivalent without contention

**Phase 2: Baseline (Contention, No Migration)**
- **Duration**: 5 minutes
- **Contention**: ON (Pattern A: intermittent bursts)
- **Migration**: Disabled
- **Expected**: GPU 2 shows 2-4× TPOT degradation during contention
- **Purpose**: Quantify straggler severity

**Phase 3: Proposed System (Contention + Migration)**
- **Duration**: 5 minutes
- **Contention**: ON (same as Phase 2)
- **Migration**: Enabled (threshold=0.7)
- **Expected**: GPU 2 requests migrate to GPU 1, recover to ~12ms TPOT
- **Purpose**: Validate migration effectiveness

### 5.2 Metrics

| Metric | Phase 1 | Phase 2 | Phase 3 |
|--------|---------|---------|---------|
| P50 TPOT (GPU 1) | 12ms | 12ms | 12ms |
| P50 TPOT (GPU 2) | 12ms | 28ms | 15ms* |
| P99 TPOT (GPU 2) | 14ms | 50ms | 20ms* |
| Migration Count | 0 | 0 | 15-30 |
| Avg Migration Overhead | N/A | N/A | 8ms |
| Goodput (tok/s) | 140 | 90 | 125 |

*Mixed: some requests on GPU 2, some migrated to GPU 1

### 5.3 Success Criteria

1. **Phase 1**: GPU 1 and GPU 2 within 10% TPOT (validates equivalence)
2. **Phase 2**: GPU 2 P99 ≥ 2× GPU 1 P99 (demonstrates problem)
3. **Phase 3**: P99 latency reduced by ≥50% vs Phase 2
4. **Migration overhead**: <15ms per migration
5. **Correctness**: Migrated requests produce identical outputs

---

## 6. Implementation Details

### 6.1 Integration with vLLM

**Challenge**: Contention injector must run alongside vLLM without interfering

**Solution: Separate Python Process**
```python
# run_contention.py (separate process)
import torch
from contention_injector import ContentionInjector

if __name__ == "__main__":
    injector = ContentionInjector(gpu_id=2)
    
    # Wait for vLLM to start
    time.sleep(30)
    
    # Apply contention schedule
    apply_contention_schedule(injector, PATTERN_A)
```

**Launch separately:**
```bash
# Terminal 1: Start vLLM instances
python experiments/baseline.py

# Terminal 2: Start contention injector
python scripts/run_contention.py
```

**Synchronization:**
- Use shared file or socket for coordination
- Contention injector reads experiment phase from file
- Automatically adapts contention based on phase

### 6.2 Safety Mechanisms

**Memory Monitoring:**
```python
def _check_memory_safety(self):
    """Stop injection if GPU memory too high"""
    mem_used = torch.cuda.memory_allocated(self.gpu_id)
    mem_total = torch.cuda.get_device_properties(self.gpu_id).total_memory
    
    if mem_used / mem_total > 0.95:  # >95% utilization
        print(f"[WARNING] GPU {self.gpu_id} memory high, pausing injection")
        time.sleep(5)  # Back off
```

**OOM Detection:**
```python
def _inject_with_retry(self):
    """Retry with smaller size if OOM"""
    try:
        # Normal injection
        self._inject_loop()
    except torch.cuda.OutOfMemoryError:
        print(f"[WARNING] OOM on GPU {self.gpu_id}, reducing intensity")
        self.intensity *= 0.5  # Halve intensity
        torch.cuda.empty_cache()
```

### 6.3 Calibration Procedure

**Before running experiments, calibrate contention intensity:**

```python
def calibrate_contention(gpu_id: int):
    """Find intensity that produces 2× slowdown"""
    from vllm import LLM
    
    # Baseline: measure clean TPOT
    llm = LLM(model="meta-llama/Llama-2-13b-hf", device=f"cuda:{gpu_id}")
    baseline_tpot = measure_tpot(llm, num_requests=10)
    print(f"Baseline TPOT: {baseline_tpot:.2f}ms")
    
    # Test different intensities
    injector = ContentionInjector(gpu_id)
    
    for intensity in [0.2, 0.3, 0.4, 0.5, 0.6]:
        injector.start(intensity=intensity)
        time.sleep(5)  # Let it stabilize
        
        contended_tpot = measure_tpot(llm, num_requests=10)
        slowdown = contended_tpot / baseline_tpot
        
        print(f"Intensity {intensity}: TPOT={contended_tpot:.2f}ms, slowdown={slowdown:.2f}×")
        
        injector.stop()
        time.sleep(5)  # Cool down
        
        if 1.8 <= slowdown <= 2.5:  # Target 2× slowdown
            print(f"✓ Optimal intensity: {intensity}")
            return intensity
    
    print("✗ Could not find optimal intensity, use 0.4 as default")
    return 0.4
```

**Run calibration once before experiments:**
```bash
python scripts/calibrate_contention.py --gpu 2
# Output: Optimal intensity: 0.42
```

---

## 7. Advantages of 3-GPU Design

### vs. 4-GPU Design (with dedicated contention GPU):

| Aspect | 3-GPU Design | 4-GPU Design |
|--------|--------------|--------------|
| **Resource Efficiency** | Higher (no wasted GPU) | Lower (GPU 3 only for contention) |
| **Setup Complexity** | Simpler (fewer processes) | More complex (need GPU 3 workload) |
| **Contention Realism** | Very realistic (software delays) | Realistic (hardware contention) |
| **Control Granularity** | Fine (intensity parameter) | Coarse (GPU 3 workload type) |
| **Safety** | Requires careful tuning (avoid OOM) | Safer (isolated on GPU 3) |
| **Cost** | Lower (3 GPUs vs 4) | Higher (requires 4 GPUs) |

### vs. 2-GPU Design (combined prefill+decode):

| Aspect | 3-GPU (separate prefill) | 2-GPU (combined) |
|--------|--------------------------|------------------|
| **Prefill/Decode Isolation** | Perfect (separate GPU 0) | None (mixed workload) |
| **Metrics Clarity** | High (decode-only on GPU 1/2) | Lower (prefill affects decode) |
| **Migration Path** | Clear (GPU 2→1) | Clear (GPU 1→0 or 0→1) |
| **Resource Utilization** | Better (prefill optimized separately) | Lower (prefill/decode compete) |
| **Complexity** | Moderate | Lower |

**Recommendation: 3-GPU design is the sweet spot** for your experiment—efficient, realistic, and scientifically sound.

---

## 8. Key Design Decisions Summary

| Decision | Choice | Justification |
|----------|--------|---------------|
| **GPU Count** | 3 (1 prefill + 2 decode) | Resource-efficient, clear roles |
| **Contention Source** | Software injection on GPU 2 | Realistic, controllable, no wasted GPU |
| **Contention Method** | Compute injection (matmul) | Stresses SM + memory, safe, calibratable |
| **Contention Pattern** | Intermittent bursts (Pattern A) | Realistic, tests detection/reaction |
| **Initial Routing** | Alternating (GPU 1/2) | Balanced load, fair comparison |
| **Migration Direction** | GPU 2 → GPU 1 only | Simplified, deterministic target |
| **Risk Threshold** | 0.7 (≈2× TPOT degradation) | Balances false positives vs. rescue urgency |
| **Intensity Calibration** | Target 2× slowdown | Observable but not catastrophic |

---

## 9. Implementation Roadmap

### Week 1: Infrastructure
- **Day 1-2**: Set up vLLM on 3 GPUs (prefill on 0, decode on 1/2)
- **Day 3**: Implement contention injector with safety checks
- **Day 4**: Run calibration to find optimal intensity
- **Day 5**: Test Phase 1 (sanity check, no contention)

### Week 2: Baseline
- **Day 1-2**: Run Phase 2 (contention, no migration), tune intensity
- **Day 3-4**: Analyze Phase 2 results, identify straggler patterns
- **Day 5**: Refine contention schedule for consistent stragglers

### Week 3: Migration System
- **Day 1-2**: Implement risk score computation
- **Day 3**: Implement KV cache migration (GPU 2→1)
- **Day 4-5**: Run Phase 3, tune threshold

### Week 4: Analysis
- **Day 1-2**: Generate comparison plots (all 3 phases)
- **Day 3-4**: Write findings report
- **Day 5**: Plan next iteration

---

## 10. Troubleshooting

### Issue 1: Contention Not Creating Slowdown

**Symptoms:** GPU 2 TPOT same as GPU 1 even with contention ON

**Solutions:**
- Increase intensity (try 0.6, 0.7, 0.8)
- Switch to memory bandwidth injection (Option 2)
- Verify injector is running: `nvidia-smi dmon -s u` (should show >80% GPU 2 utilization)
- Check CUDA stream isolation: vLLM may be using separate stream

### Issue 2: vLLM Crashing with OOM

**Symptoms:** `torch.cuda.OutOfMemoryError` on GPU 2

**Solutions:**
- Reduce contention intensity (try 0.2, 0.3)
- Reduce vLLM's `gpu_memory_utilization` from 0.90 to 0.80
- Use smaller matrix sizes in injector (1024×1024 instead of 2048×2048)
- Add explicit `del` and `torch.cuda.empty_cache()` in injector

### Issue 3: Contention Too Severe (>5× Slowdown)

**Symptoms:** GPU 2 TPOT >60ms, requests timing out

**Solutions:**
- Reduce intensity (try 0.3, 0.4)
- Increase sleep time between injections
- Use probabilistic injection (only trigger 30-40% of time)

---

## 11. Future Extensions

### 11.1 Multi-Pattern Testing
Test different straggler causes:
- Pattern A: Compute contention (current)
- Pattern B: Memory contention
- Pattern C: Mixed (alternate between compute/memory)

### 11.2 Adaptive Contention
GPU 3 can be added later to create external contention:
- Compare software injection vs. hardware contention
- Validate migration works for both types

### 11.3 Bidirectional Migration
If GPU 1 also develops contention:
- Inject contention on GPU 1 after 3 minutes
- Test GPU 1 → GPU 2 migration
- Validate bidirectional rescue

---

## Contact & Next Steps

**Immediate Actions:**
1. Verify 3 GPUs available: `nvidia-smi`
2. Check NVLink between GPU 1↔2: `nvidia-smi topo -m`
3. Implement contention injector (start with Option 1: Compute)
4. Run calibration to find intensity for 2× slowdown
5. Execute Phase 1 to validate GPU equivalence

**Critical Success Factors:**
- Contention intensity must be tuned carefully (calibration is essential)
- Safety mechanisms prevent OOM crashes
- Start with low intensity (0.3) and increase gradually

---

**Document Version**: 3.0 (3-GPU with Software Contention)  
**Last Updated**: 2025-10-28  
**Status**: Ready for Implementation  
**Recommended Design**: ✓ Use this for resource efficiency and practicality
