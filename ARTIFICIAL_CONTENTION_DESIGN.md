# Alternative Design: Artificial GPU Contention for Straggler Creation

## The New Approach

**Key Insight:** Instead of creating contention via different request sizes, create it via **GPU-level resource competition**.

```
GPU 1 (Decode-A): Clean vLLM only
  - No interference
  - Consistent TPOT (5-7ms)
  - Predictable performance
  
GPU 2 (Decode-B): vLLM + Contention Injector
  - Competing process (matrix multiplications)
  - Degrading TPOT as sequences grow
  - Organic straggler emergence
```

---

## Critical Analysis

### ✅ Advantages Over Dual-Tier Design

#### 1. **Eliminates max_tokens Conflict**
```python
# BEFORE (dual-tier):
# GPU 1 requests: max_tokens=200
# GPU 2 requests: max_tokens=2000
# Problem: Migrated request brings 1400 remaining tokens to GPU 1
# GPU 1 becomes slow processing long requests

# AFTER (uniform requests):
# GPU 1 requests: max_tokens=2000
# GPU 2 requests: max_tokens=2000  
# ✅ Same request profile!
# Migration doesn't change request characteristics
```

**Impact:** No semantic conflict - migrated requests are identical to native GPU 1 requests!

#### 2. **Simpler Request Routing**
```python
# BEFORE: Complex tier-based routing
def assign_gpu(request):
    if request.expected_length < 500:
        return "gpu_1"  # Short tier
    else:
        return "gpu_2"  # Long tier

# AFTER: Simple round-robin or random
def assign_gpu(request):
    return random.choice(["gpu_1", "gpu_2"])
```

**Impact:** No need to predict request length upfront!

#### 3. **GPU 1 Maintains Speed After Migration**
```python
# BEFORE:
# GPU 1 processes 200-token request: 200 × 5ms = 1s
# Migrated request with 1400 tokens: 1400 × 5ms = 7s
# GPU 1 temporarily becomes slow!

# AFTER:
# GPU 1 processes 2000-token request: 2000 × 5ms = 10s (native)
# Migrated request with 1400 tokens: 1400 × 5ms = 7s (same!)
# ✅ No difference in request profile!
```

**Impact:** Migration doesn't create anomalies on GPU 1!

#### 4. **Realistic Organic Contention**
```
GPU 2 Timeline (with contention injector):
  T=0s:    Clean start, TPOT = 5ms
  T=2s:    400 tokens generated, KV cache = 2GB, TPOT = 5.5ms (10% slower)
  T=5s:    1000 tokens, KV cache = 5GB, contention visible, TPOT = 7ms (40% slower)
  T=8s:    1600 tokens, KV cache = 8GB, severe contention, TPOT = 9ms (80% slower)
  
  ← Migration window: T=5-7s (after contention starts, before completion)
```

**Why contention grows:** 
- Larger KV cache = more memory bandwidth usage
- Contention injector competes for memory bandwidth
- As request progresses, interference increases
- **Organic straggler emergence!**

---

## Design Comparison

### Option A: Dual-Tier (Original)
```
┌─────────────────────┐          ┌─────────────────────┐
│   GPU 1 (Decode-A)  │          │   GPU 2 (Decode-B)  │
│                     │          │                     │
│ max_tokens: 200     │          │ max_tokens: 2000    │
│ Fast (short output) │          │ Slow (long output)  │
│ TPOT: 5ms           │          │ TPOT: 5ms           │
│                     │          │                     │
│ Problem: Migration  │          │ Queue backs up      │
│ brings 1400-token   │          │ naturally           │
│ requests → slow!    │          │                     │
└─────────────────────┘          └─────────────────────┘
```

**Issues:**
- ❌ max_tokens semantic conflict on migration
- ❌ GPU 1 characteristics change after migration
- ❌ Need to predict request length upfront
- ❌ Complex tier-based routing logic

---

### Option B: Artificial Contention (NEW) ✅

```
┌─────────────────────┐          ┌─────────────────────────────┐
│   GPU 1 (Decode-A)  │          │     GPU 2 (Decode-B)        │
│                     │          │                             │
│ Clean vLLM          │          │ vLLM + Contention Injector  │
│ max_tokens: 2000    │          │ max_tokens: 2000            │
│ TPOT: 5ms (stable)  │          │ TPOT: 5ms → 9ms (degrading) │
│                     │          │                             │
│ No interference     │          │ ┌─────────────────────┐     │
│                     │          │ │ Contention Process  │     │
│ ✅ Same request     │          │ │ Matrix Multiply     │     │
│    profile as GPU 2 │          │ │ Memory bandwidth    │     │
│                     │          │ │ competition         │     │
└─────────────────────┘          └─┴─────────────────────┴─────┘
                                   
                                   As KV cache grows →
                                   Contention intensifies →
                                   TPOT degrades →
                                   Stragglers emerge!
```

**Benefits:**
- ✅ Uniform request profile (both GPUs: max_tokens=2000)
- ✅ No semantic conflict on migration
- ✅ GPU 1 speed unchanged after migration
- ✅ Simple round-robin routing
- ✅ Organic straggler emergence (contention grows with sequence length)

---

## Critical Evaluation

### 1. **Is This Realistic?**

**YES** - This mirrors real-world scenarios:

#### Cloud Multi-Tenancy
```
Scenario: Shared GPU in cloud environment
- Your vLLM instance runs on GPU 2
- Another tenant's workload shares the same GPU
- Performance degrades unpredictably
- Need to migrate to less-loaded GPU 1
```

#### Batch Inference with Mixed Workloads
```
Scenario: GPU runs multiple services
- Primary: vLLM serving
- Secondary: Periodic batch jobs (reranking, embeddings)
- Batch jobs create interference
- Long-running requests suffer most
```

#### Memory Bandwidth Saturation
```
Scenario: Large model with memory bottleneck
- As KV cache grows, memory bandwidth becomes critical
- Additional workload amplifies the bottleneck
- Exactly what happens with contention injector!
```

**Conclusion:** More realistic than artificial tier separation!

---

### 2. **How Does Migration Work?**

**Before (Dual-Tier):**
```python
# Request on GPU 2
request = {
    "max_tokens": 2000,
    "tokens_generated": 1200,
    "tokens_remaining": 800
}

# Migrate to GPU 1
# Problem: GPU 1 expects 200-token requests
# This request needs 800 more tokens (4× longer)
# GPU 1 becomes slow temporarily
```

**After (Uniform + Contention):**
```python
# Request on GPU 2 (with contention)
request = {
    "max_tokens": 2000,
    "tokens_generated": 1200,
    "tokens_remaining": 800,
    "current_tpot": 9ms  # Degraded due to contention
}

# Migrate to GPU 1 (clean)
# GPU 1 also processes 2000-token requests normally
# This request needs 800 tokens × 5ms = 4s (vs 800 × 9ms = 7.2s on GPU 2)
# ✅ 45% faster! No semantic change!
```

**Key Difference:**
- Dual-tier: Migration changes request profile (short → long)
- Uniform: Migration changes execution environment (contended → clean)

**Which is better?** Uniform! The request profile stays the same.

---

### 3. **Contention Injector Design**

```python
# src/workload/injector.py

import torch
import threading
import time

class ContentionInjector:
    """
    Creates artificial GPU contention via memory-bandwidth-heavy operations
    Intensity scales with vLLM's KV cache size to create organic stragglers
    """
    
    def __init__(self, gpu_id=2, base_intensity=0.3):
        self.gpu_id = gpu_id
        self.base_intensity = base_intensity  # 0.0 to 1.0
        self.running = False
        self.thread = None
        
    def start(self):
        """Start background contention thread"""
        self.running = True
        self.thread = threading.Thread(target=self._run_contention, daemon=True)
        self.thread.start()
        
    def stop(self):
        """Stop contention injector"""
        self.running = False
        if self.thread:
            self.thread.join()
    
    def _run_contention(self):
        """Background thread: continuous matrix operations"""
        device = f"cuda:{self.gpu_id}"
        
        # Matrix size chosen to stress memory bandwidth
        # Not compute-bound, bandwidth-bound!
        matrix_size = 2048  # 2048×2048 = 4M elements = 16MB per matrix
        
        while self.running:
            try:
                # Create large matrices (memory allocation stress)
                A = torch.randn(matrix_size, matrix_size, device=device)
                B = torch.randn(matrix_size, matrix_size, device=device)
                
                # Matrix multiply (bandwidth-heavy)
                C = torch.matmul(A, B)
                
                # Force synchronization (ensure GPU work completes)
                torch.cuda.synchronize(device)
                
                # Adaptive sleep based on intensity
                # Higher intensity = less sleep = more contention
                sleep_time = (1.0 - self.base_intensity) * 0.05  # 0-50ms
                time.sleep(sleep_time)
                
                # Clean up to avoid memory buildup
                del A, B, C
                
            except Exception as e:
                print(f"Contention injector error: {e}")
                time.sleep(1)


class AdaptiveContentionInjector(ContentionInjector):
    """
    Adaptive contention that increases as vLLM sequences grow
    Models real-world scenario where contention scales with workload
    """
    
    def __init__(self, gpu_id=2, min_intensity=0.2, max_intensity=0.6):
        super().__init__(gpu_id, base_intensity=min_intensity)
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity
        self.current_kv_cache_gb = 0
        
    def update_kv_cache_size(self, size_gb):
        """
        Called by monitoring system to track vLLM's KV cache growth
        Contention scales with cache size
        """
        self.current_kv_cache_gb = size_gb
        
        # Scale intensity: 0GB → min_intensity, 10GB+ → max_intensity
        normalized = min(size_gb / 10.0, 1.0)
        self.base_intensity = self.min_intensity + (
            normalized * (self.max_intensity - self.min_intensity)
        )
    
    def _run_contention(self):
        """Adaptive contention with dynamic intensity"""
        device = f"cuda:{self.gpu_id}"
        
        while self.running:
            try:
                # Matrix size scales with intensity
                base_size = 1024
                scale = 1.0 + self.base_intensity  # 1.2x to 1.6x
                matrix_size = int(base_size * scale)
                
                A = torch.randn(matrix_size, matrix_size, device=device)
                B = torch.randn(matrix_size, matrix_size, device=device)
                C = torch.matmul(A, B)
                torch.cuda.synchronize(device)
                
                sleep_time = (1.0 - self.base_intensity) * 0.05
                time.sleep(sleep_time)
                
                del A, B, C
                
            except Exception as e:
                print(f"Adaptive contention error: {e}")
                time.sleep(1)
```

**Usage:**
```python
# Start contention on GPU 2
injector = ContentionInjector(gpu_id=2, base_intensity=0.4)
injector.start()

# vLLM runs on same GPU, experiences interference
# TPOT degrades: 5ms → 7-9ms

# When done
injector.stop()
```

---

### 4. **Expected Behavior**

#### Without Contention Injector
```
GPU 1: [Req1: 2000 tok, 10s] [Req3: 2000 tok, 10s] [Req5: 2000 tok, 10s]
GPU 2: [Req2: 2000 tok, 10s] [Req4: 2000 tok, 10s]

Result: Both GPUs equally fast, no stragglers!
```

#### With Contention Injector on GPU 2
```
T=0s:
  GPU 1: [Req1: TPOT=5ms] [Req3: TPOT=5ms] [Req5: TPOT=5ms]
  GPU 2: [Req2: TPOT=5ms] [Req4: TPOT=5ms]  ← Contention just starting

T=5s:
  GPU 1: [Req1: 1000/2000 tok] [Req3: 1000/2000] [Req5: 1000/2000]
  GPU 2: [Req2: 800/2000 tok, TPOT=7ms ⚠️] [Req4: 800/2000, TPOT=7ms ⚠️]
         ↑ Falling behind due to contention!

T=10s:
  GPU 1: [Req1: DONE ✅] [Req3: DONE ✅] [Req5: DONE ✅]
  GPU 2: [Req2: 1400/2000, TPOT=9ms 🔴] [Req4: 1400/2000, TPOT=9ms 🔴]
         ↑ STRAGGLERS! 600 tokens behind!

T=10s: MIGRATION TRIGGERED
  Move Req2 and Req4 from GPU 2 → GPU 1

T=10.1s:
  GPU 1: [Req2: 600 tok remaining × 5ms = 3s]
         [Req4: 600 tok remaining × 5ms = 3s]
  GPU 2: [] (freed up for new requests)

T=13s:
  GPU 1: [Req2: DONE ✅] [Req4: DONE ✅]

Total latency:
  Without migration: ~18-20s (would take 800 tok × 9ms = 7.2s more on GPU 2)
  With migration: ~13s (completed on GPU 1 at 5ms TPOT)
  Improvement: ~35% faster!
```

---

### 5. **Comparison with Design Doc's Original Proposal**

Your design docs (`PD_DISAGGREGATION_DESIGN_V3_3GPU.md`) **already proposed this**!

```markdown
## 2.3 GPU 2: Decode Worker B (Contended)

**Characteristic:**
- Shares GPU with controlled contention process
- Experiences slowdown during contention phases
- Becomes "straggler" GPU organically
```

**Why this is brilliant:**
- ✅ Documented in V3 design (already validated!)
- ✅ Uses `workload/injector.py` (partially implemented)
- ✅ Aligns with your research goal: "demonstrate straggler rescue under resource contention"

---

## Recommendation: Use Artificial Contention Design ✅

### Why This Is Superior

1. **Eliminates max_tokens conflict**
   - All requests: max_tokens=2000 (uniform)
   - Migration preserves request semantics
   - No anomalies on GPU 1

2. **Simpler implementation**
   - No tier-based routing
   - No complex prediction logic
   - Just: contention on/off

3. **More realistic**
   - Models multi-tenancy
   - Models mixed workloads
   - Models memory bandwidth saturation

4. **Already in your design docs**
   - V3 design explicitly uses this approach
   - Just need to implement `injector.py` properly

5. **Better experimental control**
   - Can tune contention intensity (0.2 to 0.6)
   - Can make it adaptive (scale with KV cache)
   - Can measure exact impact of contention vs migration

---

## Implementation Plan

### 1. Use Same Model and Config for Both GPUs
```bash
# Both GPUs: Same configuration
CUDA_VISIBLE_DEVICES=1 vllm serve meta-llama/Llama-2-13B-hf \
    --host 127.0.0.1 --port 8001 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8

CUDA_VISIBLE_DEVICES=2 vllm serve meta-llama/Llama-2-13B-hf \
    --host 127.0.0.1 --port 8002 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8
```

### 2. Start Contention Injector on GPU 2
```python
from workload.injector import ContentionInjector

# Start artificial contention on GPU 2
injector = ContentionInjector(gpu_id=2, base_intensity=0.4)
injector.start()

# vLLM on GPU 2 will now experience slowdown
```

### 3. Uniform Request Distribution
```python
def assign_gpu():
    """Simple round-robin assignment"""
    return random.choice(["gpu_1", "gpu_2"])

def send_request(gpu_id, prompt):
    """All requests have same max_tokens"""
    payload = {
        "model": "meta-llama/Llama-2-13B-hf",
        "prompt": prompt,
        "max_tokens": 2000,  # Same for both GPUs!
        "stream": True
    }
    return requests.post(f"{gpu_urls[gpu_id]}/v1/completions", json=payload)
```

### 4. Migration Logic (No Conflicts)
```python
def migrate_request(request_id, from_gpu, to_gpu):
    """
    Migrate from contended GPU 2 to clean GPU 1
    No semantic change - same request profile!
    """
    request = active_requests[request_id]
    
    # Calculate remaining work
    remaining = request.original_max_tokens - request.tokens_generated
    
    # Migrate with same max_tokens
    transfer_kv_cache(request_id, from_gpu, to_gpu)
    resume_request(to_gpu, request_id, max_tokens=remaining)
    
    # Expected speedup: TPOT_gpu2 (9ms) → TPOT_gpu1 (5ms)
    # No change in request characteristics!
```

---

## Critical Risks and Mitigations

### Risk 1: Contention Too Weak
**Symptom:** TPOT only degrades 10% (5ms → 5.5ms), not enough differentiation

**Mitigation:**
- Increase intensity: 0.4 → 0.6
- Use larger matrices: 2048 → 4096
- Use adaptive injector (scales with KV cache)

### Risk 2: Contention Too Strong
**Symptom:** TPOT degrades 300% (5ms → 15ms), GPU 2 becomes unusable

**Mitigation:**
- Decrease intensity: 0.4 → 0.2
- Add sleep between iterations
- Use smaller matrices

### Risk 3: vLLM OOM Due to Injector
**Symptom:** vLLM crashes, GPU memory exhausted

**Mitigation:**
- Set `gpu_memory_utilization=0.7` (leave headroom)
- Limit injector memory: use smaller matrices
- Monitor GPU memory, pause injector if >90% util

### Risk 4: Injector Itself Becomes Bottleneck
**Symptom:** Injector uses 80% GPU compute, vLLM starves

**Mitigation:**
- Use memory-bandwidth-bound operations (not compute-bound)
- Matrix multiply is good (bandwidth-heavy, not compute-heavy on H100)
- Add sleep between iterations to give vLLM breathing room

---

## Experimental Validation Plan

### Phase 1: Baseline (No Contention)
```python
# Both GPUs clean, no injector
# Verify: TPOT_gpu1 ≈ TPOT_gpu2 ≈ 5ms
# Verify: No stragglers (all requests ~10s)
```

### Phase 2: Contention (No Migration)
```python
# Start injector on GPU 2
injector.start()

# Measure:
# - TPOT_gpu1: ~5ms (stable)
# - TPOT_gpu2: ~7-9ms (degraded)
# - P99 latency: GPU 2 requests take 14-18s (vs 10s on GPU 1)
```

### Phase 3: With Migration
```python
# Injector running on GPU 2
# Migration enabled

# Measure:
# - Requests start on GPU 2, migrate to GPU 1 at ~60% progress
# - Migrated requests complete in ~10-12s (vs 18s without migration)
# - P99 latency: 10-12s (vs 18s baseline)
# - Improvement: ~40-50% ✅
```

---

## Final Verdict

**Use the artificial contention design!**

### Why:
1. ✅ **Eliminates max_tokens semantic conflict**
2. ✅ **Simpler implementation** (uniform requests)
3. ✅ **More realistic** (models resource contention)
4. ✅ **Already in your V3 design docs**
5. ✅ **Better experimental control**

### Changes needed:
1. Use same `max_model_len` on both GPUs (2048)
2. Use same `max_tokens` for all requests (2000)
3. Implement `ContentionInjector` properly
4. Simple round-robin routing (no tier logic)
5. Migration preserves semantics (no conflicts!)

**This is the way forward.** 🎯
