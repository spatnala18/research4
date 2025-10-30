# Critical Design Issue: Migration Truncation Problem

## Problem Statement

**Issue Discovered:** 2025-10-29

When migrating a request from GPU 2 (max_tokens=2000) to GPU 1 (max_tokens=512):

```
┌─────────────────────────────────────────────────────────────┐
│ Request on GPU 2:                                            │
│   - Prompt: 100 tokens                                       │
│   - Generated so far: 600 tokens                             │
│   - Target: 2000 tokens                                      │
│   - Status: Straggler (slow TPOT, needs rescue)            │
└─────────────────────────────────────────────────────────────┘
                        │
                        │ Migrate KV cache to GPU 1
                        ▼
┌─────────────────────────────────────────────────────────────┐
│ Request arrives on GPU 1:                                    │
│   - KV cache: 700 tokens (100 prompt + 600 generated)      │
│   - GPU 1 max_tokens: 512                                   │
│   - Result: IMMEDIATE TRUNCATION ❌                         │
│   - Request ends with only 600 tokens (not 2000!)          │
└─────────────────────────────────────────────────────────────┘
```

**Root Cause:** 
- GPU 1 has `max_model_len=512` (to create contention via short outputs)
- GPU 2 has `max_model_len=2048` (to allow long outputs)
- When migrating, vLLM enforces the target GPU's limits
- Any request with >512 tokens gets truncated

**Impact:**
- Migrated requests don't complete their intended output
- User receives incomplete responses
- Defeats the purpose of migration (rescue becomes truncation)

---

## Why This Happens

### vLLM's `max_model_len` Parameter

```python
# When starting vLLM instance
vllm serve model --max-model-len 512
```

This sets the **maximum total sequence length** (prompt + output tokens) that the GPU can handle:
- Limits KV cache allocation
- Enforces hard cutoff during generation
- Cannot be exceeded even for migrated requests

### Current Setup
```
GPU 0 (Prefill):  max_model_len=2048  ← Can handle long prompts
GPU 1 (Decode-A): max_model_len=512   ← SHORT (creates "fast lane")
GPU 2 (Decode-B): max_model_len=2048  ← LONG (creates "slow lane")
```

**The Trap:**
1. User sends request with `max_tokens=1500`
2. Assigned to GPU 2 (has capacity)
3. Generates 600 tokens, becomes straggler
4. Migrate to GPU 1 (to rescue)
5. GPU 1 sees 700 total tokens (100 prompt + 600 generated)
6. GPU 1 limit is 512 → **TRUNCATE IMMEDIATELY** ❌

---

## Solution Options

### Option 1: ❌ Don't Migrate if Already Exceeded Target Limit

**Approach:** Check before migration:
```python
if (prompt_length + tokens_generated_so_far) > target_gpu_max_len:
    # Don't migrate, let it finish on GPU 2
    return False
```

**Pros:**
- Simple to implement
- No truncation

**Cons:**
- ❌ Defeats the purpose! Many stragglers won't be rescuable
- ❌ By the time TPOT degrades, request is already >512 tokens
- ❌ Can only rescue requests in first ~400 tokens (useless)

**Verdict:** NOT VIABLE

---

### Option 2: ✅ Use Same `max_model_len` on Both Decode GPUs

**Approach:** Set both GPUs to same limit:
```bash
# GPU 1 (Decode-A)
vllm serve model --max-model-len 2048 --max-tokens 200

# GPU 2 (Decode-B)  
vllm serve model --max-model-len 2048 --max-tokens 2000
```

**Key Insight:** 
- `max_model_len`: GPU capability (KV cache allocation)
- `max_tokens`: Per-request generation limit (different!)

**How it Works:**
1. Both GPUs allocate memory for 2048 tokens
2. GPU 1 receives requests with `max_tokens=200` (short outputs)
3. GPU 2 receives requests with `max_tokens=2000` (long outputs)
4. GPU 1 finishes quickly → has free capacity
5. GPU 2 becomes congested (long outputs)
6. Migrate from GPU 2 → GPU 1
7. GPU 1 **continues generation** (has memory capacity)
8. Request completes without truncation ✅

**Creating Contention:**
- GPU 1: Finishes requests in ~200ms (200 tokens × 1ms/token)
- GPU 2: Takes ~2000ms per request (2000 tokens × 1ms/token)
- GPU 2 queue backs up while GPU 1 stays free
- **Still creates stragglers!**

**Pros:**
- ✅ No truncation after migration
- ✅ Still creates differential load (via max_tokens, not max_model_len)
- ✅ Migrated requests can complete full output
- ✅ Simple to implement (just change vLLM startup args)

**Cons:**
- ⚠️ GPU 1 allocates more memory than it uses (512 → 2048)
- ⚠️ Slight memory inefficiency (but we have 80GB H100s)

**Verdict:** **RECOMMENDED** ✅

---

### Option 3: ⚠️ Dynamic `max_tokens` Override on Migration

**Approach:** When migrating, adjust the request's `max_tokens`:
```python
# Request on GPU 2
original_max_tokens = 2000
tokens_generated = 600

# Calculate remaining budget
remaining = original_max_tokens - tokens_generated  # 1400

# On GPU 1, set max_tokens to minimum of:
# - remaining budget (1400)
# - GPU 1's limit - tokens_already_used (512 - 700 = impossible!)
```

**Problem:** Math doesn't work!
- Request already has 700 tokens in KV cache
- GPU 1 can only hold 512 tokens total
- No way to fit it

**Pros:**
- None

**Cons:**
- ❌ Still requires GPU 1 to have sufficient `max_model_len`
- ❌ Complex to implement
- ❌ Doesn't solve the core issue

**Verdict:** NOT VIABLE

---

### Option 4: ⚠️ Two-Tier Migration (Partial Rescue)

**Approach:** Accept that some requests can't be migrated:
```python
def can_migrate(request):
    if (prompt_len + generated) > TARGET_GPU_MAX_LEN:
        # Too far along, can't migrate
        return False
    else:
        # Early straggler, can migrate
        return True
```

**Example:**
- Requests <400 tokens: Migratable
- Requests >400 tokens: Stuck on GPU 2

**Pros:**
- ✅ Some rescue is better than no rescue

**Cons:**
- ⚠️ Only helps early stragglers
- ⚠️ Late stragglers (majority of tail latency) unfixable
- ⚠️ Complex policy logic

**Verdict:** FALLBACK OPTION (if Option 2 fails)

---

### Option 5: ❌ Use Request-Level `max_tokens` Enforcement Only

**Approach:** Remove GPU-level limits entirely:
```bash
# Both GPUs
vllm serve model --max-model-len 4096  # Very high
```

Then enforce per-request:
```python
payload = {
    "max_tokens": 200 if gpu == "gpu_1" else 2000
}
```

**Problem:** Doesn't create contention!
- Both GPUs have equal capacity
- No inherent load imbalance
- Need external workload injection (back to artificial contention)

**Pros:**
- ✅ No truncation

**Cons:**
- ❌ Defeats our design philosophy (organic contention)
- ❌ Both GPUs finish at same rate
- ❌ No stragglers to rescue

**Verdict:** NOT VIABLE (contradicts design goals)

---

## Recommended Solution: Option 2 (Same `max_model_len`)

### Updated vLLM Configuration

```bash
#!/bin/bash
# scripts/start_vllm_simple.sh (UPDATED)

source activate /home/hice1/apandit63/scratch/envs/vllm_research

# GPU 0: Prefill
CUDA_VISIBLE_DEVICES=0 nohup vllm serve facebook/opt-125m \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.8 \
  > logs/prefill.log 2>&1 &

# GPU 1: Decode-A (SHORT outputs via request-level max_tokens)
CUDA_VISIBLE_DEVICES=1 nohup vllm serve facebook/opt-125m \
  --host 127.0.0.1 --port 8001 \
  --max-model-len 2048 \    # ← CHANGED from 512
  --gpu-memory-utilization 0.8 \
  > logs/decode_a.log 2>&1 &

# GPU 2: Decode-B (LONG outputs via request-level max_tokens)
CUDA_VISIBLE_DEVICES=2 nohup vllm serve facebook/opt-125m \
  --host 127.0.0.1 --port 8002 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.8 \
  > logs/decode_b.log 2>&1 &
```

### Orchestrator Request Logic

```python
def send_request(gpu_id, prompt):
    """Send request with appropriate max_tokens based on GPU"""
    
    # Differentiate via request-level parameter
    if gpu_id == "gpu_1":  # Decode-A (fast lane)
        max_tokens = 200
    else:  # gpu_2 = Decode-B (slow lane)
        max_tokens = 2000
    
    payload = {
        "model": "facebook/opt-125m",
        "prompt": prompt,
        "max_tokens": max_tokens,  # ← Per-request limit
        "stream": True
    }
    
    return requests.post(f"{gpu_urls[gpu_id]}/v1/completions", json=payload)
```

### Migration Logic (No Truncation)

```python
def migrate_request(request_id, from_gpu, to_gpu):
    """
    Migrate KV cache from GPU 2 (congested) to GPU 1 (free)
    """
    request = active_requests[request_id]
    
    # Check safety (optional - should always pass now)
    current_len = request.prompt_length + request.tokens_generated
    target_max = 2048  # Both GPUs support this now
    
    if current_len > target_max:
        # This should never happen now
        logger.error(f"Request {request_id} too long to migrate!")
        return False
    
    # Safe to migrate
    # 1. Pause generation on GPU 2
    pause_request(from_gpu, request_id)
    
    # 2. Transfer KV cache to GPU 1 via NVLink
    transfer_kv_cache(request_id, from_gpu, to_gpu)
    
    # 3. Resume on GPU 1
    # GPU 1 will continue generating up to original max_tokens (2000)
    # No truncation! ✅
    resume_request(to_gpu, request_id, max_tokens=request.original_max_tokens)
    
    return True
```

### How Contention is Created

**Without Migration (Baseline):**
```
Time = 0s:
  GPU 1: [Req1 (200 tok)] [Req3 (200 tok)] [Req5 (200 tok)]
  GPU 2: [Req2 (2000 tok)]

Time = 0.2s:
  GPU 1: [] (finished Req1) → [Req3] [Req5]
  GPU 2: [Req2 ████░░░░░░] (10% done)

Time = 0.4s:
  GPU 1: [] (finished Req3) → [Req5]
  GPU 2: [Req2 ████████░░] (40% done, STRAGGLER!)

Time = 0.6s:
  GPU 1: [] (finished Req5) → IDLE
  GPU 2: [Req2 ████████████░░░░░░] (60% done, SEVERE STRAGGLER!)
```

**With Migration:**
```
Time = 0.4s:
  Risk score > 0.7 → Migrate Req2 from GPU 2 to GPU 1

Time = 0.41s:
  GPU 1: [Req2 resumed, 1600 tokens remaining]
  GPU 2: [] (freed up)

Time = 2.0s:
  GPU 1: [Req2 complete ✅] (total: 0.4s on GPU2 + 1.6s on GPU1 = 2.0s)
  
Without migration: 2.0s (full time on GPU 2)
With migration: 2.0s (but GPU 2 freed earlier for next request)
```

---

## Updated Design Justification

### Why This Works

1. **Contention Still Created:**
   - GPU 1 processes 10× more requests (200 vs 2000 tokens)
   - GPU 2 queue backs up with long requests
   - Clear straggler pattern emerges

2. **Migration Now Viable:**
   - Both GPUs have same memory capacity (2048 tokens)
   - No truncation when transferring KV cache
   - Requests complete their intended output

3. **Trade-off Acceptable:**
   - GPU 1 allocates ~4× more memory than before (512 → 2048)
   - But H100 has 80GB → only using ~2GB for opt-125m
   - Memory is not the bottleneck

### What Changes in Experiments

**Phase 2 Baseline (No Migration):**
- Same as before
- GPU 2 becomes congested with long outputs
- P99 latency: ~25-35s (10× requests stuck on slow GPU)

**Phase 3 With Migration:**
- Stragglers detected on GPU 2
- Migrated to GPU 1 (which has capacity)
- Continue generating on GPU 1 without truncation
- P99 latency: ~15-20s (rescued requests complete faster)

**Expected Improvement:**
- Still targeting ≥50% P99 latency reduction
- Now with full output completion (no truncation)

---

## Action Items

### 1. Update vLLM Startup Script ✅ PRIORITY
```bash
# Change GPU 1 from:
--max-model-len 512

# To:
--max-model-len 2048
```

### 2. Update Orchestrator Request Logic
```python
# Send requests with different max_tokens
payload["max_tokens"] = 200 if gpu == "gpu_1" else 2000
```

### 3. Update Migration Logic
- Remove truncation checks (no longer needed)
- Ensure original `max_tokens` preserved after migration

### 4. Update Documentation
- README.md: Clarify contention mechanism
- Design docs: Explain max_model_len vs max_tokens distinction

### 5. Re-run Tests
- Validate no truncation after migration
- Confirm contention still occurs
- Measure P99 latency improvement

---

## Testing Plan

### Test 1: Verify No Truncation
```python
# Send request to GPU 2 with max_tokens=2000
request = {
    "prompt": "Long prompt...",
    "max_tokens": 2000
}

# Generate 600 tokens on GPU 2
# Migrate to GPU 1
# Verify it continues to 2000 tokens (not truncated at 512)
```

### Test 2: Verify Contention Still Exists
```python
# Send alternating requests
for i in range(10):
    if i % 2 == 0:
        send_to_gpu1(max_tokens=200)  # Fast
    else:
        send_to_gpu2(max_tokens=2000)  # Slow

# Verify GPU 2 queue backs up
# Verify GPU 1 stays responsive
```

### Test 3: Measure Migration Benefit
```python
# Phase 2: No migration
p99_no_migration = run_baseline()

# Phase 3: With migration
p99_with_migration = run_with_migration()

# Verify: p99_with_migration < 0.5 * p99_no_migration
```

---

## Conclusion

**Problem:** Migration would truncate outputs due to GPU-level `max_model_len` limits.

**Solution:** Use same `max_model_len` on both GPUs, differentiate via request-level `max_tokens`.

**Impact:**
- ✅ No truncation after migration
- ✅ Contention still created organically
- ✅ Research hypothesis remains testable
- ✅ Simple implementation (change startup args)

**Status:** Ready to implement.

**Next Steps:**
1. Update vLLM startup script
2. Test new configuration
3. Proceed with orchestrator implementation

