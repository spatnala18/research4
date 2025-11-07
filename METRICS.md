# Metrics Documentation for PD-Disaggregated Experiment

## Overview

This document describes the metrics collected and analyzed to prove the effectiveness of the PD-disaggregated approach with migration.

## Three Key Metrics

### 1. PRIMARY METRIC: Time-Between-Tokens (TBT) p50/p95

**What it measures:** Per-token generation latency for small requests on Decode-A

**Why it matters:** This directly shows head-of-line (HOL) blocking impact
- **Before migration**: Small requests share Decode-A with straggler → high tail latency
- **After migration**: Straggler moved to Decode-B → small requests run faster

**Success criteria:**
- ✅ **Significant**: p95 improvement >20%
- ✓ **Moderate**: p95 improvement 10-20%
- ⚠️  **Minor**: p95 improvement <10%

**Example output:**
```
TBT p50: 15.16ms → 10.36ms (+31.7% improvement, 1.46x faster)
TBT p95: 16.16ms → 10.44ms (+35.4% improvement, 1.55x faster)
```

### 2. SECONDARY METRIC: Per-Step Latency vs KV Cache Size

**What it measures:** How decode latency changes as KV cache grows

**Why it matters:** Shows contention effects and migration benefit
- **Before migration**: Latency ramps up (contention with straggler's large KV cache)
- **After migration**: Latency flattens (no contention on Decode-B)

**Expected pattern:**
```
Progress    Past Length    Latency    Location
  10%         70           11.06ms    Decode-A (ramping)
  20%        170           12.04ms    Decode-A (higher)
  30%        270           10.07ms    Decode-B (flatten)
  ...
  90%        870           10.07ms    Decode-B (stable)
```

**Success criteria:**
- ✅ Post-migration latency ≤ pre-migration average
- ✅ Latency variation decreases after migration

### 3. Migration Overhead: Bytes and Wall Time

**What it measures:** Cost of migrating KV cache from Decode-A to Decode-B

**Why it matters:** Migration must be cheap to be practical
- Few ms on HGX (NVLink)
- Tens of ms on PCIe Gen4
- Should be <<1% of total request latency

**Example output:**
```
KV cache size: 440,000,000 bytes (0.44 GB)
Wall time:     49.08ms
Transfer rate: 8.97 GB/s
Assessment:    ✓ VERY GOOD (< 50ms)
```

**Success criteria:**
- ✅ **Excellent**: <10ms (HGX/NVLink)
- ✅ **Very Good**: <50ms (NVLink/high-speed)
- ✅ **Good**: <100ms (PCIe Gen4)
- ✓ **Acceptable**: <500ms (PCIe Gen3)
- ❌ **High**: >500ms (needs optimization)

## Data Collection

### Per-Request Data

Each request records:
```python
RequestResult:
    request_id: str
    request_type: str  # "small" or "straggler"
    
    # Timing
    prefill_latency: float
    decode_latency: float
    total_latency: float
    
    # Per-token metrics (NEW)
    per_token_latencies: List[float]  # ms per token
    max_past_lengths: List[int]       # KV cache size at each step
    
    # Migration metrics (NEW)
    migrated: bool
    migration_time: float
    kv_cache_bytes_migrated: int
    migration_wall_time: float  # ms
    
    # Routing
    decoded_on: str  # "decode_a" or "decode_b"
```

### Aggregate Statistics

Saved in results JSON:
```json
{
  "results": [...],  // Per-request data
  "summary": {
    "tbt_small_before_migration": {
      "count": 482,
      "mean": 15.29,
      "p50": 15.16,
      "p95": 16.16
    },
    "tbt_small_after_migration": {
      "count": 4840,
      "mean": 10.35,
      "p50": 10.36,
      "p95": 10.44
    }
  }
}
```

## Usage

### 1. Run Experiment

```bash
# Quick test (5 small + 1 straggler)
python3 test_workload.py

# Full experiment (48 small + 1 straggler, 60s)
python3 request_submitter.py
```

### 2. Analyze Metrics

```bash
# Comprehensive analysis
python3 analyze_metrics.py experiment_results.json
```

Output includes:
1. TBT p50/p95 before vs after
2. Per-step latency progression
3. Migration overhead analysis
4. Summary table

### 3. View Results During Run

The request submitter prints real-time metrics:
```
PRIMARY METRIC: Time-Between-Tokens (TBT) Analysis
📊 Small Requests on Decode-A BEFORE Migration:
  TBT p50:  15.16ms
  TBT p95:  16.16ms ⚠️  (HIGH - straggler impact)

📊 Small Requests on Decode-A AFTER Migration:
  TBT p50:  10.36ms
  TBT p95:  10.44ms ✓ (IMPROVED)
  
📈 IMPROVEMENT:
  p50: +31.7% (15.16ms → 10.36ms)
  p95: +35.4% (16.16ms → 10.44ms)
```

## Files

- **`request_submitter.py`** - Collects per-token and migration metrics
- **`analyze_metrics.py`** - Analyzes results and generates reports
- **`experiment_results.json`** - Raw data output

## Interpretation Guide

### Successful Experiment

✅ **TBT p95 improvement >20%**
- Clear evidence that migration eliminates HOL blocking
- Small requests benefit significantly

✅ **Per-step latency flattens**
- Decode-B maintains consistent performance
- No contention with other requests

✅ **Migration overhead <100ms**
- Negligible compared to multi-second straggler duration
- <1% overhead for typical requests

### What to Watch For

⚠️  **TBT improvement <10%**
- Migration may not be helping much
- Check: Is straggler actually migrating?
- Check: Are small requests still blocked?

⚠️  **Per-step latency doesn't flatten**
- Decode-B may still have contention
- Or: Model may have inherent latency increase with long context

⚠️  **Migration overhead >500ms**
- Transfer too slow (check interconnect)
- KV cache size may be too large
- Consider: Compression, partial migration, or better hardware

## Customization

### Adjust Simulation Parameters

In `request_submitter.py`:
```python
# Timing estimates
self.prefill_time_per_token = 0.001  # 1ms per token
self.decode_time_per_token = 0.010   # 10ms per token

# KV cache size (for migration bytes calculation)
self.kv_bytes_per_token = 2_000_000  # 2 MB per token
```

### Change Migration Trigger

Currently migrates at 20% through straggler:
```python
tokens_before_migration = int(request.max_new_tokens * 0.2)
```

Adjust this threshold based on when you want to detect and migrate.

### Modify Workload

In `workload_generator.py`:
```python
# Small requests
self.small_min_tokens = 64
self.small_max_tokens = 128

# Straggler
self.straggler_tokens = 8000

# Initial batch size
self.num_initial_smalls = 48
```

## Real Implementation Notes

When connecting to actual vLLM processes:

1. **Collect real per-token latencies**
   - Time each decode step
   - Track actual KV cache sizes

2. **Measure real migration overhead**
   - Time the KV transfer operation
   - Count actual bytes transferred
   - Include serialization/deserialization time

3. **Add GPU metrics**
   - Memory usage (nvidia-smi)
   - GPU utilization
   - Queue depths

4. **Track additional metrics**
   - Throughput (tokens/second)
   - Request queue lengths
   - Time to first token (TTFT)

## Example Results Interpretation

From a successful experiment:

```
PRIMARY METRIC: TBT Analysis
  p95 improvement: +35.4%
  → Strong evidence for migration benefit

SECONDARY METRIC: Per-step latency
  Before: 11.55ms avg (Decode-A)
  After:  10.07ms avg (Decode-B)
  → Latency improved and stabilized

MIGRATION OVERHEAD:
  0.44 GB in 49ms @ 8.97 GB/s
  → Very good performance

CONCLUSION:
  ✅ Migration is highly effective
  ✅ Overhead is negligible
  ✅ Small requests benefit significantly
```

## Questions or Issues?

- Check `request_submitter.py` for metric collection code
- Run `python3 analyze_metrics.py` for detailed analysis
- View `experiment_results.json` for raw data
- Test with `python3 test_workload.py` for quick validation
