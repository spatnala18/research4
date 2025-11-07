#!/usr/bin/env python3
"""
Visualize the experiment workload timeline
Shows when requests arrive and expected completion
"""

import json
from typing import List, Dict, Any


def visualize_workload(workload_file: str = "experiment_workload.json"):
    """Create ASCII visualization of workload timeline"""
    
    with open(workload_file, 'r') as f:
        data = json.load(f)
    
    initial = data['initial_batch']
    continuous = data['continuous_requests']
    meta = data['metadata']
    
    print("=" * 80)
    print("Experiment Workload Timeline Visualization")
    print("=" * 80)
    
    # Show initial batch
    print("\n📦 Initial Batch (t=0s, co-batched):")
    print("─" * 60)
    
    smalls_batch = [r for r in initial if r['request_type'] == 'small']
    stragglers_batch = [r for r in initial if r['request_type'] == 'straggler']
    
    print(f"Small requests: {len(smalls_batch)}")
    for i, req in enumerate(smalls_batch[:5]):  # Show first 5
        tokens = req['max_new_tokens']
        bar_len = tokens // 4
        bar = "█" * bar_len
        print(f"  {req['request_id']:12s} [{bar:32s}] {tokens} tokens")
    
    if len(smalls_batch) > 5:
        print(f"  ... and {len(smalls_batch) - 5} more small requests")
    
    print(f"\nStraggler requests: {len(stragglers_batch)}")
    for req in stragglers_batch:
        tokens = req['max_new_tokens']
        bar_len = min(tokens // 200, 32)  # Scale down for display
        bar = "█" * bar_len
        print(f"  {req['request_id']:12s} [{bar:32s}] {tokens} tokens (LONG!)")
    
    # Show continuous phase
    print("\n🔄 Continuous Phase:")
    print("─" * 60)
    
    # Group by time buckets
    bucket_size = 5  # 5 second buckets
    num_buckets = (meta['continuous_duration'] + bucket_size - 1) // bucket_size
    
    # Get first timestamp as reference
    if continuous:
        start_time = continuous[0]['timestamp']
        buckets = [0] * num_buckets
        
        for req in continuous:
            elapsed = req['timestamp'] - start_time
            bucket = int(elapsed / bucket_size)
            if bucket < num_buckets:
                buckets[bucket] += 1
        
        max_in_bucket = max(buckets) if buckets else 1
        
        for i, count in enumerate(buckets):
            t_start = i * bucket_size
            t_end = (i + 1) * bucket_size
            
            # Create bar
            bar_len = int((count / max_in_bucket) * 40)
            bar = "█" * bar_len
            
            print(f"  t={t_start:2d}-{t_end:2d}s: [{bar:40s}] {count:3d} requests")
    
    # Summary stats
    print("\n📊 Summary Statistics:")
    print("─" * 60)
    
    total_requests = len(initial) + len(continuous)
    total_smalls = len([r for r in initial + continuous if r['request_type'] == 'small'])
    total_stragglers = len([r for r in initial + continuous if r['request_type'] == 'straggler'])
    
    avg_small_tokens = sum(meta['small_tokens_range']) / 2
    total_output_tokens = (
        total_smalls * avg_small_tokens + 
        total_stragglers * meta['straggler_tokens']
    )
    
    print(f"Total requests:       {total_requests:,}")
    print(f"  Small:              {total_smalls:,}")
    print(f"  Straggler:          {total_stragglers:,}")
    print(f"\nExpected output tokens: {total_output_tokens:,.0f}")
    print(f"  From smalls:        {total_smalls * avg_small_tokens:,.0f}")
    print(f"  From stragglers:    {total_stragglers * meta['straggler_tokens']:,.0f}")
    
    if meta['continuous_duration'] > 0:
        avg_rate = len(continuous) / meta['continuous_duration']
        print(f"\nContinuous arrival rate: {avg_rate:.2f} req/s")
    
    # Timeline visualization
    print("\n📈 Expected Timeline:")
    print("─" * 60)
    print("\n  Phase 1: Initial Batch Processing")
    print("  │")
    print("  ├─ Small requests complete: ~0.5-1.0s")
    print("  │")
    print("  ├─ Straggler still running...")
    print("  │  (if not migrated: blocks Decode-A queue)")
    print("  │")
    print("  ├─ Migration triggered? (if enabled)")
    print("  │  • KV cache transferred to Decode-B")
    print("  │  • Decode-A freed for new requests")
    print("  │")
    print("  └─ Phase 2: Continuous Requests Begin")
    print("     │")
    print("     ├─ Steady stream of small requests")
    print("     │  • Target: 32-64 active on Decode-A")
    print("     │  • Each completes in ~1s")
    print("     │")
    print("     └─ Straggler completes: ~8-10s (on Decode-B)")
    
    print("\n" + "=" * 80)
    print("Key Observations to Make:")
    print("=" * 80)
    print("\n1. Without migration:")
    print("   - Straggler blocks small requests in Decode-A")
    print("   - Small request latency increases (HOL blocking)")
    print("   - Throughput drops")
    
    print("\n2. With migration to Decode-B:")
    print("   - Straggler moved to Decode-B early")
    print("   - Small requests maintain low latency")
    print("   - Decode-A handles ~32-64 concurrent smalls")
    print("   - Improved p99 latency")
    
    print("\n3. Metrics to track:")
    print("   - Small request latency (mean, p50, p99)")
    print("   - Straggler completion time")
    print("   - Queue depth on Decode-A")
    print("   - Migration overhead (if enabled)")
    print("   - GPU utilization on each process")


def main():
    import sys
    
    workload_file = "experiment_workload.json"
    
    if len(sys.argv) > 1:
        workload_file = sys.argv[1]
    
    try:
        visualize_workload(workload_file)
    except FileNotFoundError:
        print(f"Error: Workload file '{workload_file}' not found")
        print("\nGenerate a workload first:")
        print("  python3 workload_generator.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
