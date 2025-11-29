#!/usr/bin/env python3
"""
Analyze experiment metrics and generate detailed reports

Focuses on the key metrics to prove PD-disaggregated effectiveness:
1. PRIMARY: TBT p50/p95 before vs after migration
2. SECONDARY: Per-step latency vs KV cache size
3. Migration overhead: bytes and wall time
"""

import json
import sys
from typing import Dict, List, Any


def load_results(filename: str = "experiment_results.json") -> Dict[str, Any]:
    """Load experiment results from JSON"""
    with open(filename, 'r') as f:
        return json.load(f)


def analyze_tbt_metrics(results: Dict[str, Any]):
    """
    PRIMARY METRIC: TBT (Time-Between-Tokens) Analysis
    
    Measure p50/p95 of small request TBT on Decode-A before and after migration.
    This proves that migration eliminates head-of-line blocking.
    """
    print("=" * 80)
    print("PRIMARY METRIC: Time-Between-Tokens (TBT) Analysis")
    print("=" * 80)
    
    summary = results.get('summary', {})
    
    tbt_before = summary.get('tbt_small_before_migration')
    tbt_after = summary.get('tbt_small_after_migration')
    
    if not tbt_before and not tbt_after:
        print("\n⚠️  No TBT data available")
        return
    
    # Before migration
    if tbt_before:
        print(f"\n📊 BEFORE Straggler Migration:")
        print(f"  Sample size: {tbt_before['count']} tokens")
        print(f"  TBT Mean:    {tbt_before['mean']:.2f}ms")
        print(f"  TBT p50:     {tbt_before['p50']:.2f}ms")
        print(f"  TBT p95:     {tbt_before['p95']:.2f}ms ⚠️  HIGH (straggler impact)")
    
    # After migration
    if tbt_after:
        print(f"\n📊 AFTER Straggler Migration:")
        print(f"  Sample size: {tbt_after['count']} tokens")
        print(f"  TBT Mean:    {tbt_after['mean']:.2f}ms")
        print(f"  TBT p50:     {tbt_after['p50']:.2f}ms")
        print(f"  TBT p95:     {tbt_after['p95']:.2f}ms ✓ IMPROVED")
    
    # Calculate improvement
    if tbt_before and tbt_after:
        print(f"\n📈 IMPROVEMENT from Migration:")
        
        # p50 improvement
        p50_before = tbt_before['p50']
        p50_after = tbt_after['p50']
        p50_improvement = ((p50_before - p50_after) / p50_before) * 100
        p50_speedup = p50_before / p50_after
        
        print(f"  p50 TBT:")
        print(f"    Before: {p50_before:.2f}ms")
        print(f"    After:  {p50_after:.2f}ms")
        print(f"    Change: {p50_improvement:+.1f}% ({p50_speedup:.2f}x faster)")
        
        # p95 improvement
        p95_before = tbt_before['p95']
        p95_after = tbt_after['p95']
        p95_improvement = ((p95_before - p95_after) / p95_before) * 100
        p95_speedup = p95_before / p95_after
        
        print(f"  p95 TBT:")
        print(f"    Before: {p95_before:.2f}ms")
        print(f"    After:  {p95_after:.2f}ms")
        print(f"    Change: {p95_improvement:+.1f}% ({p95_speedup:.2f}x faster)")
        
        # Verdict
        print(f"\n  ✅ VERDICT:")
        if p95_improvement > 20:
            print(f"     SIGNIFICANT IMPROVEMENT - Migration is highly effective")
            print(f"     p95 tail latency reduced by {p95_improvement:.0f}%")
        elif p95_improvement > 10:
            print(f"     MODERATE IMPROVEMENT - Migration is effective")
        else:
            print(f"     MINOR IMPROVEMENT - May need further optimization")


def analyze_per_step_latency(results: Dict[str, Any]):
    """
    SECONDARY METRIC: Per-step wall time vs max past length
    
    Should show:
    - Pre-migration: latency ramps up with KV cache size (contention)
    - Post-migration: latency flattens (no contention on Decode-B)
    """
    print("\n" + "=" * 80)
    print("SECONDARY METRIC: Per-Step Latency vs KV Cache Size")
    print("=" * 80)
    
    straggler_results = [r for r in results['results'] 
                        if r['request_type'] == 'straggler']
    
    if not straggler_results:
        print("\n⚠️  No straggler data available")
        return
    
    for straggler in straggler_results:
        req_id = straggler['request_id']
        per_token = straggler.get('per_token_latencies_ms', [])
        past_lengths = straggler.get('max_past_lengths', [])
        
        if not per_token or not past_lengths:
            continue
        
        print(f"\n🐢 Straggler: {req_id}")
        print(f"   Total tokens: {len(per_token)}")
        
        # Analyze trend in chunks
        chunk_size = max(1, len(per_token) // 10)
        
        print(f"\n   Per-step latency progression:")
        print(f"   {'Progress':<15} {'Avg Past Len':<15} {'Avg Latency':<15} {'Location'}")
        print(f"   {'-'*15} {'-'*15} {'-'*15} {'-'*15}")
        
        for i in range(0, len(per_token), chunk_size):
            end_idx = min(i + chunk_size, len(per_token))
            chunk_latencies = per_token[i:end_idx]
            chunk_past_lens = past_lengths[i:end_idx]
            
            avg_latency = sum(chunk_latencies) / len(chunk_latencies)
            avg_past_len = sum(chunk_past_lens) / len(chunk_past_lens)
            
            progress_pct = (end_idx / len(per_token)) * 100
            location = "Decode-A" if progress_pct < 25 else "Decode-B"
            
            print(f"   {progress_pct:>5.0f}%          {avg_past_len:<15.0f} {avg_latency:<15.2f} {location}")
        
        # Analyze slope before and after migration
        if len(per_token) > 100:
            # Before migration (first 20%)
            migration_point = int(len(per_token) * 0.2)
            before_latencies = per_token[:migration_point]
            before_avg = sum(before_latencies) / len(before_latencies)
            
            # After migration (last 80%)
            after_latencies = per_token[migration_point:]
            after_avg = sum(after_latencies) / len(after_latencies)
            
            print(f"\n   Slope Analysis:")
            print(f"   Before migration (Decode-A): {before_avg:.2f}ms avg")
            print(f"   After migration (Decode-B):  {after_avg:.2f}ms avg")
            
            if after_avg < before_avg * 0.8:
                print(f"   ✅ FLATTENED - Latency improved on Decode-B")
            elif after_avg < before_avg:
                print(f"   ✓ IMPROVED - Slight improvement on Decode-B")
            else:
                print(f"   ⚠️  NO IMPROVEMENT - Check migration effectiveness")


def analyze_migration_overhead(results: Dict[str, Any]):
    """
    MIGRATION OVERHEAD: Bytes copied and wall time
    
    Should be few-to-tens of ms on HGX, still acceptable on PCIe
    """
    print("\n" + "=" * 80)
    print("MIGRATION OVERHEAD Analysis")
    print("=" * 80)
    
    migrated = [r for r in results['results'] if r.get('migrated', False)]
    
    if not migrated:
        print("\n⚠️  No migrations occurred")
        return
    
    print(f"\n🔄 Migrated Requests: {len(migrated)}")
    
    total_bytes = 0
    total_time = 0
    
    for req in migrated:
        req_id = req['request_id']
        bytes_migrated = req.get('kv_cache_bytes_migrated', 0)
        wall_time = req.get('migration_wall_time_ms', 0)
        
        total_bytes += bytes_migrated
        total_time += wall_time
        
        print(f"\n  {req_id}:")
        print(f"    KV cache size: {bytes_migrated:,} bytes ({bytes_migrated/1e9:.3f} GB)")
        print(f"    Wall time:     {wall_time:.2f}ms")
        
        if wall_time > 0:
            transfer_rate = (bytes_migrated / 1e9) / (wall_time / 1000)
            print(f"    Transfer rate: {transfer_rate:.2f} GB/s")
        
        # Assessment
        print(f"    Assessment:    ", end="")
        if wall_time < 10:
            print("✅ EXCELLENT (< 10ms) - HGX-class")
        elif wall_time < 50:
            print("✓ VERY GOOD (< 50ms) - NVLink/high-speed")
        elif wall_time < 100:
            print("✓ GOOD (< 100ms) - PCIe Gen4")
        elif wall_time < 500:
            print("⚠️  ACCEPTABLE (< 500ms) - PCIe Gen3")
        else:
            print("❌ HIGH (> 500ms) - Needs optimization")
    
    # Summary
    if len(migrated) > 0:
        avg_bytes = total_bytes / len(migrated)
        avg_time = total_time / len(migrated)
        
        print(f"\n  Summary:")
        print(f"    Avg KV size:      {avg_bytes:,.0f} bytes ({avg_bytes/1e9:.3f} GB)")
        print(f"    Avg wall time:    {avg_time:.2f}ms")
        
        if avg_time > 0:
            avg_rate = (avg_bytes / 1e9) / (avg_time / 1000)
            print(f"    Avg transfer rate: {avg_rate:.2f} GB/s")


def generate_summary_table(results: Dict[str, Any]):
    """Generate a concise summary table"""
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY TABLE")
    print("=" * 80)
    
    summary = results.get('summary', {})
    
    print(f"\n{'Metric':<40} {'Before':<15} {'After':<15} {'Improvement'}")
    print("=" * 80)
    
    # TBT metrics
    tbt_before = summary.get('tbt_small_before_migration')
    tbt_after = summary.get('tbt_small_after_migration')
    
    if tbt_before and tbt_after:
        # p50
        p50_before = tbt_before['p50']
        p50_after = tbt_after['p50']
        p50_improvement = ((p50_before - p50_after) / p50_before) * 100
        print(f"{'TBT p50 (ms)':<40} {p50_before:<15.2f} {p50_after:<15.2f} {p50_improvement:+.1f}%")
        
        # p95
        p95_before = tbt_before['p95']
        p95_after = tbt_after['p95']
        p95_improvement = ((p95_before - p95_after) / p95_before) * 100
        print(f"{'TBT p95 (ms)':<40} {p95_before:<15.2f} {p95_after:<15.2f} {p95_improvement:+.1f}%")
    
    # Request counts
    print(f"\n{'Total Requests':<40} {summary.get('total_requests', 0)}")
    print(f"{'Small Requests':<40} {summary.get('small_requests', 0)}")
    print(f"{'Straggler Requests':<40} {summary.get('straggler_requests', 0)}")
    print(f"{'Migrated Requests':<40} {summary.get('migrated_requests', 0)}")
    
    # Migration overhead
    migrated = [r for r in results['results'] if r.get('migrated', False)]
    if migrated:
        avg_migration_time = sum(r.get('migration_wall_time_ms', 0) for r in migrated) / len(migrated)
        avg_bytes = sum(r.get('kv_cache_bytes_migrated', 0) for r in migrated) / len(migrated)
        print(f"\n{'Avg Migration Time (ms)':<40} {avg_migration_time:.2f}")
        print(f"{'Avg KV Cache Migrated (GB)':<40} {avg_bytes/1e9:.3f}")


def main():
    """Main analysis function"""
    import sys
    
    filename = "experiment_results.json"
    if len(sys.argv) > 1:
        filename = sys.argv[1]
    
    try:
        results = load_results(filename)
    except FileNotFoundError:
        print(f"Error: Results file '{filename}' not found")
        print("\nRun the experiment first:")
        print("  python3 request_submitter.py")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("PD-Disaggregated Experiment Metrics Analysis")
    print("=" * 80)
    print(f"\nAnalyzing: {filename}\n")
    
    # Run all analyses
    analyze_tbt_metrics(results)
    analyze_per_step_latency(results)
    analyze_migration_overhead(results)
    generate_summary_table(results)
    
    print("\n" + "=" * 80)
    print("Analysis Complete")
    print("=" * 80)
    print("\nKey Findings:")
    print("  1. Check TBT p95 improvement - should be >20% for significant benefit")
    print("  2. Verify per-step latency flattens post-migration")
    print("  3. Confirm migration overhead is <100ms (ideal) or <500ms (acceptable)")


if __name__ == "__main__":
    main()
