#!/usr/bin/env python3
"""
Compute global metrics and compare runs.

Usage:
    python analysis/compute_metrics.py --runs data/runs/baseline_* data/runs/injected_medium_*
"""

import argparse
import numpy as np
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.orchestrator.metrics import MetricsCollector
from src.common.types import RunManifest


def compute_global_metrics(run_dir: str):
    """Compute global statistics for a run.
    
    Args:
        run_dir: Path to run directory
    
    Returns:
        Dictionary with global metrics
    """
    # Load metrics
    metrics_path = Path(run_dir) / "request_metrics.json"
    metrics = MetricsCollector.load_request_metrics(str(metrics_path))
    
    # Load manifest
    manifest_path = Path(run_dir) / "run_manifest.json"
    manifest = RunManifest.load(str(manifest_path))
    
    # Extract values
    itl_p95_values = [m.itl_p95 for m in metrics]
    itl_p99_values = [m.itl_p99 for m in metrics]
    itl_mean_values = [m.itl_mean for m in metrics]
    e2e_values = [m.e2e_latency for m in metrics]
    ttft_values = [m.ttft for m in metrics]
    
    # Compute global percentiles
    return {
        "run_id": manifest.run_id,
        "run_type": manifest.run_type,
        "num_requests": len(metrics),
        "ttft_p50_ms": np.percentile(ttft_values, 50) * 1000,
        "ttft_p95_ms": np.percentile(ttft_values, 95) * 1000,
        "itl_mean_p50_ms": np.percentile(itl_mean_values, 50) * 1000,
        "itl_p50_ms": np.percentile(itl_p95_values, 50) * 1000,
        "itl_p95_ms": np.percentile(itl_p95_values, 95) * 1000,
        "itl_p99_ms": np.percentile(itl_p99_values, 99) * 1000,
        "e2e_p50_s": np.percentile(e2e_values, 50),
        "e2e_p95_s": np.percentile(e2e_values, 95),
        "e2e_p99_s": np.percentile(e2e_values, 99),
    }


def compare_runs(baseline_stats: dict, injected_stats: dict):
    """Compare baseline and injected runs.
    
    Args:
        baseline_stats: Global metrics from baseline
        injected_stats: Global metrics from injected run
    """
    print("\n" + "="*70)
    print("COMPARISON: Baseline vs Injected")
    print("="*70)
    
    metrics_to_compare = [
        ("TTFT p95", "ttft_p95_ms", "ms"),
        ("ITL p50", "itl_p50_ms", "ms"),
        ("ITL p95", "itl_p95_ms", "ms"),
        ("ITL p99", "itl_p99_ms", "ms"),
        ("E2E p95", "e2e_p95_s", "s"),
        ("E2E p99", "e2e_p99_s", "s"),
    ]
    
    for label, key, unit in metrics_to_compare:
        baseline_val = baseline_stats[key]
        injected_val = injected_stats[key]
        increase = ((injected_val - baseline_val) / baseline_val) * 100
        
        print(f"{label:15s}  Baseline: {baseline_val:8.2f} {unit}  "
              f"Injected: {injected_val:8.2f} {unit}  "
              f"Δ: {increase:+6.1f}%")
    
    print("="*70)
    
    # Highlight key result
    itl_p95_increase = ((injected_stats["itl_p95_ms"] - baseline_stats["itl_p95_ms"]) 
                        / baseline_stats["itl_p95_ms"]) * 100
    
    print(f"\n🎯 Key Result: p95 ITL increased by {itl_p95_increase:+.1f}% under load")
    
    if itl_p95_increase >= 30:
        print("   ✓ SUCCESS: Clear evidence of straggler problem (target: ≥30%)")
    else:
        print("   ⚠ WARNING: Effect weaker than expected. Consider:")
        print("     - Using 'heavy' injector preset")
        print("     - Increasing workload size to 200 requests")
        print("     - Verifying injector is on same GPU as primary decode")


def main():
    parser = argparse.ArgumentParser(description='Compute and compare metrics')
    parser.add_argument(
        '--runs',
        nargs='+',
        required=True,
        help='Paths to run directories (baseline first, then injected)'
    )
    
    args = parser.parse_args()
    
    # Compute stats for each run
    all_stats = []
    for run_dir in args.runs:
        print(f"\nProcessing {run_dir}...")
        stats = compute_global_metrics(run_dir)
        all_stats.append(stats)
        
        # Print individual run summary
        print(f"\n{stats['run_type'].upper()} ({stats['run_id']})")
        print(f"  TTFT p95:  {stats['ttft_p95_ms']:.1f} ms")
        print(f"  ITL p95:   {stats['itl_p95_ms']:.1f} ms")
        print(f"  ITL p99:   {stats['itl_p99_ms']:.1f} ms")
        print(f"  E2E p95:   {stats['e2e_p95_s']:.2f} s")
    
    # If we have baseline + injected, compare them
    if len(all_stats) >= 2:
        baseline = next((s for s in all_stats if s['run_type'] == 'baseline'), None)
        injected = next((s for s in all_stats if 'injected' in s['run_type']), None)
        
        if baseline and injected:
            compare_runs(baseline, injected)


if __name__ == '__main__':
    main()
