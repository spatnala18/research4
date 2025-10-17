"""
Quick analysis script to visualize metrics from inference runs.

Usage:
    python scripts/analyze_run.py experiments/runs/20251011_182928
"""

import json
import sys
from pathlib import Path
import pandas as pd


def analyze_run(run_dir: Path):
    """Analyze a single inference run."""
    print(f"\n{'='*80}")
    print(f"Analyzing run: {run_dir.name}")
    print(f"{'='*80}\n")
    
    # Load results
    with open(run_dir / "results.json") as f:
        results = json.load(f)
    
    # Load stats
    with open(run_dir / "stats.json") as f:
        stats = json.load(f)
    
    # Load GPU snapshots
    with open(run_dir / "gpu_snapshots.json") as f:
        snapshots = json.load(f)
    
    # Print summary
    print("=== Inference Statistics ===")
    print(f"Model: {stats['model_name']}")
    print(f"Total requests: {stats['total_requests']}")
    print(f"Total tokens: {stats['total_prompt_tokens'] + stats['total_generated_tokens']}")
    print(f"  - Prompt: {stats['total_prompt_tokens']}")
    print(f"  - Generated: {stats['total_generated_tokens']}")
    print(f"Avg latency: {stats['avg_latency_ms']:.2f}ms")
    print(f"Avg throughput: {stats['avg_throughput_tps']:.1f} tokens/sec")
    
    # Per-request stats
    df = pd.DataFrame(results)
    print("\n=== Per-Request Statistics ===")
    print(df[["num_prompt_tokens", "num_generated_tokens", "latency_ms", "tokens_per_second"]].describe())
    
    # GPU memory usage
    print("\n=== GPU Memory Usage ===")
    for label, metrics in snapshots.items():
        gpu0 = metrics[0]  # First GPU
        print(f"{label:20s}: {gpu0['memory_used_mb']/1024:.1f} GB / {gpu0['memory_total_mb']/1024:.1f} GB "
              f"({gpu0['memory_pct']:.1f}%)")
    
    # Load GPU history if available
    history_file = run_dir / "gpu_history.json"
    if history_file.exists():
        with open(history_file) as f:
            history = json.load(f)
        
        print(f"\n=== GPU Monitoring ===")
        print(f"Samples collected: {len(history)}")
        
        # Extract GPU0 metrics over time
        gpu0_util = [sample[0]['utilization_pct'] for sample in history]
        gpu0_mem = [sample[0]['memory_pct'] for sample in history]
        
        print(f"GPU0 utilization: min={min(gpu0_util):.1f}% max={max(gpu0_util):.1f}% avg={sum(gpu0_util)/len(gpu0_util):.1f}%")
        print(f"GPU0 memory: min={min(gpu0_mem):.1f}% max={max(gpu0_mem):.1f}% avg={sum(gpu0_mem)/len(gpu0_mem):.1f}%")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/analyze_run.py <run_directory>")
        print("\nExample:")
        print("  python scripts/analyze_run.py experiments/runs/20251011_182928")
        sys.exit(1)
    
    run_dir = Path(sys.argv[1])
    if not run_dir.exists():
        print(f"Error: Directory not found: {run_dir}")
        sys.exit(1)
    
    analyze_run(run_dir)


if __name__ == "__main__":
    main()
