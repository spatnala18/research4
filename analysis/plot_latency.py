#!/usr/bin/env python3
"""
Generate visualizations for experiment results.

Usage:
    python analysis/plot_latency.py --baseline data/runs/baseline_* --injected data/runs/injected_medium_*
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.orchestrator.metrics import MetricsCollector
from src.common.types import RunManifest

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def plot_itl_cdf(baseline_dir: str, injected_dir: str, output_path: str):
    """Plot CDF of inter-token latency p95 values.
    
    Args:
        baseline_dir: Path to baseline run directory
        injected_dir: Path to injected run directory
        output_path: Where to save plot
    """
    # Load metrics
    baseline_metrics = MetricsCollector.load_request_metrics(
        str(Path(baseline_dir) / "request_metrics.json")
    )
    injected_metrics = MetricsCollector.load_request_metrics(
        str(Path(injected_dir) / "request_metrics.json")
    )
    
    # Extract p95 ITL values
    baseline_itl = np.array([m.itl_p95 * 1000 for m in baseline_metrics])  # Convert to ms
    injected_itl = np.array([m.itl_p95 * 1000 for m in injected_metrics])
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Plot CDFs
    ax.hist(baseline_itl, bins=50, cumulative=True, density=True, 
            alpha=0.6, label='Baseline', color='blue', histtype='step', linewidth=2)
    ax.hist(injected_itl, bins=50, cumulative=True, density=True,
            alpha=0.6, label='With Load Injection', color='red', histtype='step', linewidth=2)
    
    ax.set_xlabel('Inter-Token Latency p95 (ms)', fontsize=12)
    ax.set_ylabel('CDF', fontsize=12)
    ax.set_title('CDF of Per-Request ITL p95: Baseline vs Injected', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved ITL CDF to {output_path}")
    plt.close()


def plot_e2e_cdf(baseline_dir: str, injected_dir: str, output_path: str):
    """Plot CDF of end-to-end latency.
    
    Args:
        baseline_dir: Path to baseline run directory
        injected_dir: Path to injected run directory
        output_path: Where to save plot
    """
    # Load metrics
    baseline_metrics = MetricsCollector.load_request_metrics(
        str(Path(baseline_dir) / "request_metrics.json")
    )
    injected_metrics = MetricsCollector.load_request_metrics(
        str(Path(injected_dir) / "request_metrics.json")
    )
    
    # Extract E2E values
    baseline_e2e = np.array([m.e2e_latency for m in baseline_metrics])
    injected_e2e = np.array([m.e2e_latency for m in injected_metrics])
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Plot CDFs
    ax.hist(baseline_e2e, bins=50, cumulative=True, density=True,
            alpha=0.6, label='Baseline', color='blue', histtype='step', linewidth=2)
    ax.hist(injected_e2e, bins=50, cumulative=True, density=True,
            alpha=0.6, label='With Load Injection', color='red', histtype='step', linewidth=2)
    
    ax.set_xlabel('End-to-End Latency (seconds)', fontsize=12)
    ax.set_ylabel('CDF', fontsize=12)
    ax.set_title('CDF of End-to-End Latency: Baseline vs Injected', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved E2E CDF to {output_path}")
    plt.close()


def plot_boxplot_comparison(baseline_dir: str, injected_dir: str, output_path: str):
    """Plot boxplot comparing normal vs straggler trigger requests.
    
    Args:
        baseline_dir: Path to baseline run directory
        injected_dir: Path to injected run directory
        output_path: Where to save plot
    """
    # Load metrics
    baseline_metrics = MetricsCollector.load_request_metrics(
        str(Path(baseline_dir) / "request_metrics.json")
    )
    injected_metrics = MetricsCollector.load_request_metrics(
        str(Path(injected_dir) / "request_metrics.json")
    )
    
    # Separate by trigger status
    baseline_normal = [m.itl_p95 * 1000 for m in baseline_metrics if not m.is_straggler_trigger]
    baseline_trigger = [m.itl_p95 * 1000 for m in baseline_metrics if m.is_straggler_trigger]
    injected_normal = [m.itl_p95 * 1000 for m in injected_metrics if not m.is_straggler_trigger]
    injected_trigger = [m.itl_p95 * 1000 for m in injected_metrics if m.is_straggler_trigger]
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    data = [baseline_normal, baseline_trigger, injected_normal, injected_trigger]
    labels = ['Baseline\nNormal', 'Baseline\nTrigger', 'Injected\nNormal', 'Injected\nTrigger']
    colors = ['lightblue', 'lightcoral', 'blue', 'red']
    
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False)
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax.set_ylabel('ITL p95 (ms)', fontsize=12)
    ax.set_title('ITL p95 Distribution: Normal vs Straggler Triggers', fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved boxplot to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate visualizations')
    parser.add_argument('--baseline', required=True, help='Path to baseline run directory')
    parser.add_argument('--injected', required=True, help='Path to injected run directory')
    parser.add_argument('--output-dir', default='data/analysis', help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating visualizations...")
    
    # Generate plots
    plot_itl_cdf(
        args.baseline,
        args.injected,
        str(output_dir / "itl_cdf_comparison.png")
    )
    
    plot_e2e_cdf(
        args.baseline,
        args.injected,
        str(output_dir / "e2e_cdf_comparison.png")
    )
    
    plot_boxplot_comparison(
        args.baseline,
        args.injected,
        str(output_dir / "itl_boxplot_comparison.png")
    )
    
    print(f"\n✓ All plots saved to {output_dir}")


if __name__ == '__main__':
    main()
