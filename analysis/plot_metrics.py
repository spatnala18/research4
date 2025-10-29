#!/usr/bin/env python3
"""
Metrics Visualization Script

Generates plots from metrics CSV files:
- TTFT distribution per GPU
- TPOT distribution per GPU
- E2E latency comparison
- GPU memory utilization over time
- GPU compute utilization over time

Usage:
    python analysis/plot_metrics.py --requests metrics/test3_requests.csv --gpu metrics/test3_gpu.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import numpy as np


def plot_request_metrics(csv_path: str, output_dir: str = "plots"):
    """Plot request-level metrics (TTFT, TPOT, E2E latency)"""
    
    df = pd.read_csv(csv_path)
    
    if len(df) == 0:
        print(f"No data in {csv_path}")
        return
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get unique GPUs
    gpus = df['gpu_id'].unique()
    
    # 1. TTFT Distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Time To First Token (TTFT) Distribution', fontsize=14, fontweight='bold')
    
    metrics = ['ttft_ms', 'tpot_ms', 'e2e_latency_ms']
    titles = ['TTFT (ms)', 'TPOT (ms)', 'E2E Latency (ms)']
    
    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]
        
        # Filter out NaN values
        valid_df = df[df[metric].notna()]
        
        if len(valid_df) == 0:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            continue
        
        # Box plot per GPU
        data_by_gpu = [valid_df[valid_df['gpu_id'] == gpu][metric].values for gpu in gpus]
        
        bp = ax.boxplot(data_by_gpu, labels=gpus, patch_artist=True)
        
        # Color boxes
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow']
        for patch, color in zip(bp['boxes'], colors[:len(gpus)]):
            patch.set_facecolor(color)
        
        ax.set_xlabel('GPU')
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plot_path = Path(output_dir) / f"{Path(csv_path).stem}_request_metrics.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()
    
    # 2. E2E Latency Timeline
    fig, ax = plt.subplots(figsize=(12, 5))
    
    for gpu in gpus:
        gpu_df = df[df['gpu_id'] == gpu]
        # Use start_time as x-axis (relative to first request)
        if len(gpu_df) > 0:
            relative_time = gpu_df['start_time'] - df['start_time'].min()
            ax.scatter(relative_time, gpu_df['e2e_latency_ms'], label=gpu, s=100, alpha=0.7)
    
    ax.set_xlabel('Time from first request (s)')
    ax.set_ylabel('E2E Latency (ms)')
    ax.set_title('End-to-End Latency Timeline', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = Path(output_dir) / f"{Path(csv_path).stem}_latency_timeline.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()
    
    # 3. Summary Statistics Table
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('tight')
    ax.axis('off')
    
    # Compute statistics per GPU
    stats_data = []
    for gpu in gpus:
        gpu_df = df[df['gpu_id'] == gpu]
        
        stats_data.append([
            gpu,
            len(gpu_df),
            f"{gpu_df['ttft_ms'].mean():.2f}" if not gpu_df['ttft_ms'].isna().all() else "N/A",
            f"{gpu_df['ttft_ms'].std():.2f}" if not gpu_df['ttft_ms'].isna().all() else "N/A",
            f"{gpu_df['tpot_ms'].mean():.2f}" if not gpu_df['tpot_ms'].isna().all() else "N/A",
            f"{gpu_df['tpot_ms'].std():.2f}" if not gpu_df['tpot_ms'].isna().all() else "N/A",
            f"{gpu_df['e2e_latency_ms'].mean():.2f}",
            f"{gpu_df['e2e_latency_ms'].std():.2f}",
        ])
    
    table = ax.table(
        cellText=stats_data,
        colLabels=['GPU', 'Requests', 'TTFT μ', 'TTFT σ', 'TPOT μ', 'TPOT σ', 'E2E μ', 'E2E σ'],
        cellLoc='center',
        loc='center',
        colWidths=[0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(8):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(stats_data) + 1):
        for j in range(8):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.title('Summary Statistics', fontsize=14, fontweight='bold', pad=20)
    
    plot_path = Path(output_dir) / f"{Path(csv_path).stem}_stats_table.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()


def plot_gpu_metrics(csv_path: str, output_dir: str = "plots"):
    """Plot GPU-level metrics (memory, utilization)"""
    
    df = pd.read_csv(csv_path)
    
    if len(df) == 0:
        print(f"No data in {csv_path}")
        return
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Convert timestamp to relative time
    df['time_relative'] = df['timestamp'] - df['timestamp'].min()
    
    # Get unique GPUs
    gpus = df['gpu_id'].unique()
    
    # Filter out unused GPUs (0 memory)
    active_gpus = []
    for gpu in gpus:
        if df[df['gpu_id'] == gpu]['memory_used_mb'].max() > 0:
            active_gpus.append(gpu)
    
    if len(active_gpus) == 0:
        print("No active GPUs found")
        return
    
    # 1. Memory Utilization Over Time
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Memory usage
    ax = axes[0]
    for gpu in active_gpus:
        gpu_df = df[df['gpu_id'] == gpu]
        ax.plot(gpu_df['time_relative'], gpu_df['memory_used_mb'], 
                label=f'GPU {gpu}', marker='o', markersize=4, linewidth=2)
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Memory Used (MB)')
    ax.set_title('GPU Memory Usage Over Time', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # GPU utilization
    ax = axes[1]
    for gpu in active_gpus:
        gpu_df = df[df['gpu_id'] == gpu]
        ax.plot(gpu_df['time_relative'], gpu_df['gpu_utilization_pct'], 
                label=f'GPU {gpu}', marker='s', markersize=4, linewidth=2)
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('GPU Utilization (%)')
    ax.set_title('GPU Compute Utilization Over Time', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([-5, 105])
    
    plt.tight_layout()
    plot_path = Path(output_dir) / f"{Path(csv_path).stem}_gpu_timeline.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()
    
    # 2. Average utilization per GPU
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Memory utilization
    ax = axes[0]
    avg_mem = [df[df['gpu_id'] == gpu]['memory_utilization_pct'].mean() for gpu in active_gpus]
    bars = ax.bar([f'GPU {gpu}' for gpu in active_gpus], avg_mem, color='steelblue', alpha=0.7)
    ax.set_ylabel('Memory Utilization (%)')
    ax.set_title('Average Memory Utilization', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars, avg_mem):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # GPU utilization
    ax = axes[1]
    avg_gpu = [df[df['gpu_id'] == gpu]['gpu_utilization_pct'].mean() for gpu in active_gpus]
    bars = ax.bar([f'GPU {gpu}' for gpu in active_gpus], avg_gpu, color='coral', alpha=0.7)
    ax.set_ylabel('GPU Utilization (%)')
    ax.set_title('Average GPU Compute Utilization', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars, avg_gpu):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plot_path = Path(output_dir) / f"{Path(csv_path).stem}_gpu_avg.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot metrics from CSV files')
    parser.add_argument('--requests', type=str, help='Path to requests CSV file')
    parser.add_argument('--gpu', type=str, help='Path to GPU metrics CSV file')
    parser.add_argument('--output', type=str, default='plots', help='Output directory for plots')
    parser.add_argument('--all', action='store_true', help='Process all metrics files in metrics/ directory')
    
    args = parser.parse_args()
    
    if args.all:
        # Process all files in metrics directory
        metrics_dir = Path('metrics')
        if not metrics_dir.exists():
            print("metrics/ directory not found")
            return
        
        request_files = sorted(metrics_dir.glob('*requests.csv'))
        gpu_files = sorted(metrics_dir.glob('*gpu.csv'))
        
        print(f"Found {len(request_files)} request files and {len(gpu_files)} GPU files")
        
        for req_file in request_files:
            print(f"\nProcessing {req_file.name}...")
            plot_request_metrics(str(req_file), args.output)
        
        for gpu_file in gpu_files:
            print(f"\nProcessing {gpu_file.name}...")
            plot_gpu_metrics(str(gpu_file), args.output)
    
    else:
        if args.requests:
            print(f"Plotting request metrics from {args.requests}...")
            plot_request_metrics(args.requests, args.output)
        
        if args.gpu:
            print(f"Plotting GPU metrics from {args.gpu}...")
            plot_gpu_metrics(args.gpu, args.output)
        
        if not args.requests and not args.gpu:
            print("Please provide --requests and/or --gpu, or use --all")
            parser.print_help()
            return
    
    print(f"\n✓ All plots saved to {args.output}/")


if __name__ == "__main__":
    main()
