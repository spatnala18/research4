#!/usr/bin/env python3
"""
Request Load Visualization with Matplotlib Plots

Generates graphical plots showing request arrival patterns, active requests, 
queue depth, and throughput over time for PD-disaggregated experiments.
Saves all plots to the /plots directory.
"""

import json
import argparse
from typing import List, Dict, Any
from dataclasses import dataclass
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np


@dataclass
class TimePoint:
    """Point in time with request metrics"""
    time: float
    arrived: int
    active: int
    completed: int
    decode_a_active: int
    decode_b_active: int
    prefill_active: int


def load_results(filename: str) -> Dict[str, Any]:
    """Load experiment results"""
    with open(filename, 'r') as f:
        return json.load(f)


def create_timeline(results: Dict[str, Any], resolution: float = 0.1) -> List[TimePoint]:
    """
    Create timeline of request load
    
    Args:
        results: Experiment results dictionary
        resolution: Time resolution in seconds (smaller = more detailed)
    """
    requests = results.get('results', [])
    if not requests:
        return []
    
    # Find time bounds
    min_time = min(r['submitted_time'] for r in requests)
    completion_times = []
    for r in requests:
        completion = r['submitted_time'] + r['total_latency']
        completion_times.append(completion)
    
    max_time = max(completion_times)
    duration = max_time - min_time
    
    # Create time points
    num_points = int(duration / resolution) + 1
    timeline = []
    
    for i in range(num_points):
        current_time = min_time + i * resolution
        
        # Count metrics at this time
        arrived = sum(1 for r in requests if r['submitted_time'] <= current_time)
        
        # Calculate completion times
        completed = 0
        for r in requests:
            completion = r['submitted_time'] + r['total_latency']
            if completion <= current_time:
                completed += 1
        
        active = arrived - completed
        
        # Count by stage
        decode_a_active = 0
        decode_b_active = 0
        prefill_active = 0
        
        for req in requests:
            arrival = req['submitted_time']
            completion = arrival + req['total_latency']
            
            if arrival <= current_time < completion:
                prefill_time = req['prefill_latency']
                prefill_end = arrival + prefill_time
                
                if current_time < prefill_end:
                    prefill_active += 1
                else:
                    decoded_on = req.get('decoded_on', 'decode_a')
                    if decoded_on == 'decode_a':
                        decode_a_active += 1
                    elif decoded_on == 'decode_b':
                        decode_b_active += 1
        
        timeline.append(TimePoint(
            time=current_time - min_time,
            arrived=arrived,
            active=active,
            completed=completed,
            decode_a_active=decode_a_active,
            decode_b_active=decode_b_active,
            prefill_active=prefill_active
        ))
    
    return timeline


def plot_total_active_requests(timeline: List[TimePoint], output_dir: Path, 
                                results: Dict[str, Any]):
    """Plot total active requests over time"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    times = [t.time for t in timeline]
    active = [t.active for t in timeline]
    
    ax.plot(times, active, linewidth=2, color='#2E86AB', label='Total Active')
    ax.fill_between(times, active, alpha=0.3, color='#2E86AB')
    
    # Mark migration point if available
    migration_time = results.get('summary', {}).get('straggler_migration_time')
    if migration_time is not None:
        ax.axvline(x=migration_time, color='red', linestyle='--', 
                   linewidth=2, label=f'Migration ({migration_time:.2f}s)')
    
    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Active Requests', fontsize=12)
    ax.set_title('Total Active Requests Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=10)
    
    # Add statistics box
    max_active = max(active)
    avg_active = sum(active) / len(active)
    stats_text = f'Max: {max_active}\nAvg: {avg_active:.1f}'
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'total_active_requests.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: total_active_requests.png")


def plot_stacked_by_stage(timeline: List[TimePoint], output_dir: Path, 
                          results: Dict[str, Any]):
    """Plot stacked area chart by stage"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    times = [t.time for t in timeline]
    prefill = np.array([t.prefill_active for t in timeline])
    decode_a = np.array([t.decode_a_active for t in timeline])
    decode_b = np.array([t.decode_b_active for t in timeline])
    
    # Stacked area plot
    ax.fill_between(times, 0, prefill, 
                     label='Prefill', alpha=0.8, color='#A23B72')
    ax.fill_between(times, prefill, prefill + decode_a, 
                     label='Decode-A', alpha=0.8, color='#F18F01')
    ax.fill_between(times, prefill + decode_a, prefill + decode_a + decode_b, 
                     label='Decode-B', alpha=0.8, color='#C73E1D')
    
    # Mark migration point
    migration_time = results.get('summary', {}).get('straggler_migration_time')
    if migration_time is not None:
        ax.axvline(x=migration_time, color='black', linestyle='--', 
                   linewidth=2, alpha=0.7, label=f'Migration')
    
    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Active Requests', fontsize=12)
    ax.set_title('Active Requests by Stage (Stacked)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.legend(fontsize=10, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'active_by_stage_stacked.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: active_by_stage_stacked.png")


def plot_decode_comparison(timeline: List[TimePoint], output_dir: Path, 
                           results: Dict[str, Any]):
    """Plot Decode-A vs Decode-B load comparison"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    times = [t.time for t in timeline]
    decode_a = [t.decode_a_active for t in timeline]
    decode_b = [t.decode_b_active for t in timeline]
    
    # Decode-A
    ax1.plot(times, decode_a, linewidth=2, color='#F18F01', label='Decode-A')
    ax1.fill_between(times, decode_a, alpha=0.3, color='#F18F01')
    ax1.set_ylabel('Active Requests', fontsize=12)
    ax1.set_title('Decode-A Load', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10)
    
    # Add stats
    max_a = max(decode_a) if decode_a else 0
    avg_a = sum(decode_a) / len(decode_a) if decode_a else 0
    stats_text = f'Max: {max_a}\nAvg: {avg_a:.1f}'
    ax1.text(0.98, 0.97, stats_text, transform=ax1.transAxes,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)
    
    # Decode-B
    ax2.plot(times, decode_b, linewidth=2, color='#C73E1D', label='Decode-B (Rescue)')
    ax2.fill_between(times, decode_b, alpha=0.3, color='#C73E1D')
    ax2.set_xlabel('Time (seconds)', fontsize=12)
    ax2.set_ylabel('Active Requests', fontsize=12)
    ax2.set_title('Decode-B Load (Rescue)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=10)
    
    # Add stats
    max_b = max(decode_b) if decode_b else 0
    avg_b = sum(decode_b) / len(decode_b) if decode_b else 0
    stats_text = f'Max: {max_b}\nAvg: {avg_b:.1f}'
    ax2.text(0.98, 0.97, stats_text, transform=ax2.transAxes,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)
    
    # Mark migration on both
    migration_time = results.get('summary', {}).get('straggler_migration_time')
    if migration_time is not None:
        for ax in [ax1, ax2]:
            ax.axvline(x=migration_time, color='red', linestyle='--', 
                      linewidth=2, alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'decode_a_vs_decode_b.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: decode_a_vs_decode_b.png")


def plot_arrival_pattern(timeline: List[TimePoint], output_dir: Path, 
                         results: Dict[str, Any]):
    """Plot request arrival pattern"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    times = [t.time for t in timeline]
    arrived = [t.arrived for t in timeline]
    
    # Cumulative arrivals
    ax1.plot(times, arrived, linewidth=2, color='#2E86AB', label='Cumulative Arrivals')
    ax1.fill_between(times, arrived, alpha=0.3, color='#2E86AB')
    ax1.set_ylabel('Cumulative Requests', fontsize=12)
    ax1.set_title('Cumulative Request Arrivals', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10)
    
    # Calculate arrival rate
    window_size = 10
    arrival_rates = []
    
    for i in range(len(timeline)):
        start_idx = max(0, i - window_size)
        if i > 0:
            arrivals_in_window = timeline[i].arrived - timeline[start_idx].arrived
            time_window = timeline[i].time - timeline[start_idx].time
            rate = arrivals_in_window / time_window if time_window > 0 else 0
            arrival_rates.append(rate)
        else:
            arrival_rates.append(0)
    
    # Arrival rate
    ax2.plot(times, arrival_rates, linewidth=2, color='#06A77D', label='Arrival Rate')
    ax2.fill_between(times, arrival_rates, alpha=0.3, color='#06A77D')
    ax2.set_xlabel('Time (seconds)', fontsize=12)
    ax2.set_ylabel('Requests / Second', fontsize=12)
    ax2.set_title('Request Arrival Rate (Moving Average)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=10)
    
    # Add stats
    max_rate = max(arrival_rates) if arrival_rates else 0
    avg_rate = sum(arrival_rates) / len(arrival_rates) if arrival_rates else 0
    stats_text = f'Max: {max_rate:.1f} req/s\nAvg: {avg_rate:.1f} req/s'
    ax2.text(0.98, 0.97, stats_text, transform=ax2.transAxes,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'arrival_pattern.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: arrival_pattern.png")


def plot_comprehensive_dashboard(timeline: List[TimePoint], output_dir: Path, 
                                 results: Dict[str, Any]):
    """Create comprehensive dashboard with all metrics"""
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    times = [t.time for t in timeline]
    migration_time = results.get('summary', {}).get('straggler_migration_time')
    
    # 1. Total Active Requests
    ax1 = fig.add_subplot(gs[0, :])
    active = [t.active for t in timeline]
    ax1.plot(times, active, linewidth=2, color='#2E86AB')
    ax1.fill_between(times, active, alpha=0.3, color='#2E86AB')
    if migration_time:
        ax1.axvline(x=migration_time, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax1.set_ylabel('Active Requests', fontsize=10)
    ax1.set_title('Total Active Requests', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Stacked by Stage
    ax2 = fig.add_subplot(gs[1, :])
    prefill = np.array([t.prefill_active for t in timeline])
    decode_a = np.array([t.decode_a_active for t in timeline])
    decode_b = np.array([t.decode_b_active for t in timeline])
    
    ax2.fill_between(times, 0, prefill, label='Prefill', alpha=0.8, color='#A23B72')
    ax2.fill_between(times, prefill, prefill + decode_a, label='Decode-A', alpha=0.8, color='#F18F01')
    ax2.fill_between(times, prefill + decode_a, prefill + decode_a + decode_b, label='Decode-B', alpha=0.8, color='#C73E1D')
    if migration_time:
        ax2.axvline(x=migration_time, color='black', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_ylabel('Active Requests', fontsize=10)
    ax2.set_title('Active Requests by Stage', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9, loc='upper right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Decode-A Load
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(times, decode_a, linewidth=2, color='#F18F01')
    ax3.fill_between(times, decode_a, alpha=0.3, color='#F18F01')
    if migration_time:
        ax3.axvline(x=migration_time, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax3.set_xlabel('Time (seconds)', fontsize=10)
    ax3.set_ylabel('Active Requests', fontsize=10)
    ax3.set_title('Decode-A Load', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Decode-B Load
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.plot(times, decode_b, linewidth=2, color='#C73E1D')
    ax4.fill_between(times, decode_b, alpha=0.3, color='#C73E1D')
    if migration_time:
        ax4.axvline(x=migration_time, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax4.set_xlabel('Time (seconds)', fontsize=10)
    ax4.set_ylabel('Active Requests', fontsize=10)
    ax4.set_title('Decode-B Load (Rescue)', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # Main title
    fig.suptitle('PD-Disaggregated Request Load Dashboard', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(output_dir / 'comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: comprehensive_dashboard.png")


def plot_load_distribution(timeline: List[TimePoint], output_dir: Path, 
                           results: Dict[str, Any]):
    """Plot load distribution statistics"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    # Data
    prefill = [t.prefill_active for t in timeline]
    decode_a = [t.decode_a_active for t in timeline]
    decode_b = [t.decode_b_active for t in timeline]
    active = [t.active for t in timeline]
    
    # 1. Histogram of active requests
    ax1.hist(active, bins=20, color='#2E86AB', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Active Requests', fontsize=10)
    ax1.set_ylabel('Frequency', fontsize=10)
    ax1.set_title('Distribution of Active Requests', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Pie chart of stage distribution
    total_prefill = sum(prefill)
    total_decode_a = sum(decode_a)
    total_decode_b = sum(decode_b)
    
    sizes = [total_prefill, total_decode_a, total_decode_b]
    labels = ['Prefill', 'Decode-A', 'Decode-B']
    colors = ['#A23B72', '#F18F01', '#C73E1D']
    
    # Filter out zero values
    sizes_filtered = [s for s in sizes if s > 0]
    labels_filtered = [l for l, s in zip(labels, sizes) if s > 0]
    colors_filtered = [c for c, s in zip(colors, sizes) if s > 0]
    
    if sizes_filtered:
        ax2.pie(sizes_filtered, labels=labels_filtered, colors=colors_filtered, autopct='%1.1f%%',
                startangle=90, textprops={'fontsize': 10})
    ax2.set_title('Load Distribution by Stage', fontsize=11, fontweight='bold')
    
    # 3. Box plot of load by stage
    data_for_box = [prefill, decode_a, decode_b]
    bp = ax3.boxplot(data_for_box, labels=['Prefill', 'Decode-A', 'Decode-B'],
                     patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax3.set_ylabel('Active Requests', fontsize=10)
    ax3.set_title('Load Distribution (Box Plot)', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Statistics table
    ax4.axis('off')
    
    stats_data = [
        ['Metric', 'Prefill', 'Decode-A', 'Decode-B'],
        ['Min', f"{min(prefill)}", f"{min(decode_a)}", f"{min(decode_b)}"],
        ['Max', f"{max(prefill)}", f"{max(decode_a)}", f"{max(decode_b)}"],
        ['Mean', f"{np.mean(prefill):.1f}", f"{np.mean(decode_a):.1f}", f"{np.mean(decode_b):.1f}"],
        ['Median', f"{np.median(prefill):.1f}", f"{np.median(decode_a):.1f}", f"{np.median(decode_b):.1f}"],
        ['Std Dev', f"{np.std(prefill):.1f}", f"{np.std(decode_a):.1f}", f"{np.std(decode_b):.1f}"],
    ]
    
    table = ax4.table(cellText=stats_data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#E0E0E0')
        table[(0, i)].set_text_props(weight='bold')
    
    ax4.set_title('Load Statistics', fontsize=11, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'load_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: load_distribution.png")


def generate_summary_report(timeline: List[TimePoint], results: Dict[str, Any], 
                            output_dir: Path):
    """Generate text summary report"""
    report_path = output_dir / 'load_analysis_report.txt'
    
    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("REQUEST LOAD ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")
        
        # Overall statistics
        total_requests = results.get('summary', {}).get('total_requests', len(results.get('results', [])))
        duration = timeline[-1].time
        
        f.write("Overall Statistics:\n")
        f.write(f"  Total requests: {total_requests}\n")
        f.write(f"  Duration: {duration:.2f}s\n")
        f.write(f"  Average throughput: {total_requests/duration:.2f} req/s\n\n")
        
        # Active request statistics
        active_counts = [t.active for t in timeline]
        f.write("Concurrent Active Requests:\n")
        f.write(f"  Min: {min(active_counts)}\n")
        f.write(f"  Max: {max(active_counts)}\n")
        f.write(f"  Avg: {sum(active_counts)/len(active_counts):.1f}\n")
        f.write(f"  Median: {np.median(active_counts):.1f}\n")
        f.write(f"  Std Dev: {np.std(active_counts):.1f}\n\n")
        
        # By stage
        prefill_counts = [t.prefill_active for t in timeline]
        decode_a_counts = [t.decode_a_active for t in timeline]
        decode_b_counts = [t.decode_b_active for t in timeline]
        
        f.write("Active by Stage (averages):\n")
        f.write(f"  Prefill:  {np.mean(prefill_counts):.1f} (σ={np.std(prefill_counts):.1f})\n")
        f.write(f"  Decode-A: {np.mean(decode_a_counts):.1f} (σ={np.std(decode_a_counts):.1f})\n")
        f.write(f"  Decode-B: {np.mean(decode_b_counts):.1f} (σ={np.std(decode_b_counts):.1f})\n\n")
        
        # Load distribution
        total_load = sum(active_counts)
        if total_load > 0:
            prefill_pct = (sum(prefill_counts) / total_load * 100)
            decode_a_pct = (sum(decode_a_counts) / total_load * 100)
            decode_b_pct = (sum(decode_b_counts) / total_load * 100)
            
            f.write("Load Distribution:\n")
            f.write(f"  Prefill:  {prefill_pct:.1f}%\n")
            f.write(f"  Decode-A: {decode_a_pct:.1f}%\n")
            f.write(f"  Decode-B: {decode_b_pct:.1f}%\n\n")
        
        # Migration impact
        migration_time = results.get('summary', {}).get('straggler_migration_time')
        if migration_time is not None:
            before_idx = int((migration_time / duration) * len(timeline))
            after_idx = min(before_idx + 100, len(timeline))
            
            if before_idx > 0 and after_idx < len(timeline):
                before_avg = sum(t.decode_a_active for t in timeline[:before_idx]) / before_idx
                after_avg = sum(t.decode_a_active for t in timeline[before_idx:after_idx]) / (after_idx - before_idx)
                
                f.write("Migration Impact on Decode-A:\n")
                f.write(f"  Migration time: {migration_time:.2f}s\n")
                f.write(f"  Decode-A active before: {before_avg:.1f}\n")
                f.write(f"  Decode-A active after:  {after_avg:.1f}\n")
                f.write(f"  Change: {after_avg - before_avg:+.1f} ({(after_avg/before_avg - 1)*100:+.1f}%)\n\n")
        
        # Peak load times
        max_active = max(active_counts)
        peak_times = [t.time for t in timeline if t.active == max_active]
        
        f.write("Peak Load:\n")
        f.write(f"  Peak active: {max_active} requests\n")
        f.write(f"  Peak times: {len(peak_times)} samples\n")
        if peak_times:
            f.write(f"  First peak at: {peak_times[0]:.1f}s\n")
            f.write(f"  Last peak at: {peak_times[-1]:.1f}s\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"  ✓ Saved: load_analysis_report.txt")


def visualize_request_load(results_file: str, resolution: float = 0.1, 
                           output_dir: str = None):
    """Main visualization function"""
    
    print("\n" + "="*80)
    print("REQUEST LOAD VISUALIZATION - GENERATING PLOTS")
    print("="*80)
    
    # Setup output directory
    if output_dir is None:
        output_dir = Path('plots')
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"\nOutput directory: {output_dir.absolute()}")
    
    # Load data
    print(f"\nLoading results from: {results_file}")
    results = load_results(results_file)
    
    # Create timeline
    print(f"Generating timeline (resolution: {resolution}s)...")
    timeline = create_timeline(results, resolution)
    
    if not timeline:
        print("Error: No timeline data generated")
        return
    
    print(f"Timeline created: {len(timeline)} points over {timeline[-1].time:.1f}s")
    
    # Generate all plots
    print("\nGenerating plots...")
    
    plot_total_active_requests(timeline, output_dir, results)
    plot_stacked_by_stage(timeline, output_dir, results)
    plot_decode_comparison(timeline, output_dir, results)
    plot_arrival_pattern(timeline, output_dir, results)
    plot_load_distribution(timeline, output_dir, results)
    plot_comprehensive_dashboard(timeline, output_dir, results)
    
    # Generate text report
    print("\nGenerating summary report...")
    generate_summary_report(timeline, results, output_dir)
    
    print("\n" + "="*80)
    print("VISUALIZATION COMPLETE")
    print("="*80)
    print(f"\nAll plots saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("  - total_active_requests.png")
    print("  - active_by_stage_stacked.png")
    print("  - decode_a_vs_decode_b.png")
    print("  - arrival_pattern.png")
    print("  - load_distribution.png")
    print("  - comprehensive_dashboard.png")
    print("  - load_analysis_report.txt")
    print("\n" + "="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Generate graphical plots for request load patterns',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate plots from experiment results
  python3 visualize_request_load_plots.py experiment_results.json
  
  # Custom output directory
  python3 visualize_request_load_plots.py experiment_results.json --output /path/to/plots
  
  # Higher resolution timeline
  python3 visualize_request_load_plots.py experiment_results.json --resolution 0.05
        """
    )
    
    parser.add_argument(
        'results_file',
        help='Experiment results JSON file'
    )
    parser.add_argument(
        '--resolution',
        type=float,
        default=0.1,
        help='Timeline resolution in seconds (default: 0.1)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for plots (default: ./plots)'
    )
    
    args = parser.parse_args()
    
    visualize_request_load(args.results_file, args.resolution, args.output)


if __name__ == '__main__':
    main()
