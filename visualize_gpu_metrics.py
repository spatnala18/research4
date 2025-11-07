#!/usr/bin/env python3
"""
GPU Metrics Visualization

Creates ASCII charts and detailed analysis of GPU monitoring data.
Helps identify patterns, spikes, and correlations with workload phases.
"""

import json
import argparse
from typing import List, Dict, Any


def load_gpu_data(filename: str) -> Dict[str, Any]:
    """Load GPU metrics from JSON file"""
    with open(filename, 'r') as f:
        return json.load(f)


def create_ascii_chart(values: List[float], width: int = 60, height: int = 10, 
                       title: str = "", unit: str = "") -> str:
    """Create ASCII chart from values"""
    if not values:
        return "No data"
    
    min_val = min(values)
    max_val = max(values)
    
    # Handle constant values
    if max_val == min_val:
        max_val = min_val + 1
    
    chart = [title]
    chart.append(f"Max: {max_val:.1f}{unit}")
    
    # Create rows from top to bottom
    for row in range(height):
        threshold = max_val - (row / height) * (max_val - min_val)
        line = "|"
        
        for i in range(0, len(values), max(1, len(values) // width)):
            val = values[i]
            if val >= threshold:
                line += "█"
            elif val >= threshold - (max_val - min_val) / (height * 2):
                line += "▄"
            else:
                line += " "
        
        chart.append(line)
    
    chart.append(f"Min: {min_val:.1f}{unit}")
    chart.append("+" + "-" * min(width, len(values)) + "> time")
    
    return "\n".join(chart)


def analyze_time_series(snapshots: List[Dict[str, Any]], metric: str, 
                        window_size: int = 10) -> Dict[str, Any]:
    """Analyze time series for trends and anomalies"""
    values = [s[metric] for s in snapshots]
    
    if not values:
        return {}
    
    # Basic stats
    min_val = min(values)
    max_val = max(values)
    avg_val = sum(values) / len(values)
    
    # Calculate moving average
    moving_avg = []
    for i in range(len(values)):
        start = max(0, i - window_size // 2)
        end = min(len(values), i + window_size // 2 + 1)
        moving_avg.append(sum(values[start:end]) / (end - start))
    
    # Find peaks (local maxima)
    peaks = []
    for i in range(1, len(values) - 1):
        if values[i] > values[i-1] and values[i] > values[i+1] and values[i] > avg_val * 1.2:
            peaks.append((i, values[i]))
    
    # Find valleys (local minima)
    valleys = []
    for i in range(1, len(values) - 1):
        if values[i] < values[i-1] and values[i] < values[i+1] and values[i] < avg_val * 0.8:
            valleys.append((i, values[i]))
    
    return {
        'min': min_val,
        'max': max_val,
        'avg': avg_val,
        'peaks': peaks[:10],  # Top 10 peaks
        'valleys': valleys[:10],
        'moving_avg': moving_avg
    }


def visualize_gpu_metrics(data: Dict[str, Any]):
    """Generate comprehensive visualization of GPU metrics"""
    
    print("="*80)
    print("GPU METRICS VISUALIZATION")
    print("="*80)
    
    # Group snapshots by GPU
    gpu_data = {}
    for snap in data['snapshots']:
        gpu_id = snap['gpu_id']
        if gpu_id not in gpu_data:
            gpu_data[gpu_id] = []
        gpu_data[gpu_id].append(snap)
    
    gpu_names = data.get('gpu_names', {})
    
    # Visualize each GPU
    for gpu_id in sorted(gpu_data.keys()):
        snapshots = gpu_data[gpu_id]
        instance_name = gpu_names.get(str(gpu_id), f"GPU-{gpu_id}")
        
        print(f"\n{'='*80}")
        print(f"{instance_name} (GPU-{gpu_id})")
        print('='*80)
        
        # Extract time series
        timestamps = [s['timestamp'] for s in snapshots]
        start_time = timestamps[0]
        relative_times = [t - start_time for t in timestamps]
        
        utils = [s['utilization_percent'] for s in snapshots]
        temps = [s['temperature_celsius'] for s in snapshots]
        mem_util = [s['memory_util_percent'] for s in snapshots]
        mem_used = [s['memory_used_mb'] for s in snapshots]
        power = [s['power_draw_w'] for s in snapshots]
        
        # Duration info
        duration = relative_times[-1] if relative_times else 0
        print(f"\nDuration: {duration:.1f}s | Samples: {len(snapshots)} | "
              f"Sample Rate: {len(snapshots)/duration:.1f} Hz" if duration > 0 else "")
        
        # GPU Utilization Chart
        print("\n" + "-"*80)
        print("GPU UTILIZATION (%)")
        print("-"*80)
        print(create_ascii_chart(utils, title="", unit="%"))
        
        util_analysis = analyze_time_series(snapshots, 'utilization_percent')
        print(f"\nStats: Min={util_analysis['min']:.1f}% | "
              f"Avg={util_analysis['avg']:.1f}% | Max={util_analysis['max']:.1f}%")
        
        if util_analysis['peaks']:
            print(f"Peaks detected: {len(util_analysis['peaks'])}")
            for idx, val in util_analysis['peaks'][:3]:
                time_s = relative_times[idx]
                print(f"  - {val:.1f}% at t={time_s:.1f}s (sample {idx})")
        
        # Temperature Chart
        print("\n" + "-"*80)
        print("TEMPERATURE (°C)")
        print("-"*80)
        print(create_ascii_chart(temps, title="", unit="°C"))
        
        temp_analysis = analyze_time_series(snapshots, 'temperature_celsius')
        print(f"\nStats: Min={temp_analysis['min']:.1f}°C | "
              f"Avg={temp_analysis['avg']:.1f}°C | Max={temp_analysis['max']:.1f}°C")
        
        # Memory Utilization Chart
        print("\n" + "-"*80)
        print("MEMORY UTILIZATION (%)")
        print("-"*80)
        print(create_ascii_chart(mem_util, title="", unit="%"))
        
        mem_analysis = analyze_time_series(snapshots, 'memory_util_percent')
        print(f"\nStats: Min={mem_analysis['min']:.1f}% | "
              f"Avg={mem_analysis['avg']:.1f}% | Max={mem_analysis['max']:.1f}%")
        print(f"Memory: {snapshots[0]['memory_total_mb']:.0f} MB total | "
              f"Used range: {min(mem_used):.0f}-{max(mem_used):.0f} MB")
        
        if mem_analysis['peaks']:
            print(f"Memory spikes detected: {len(mem_analysis['peaks'])}")
            for idx, val in mem_analysis['peaks'][:3]:
                time_s = relative_times[idx]
                mem_mb = snapshots[idx]['memory_used_mb']
                print(f"  - {val:.1f}% ({mem_mb:.0f} MB) at t={time_s:.1f}s")
        
        # Power Chart
        print("\n" + "-"*80)
        print("POWER DRAW (W)")
        print("-"*80)
        print(create_ascii_chart(power, title="", unit="W"))
        
        power_analysis = analyze_time_series(snapshots, 'power_draw_w')
        print(f"\nStats: Min={power_analysis['min']:.1f}W | "
              f"Avg={power_analysis['avg']:.1f}W | Max={power_analysis['max']:.1f}W")
        
        # Process timeline
        print("\n" + "-"*80)
        print("PROCESS ACTIVITY")
        print("-"*80)
        
        all_pids = set()
        for snap in snapshots:
            for proc in snap['processes']:
                all_pids.add(proc['pid'])
        
        if all_pids:
            print(f"Unique processes: {len(all_pids)}")
            
            # Show process presence over time
            pid_samples = {}
            for pid in all_pids:
                pid_samples[pid] = []
                for snap in snapshots:
                    has_pid = any(p['pid'] == pid for p in snap['processes'])
                    pid_samples[pid].append(has_pid)
            
            # Show top processes by average memory
            proc_stats = {}
            for snap in snapshots:
                for proc in snap['processes']:
                    pid = proc['pid']
                    if pid not in proc_stats:
                        proc_stats[pid] = {
                            'name': proc['name'],
                            'total_mem': 0,
                            'count': 0
                        }
                    proc_stats[pid]['total_mem'] += proc['memory_mb']
                    proc_stats[pid]['count'] += 1
            
            sorted_procs = sorted(proc_stats.items(), 
                                 key=lambda x: x[1]['total_mem'], 
                                 reverse=True)
            
            for pid, stats in sorted_procs[:5]:
                avg_mem = stats['total_mem'] / stats['count']
                presence = stats['count'] / len(snapshots) * 100
                print(f"  PID {pid} ({stats['name']}): "
                      f"{avg_mem:.0f} MB avg | Present in {presence:.1f}% of samples")
        else:
            print("No processes detected")
    
    print(f"\n{'='*80}\n")


def compare_workload_phases(data: Dict[str, Any], experiment_results_file: str = None):
    """Compare GPU metrics before and after straggler migration"""
    
    if not experiment_results_file:
        print("\nNo experiment results file provided for workload correlation")
        return
    
    try:
        with open(experiment_results_file, 'r') as f:
            exp_data = json.load(f)
    except FileNotFoundError:
        print(f"\nExperiment results file not found: {experiment_results_file}")
        return
    
    print("\n" + "="*80)
    print("WORKLOAD CORRELATION ANALYSIS")
    print("="*80)
    
    # Find migration time from experiment data
    migration_time = None
    if 'straggler_migration_time' in exp_data:
        migration_time = exp_data['straggler_migration_time']
        print(f"\nStraggler migration occurred at: {migration_time:.3f}s")
    else:
        print("\nNo migration time found in experiment results")
        return
    
    # Analyze GPU metrics around migration
    gpu_data = {}
    for snap in data['snapshots']:
        gpu_id = snap['gpu_id']
        if gpu_id not in gpu_data:
            gpu_data[gpu_id] = []
        gpu_data[gpu_id].append(snap)
    
    for gpu_id in sorted(gpu_data.keys()):
        snapshots = gpu_data[gpu_id]
        
        # Split into before/after migration
        start_time = snapshots[0]['timestamp']
        migration_timestamp = start_time + migration_time
        
        before = [s for s in snapshots if s['timestamp'] < migration_timestamp]
        after = [s for s in snapshots if s['timestamp'] >= migration_timestamp]
        
        if not before or not after:
            continue
        
        instance_name = data.get('gpu_names', {}).get(str(gpu_id), f"GPU-{gpu_id}")
        print(f"\n{instance_name} (GPU-{gpu_id})")
        print("-"*80)
        
        # Compare metrics
        util_before = sum(s['utilization_percent'] for s in before) / len(before)
        util_after = sum(s['utilization_percent'] for s in after) / len(after)
        
        mem_before = sum(s['memory_util_percent'] for s in before) / len(before)
        mem_after = sum(s['memory_util_percent'] for s in after) / len(after)
        
        temp_before = sum(s['temperature_celsius'] for s in before) / len(before)
        temp_after = sum(s['temperature_celsius'] for s in after) / len(after)
        
        print(f"  Utilization: {util_before:.1f}% → {util_after:.1f}% "
              f"({util_after-util_before:+.1f}%)")
        print(f"  Memory:      {mem_before:.1f}% → {mem_after:.1f}% "
              f"({mem_after-mem_before:+.1f}%)")
        print(f"  Temperature: {temp_before:.1f}°C → {temp_after:.1f}°C "
              f"({temp_after-temp_before:+.1f}°C)")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize GPU monitoring data',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        'metrics_file',
        help='GPU metrics JSON file (from gpu_monitor.py)'
    )
    parser.add_argument(
        '--experiment',
        help='Experiment results JSON file for workload correlation'
    )
    
    args = parser.parse_args()
    
    # Load and visualize
    data = load_gpu_data(args.metrics_file)
    visualize_gpu_metrics(data)
    
    # Correlate with workload if experiment results provided
    if args.experiment:
        compare_workload_phases(data, args.experiment)


if __name__ == '__main__':
    main()
