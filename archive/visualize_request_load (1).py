#!/usr/bin/env python3
"""
Request Load Visualization

Visualizes request arrival patterns, active requests, queue depth, and throughput
over time for PD-disaggregated experiments.
"""

import json
import argparse
from typing import List, Dict, Any
from dataclasses import dataclass
from collections import defaultdict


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
    # Completion time = submitted + prefill + decode latency (convert ms to s)
    completion_times = []
    for r in requests:
        completion = r['submitted_time'] + (r['total_latency'] / 1000.0)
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
            completion = r['submitted_time'] + (r['total_latency'] / 1000.0)
            if completion <= current_time:
                completed += 1
        
        active = arrived - completed
        
        # Count by stage
        decode_a_active = 0
        decode_b_active = 0
        prefill_active = 0
        
        for req in requests:
            arrival = req['submitted_time']
            completion = arrival + (req['total_latency'] / 1000.0)
            
            # Request is active at this time
            if arrival <= current_time < completion:
                # Determine which stage it's in
                prefill_time = req['prefill_latency'] / 1000.0  # Convert ms to s
                prefill_end = arrival + prefill_time
                
                if current_time < prefill_end:
                    prefill_active += 1
                else:
                    # In decode phase
                    decoded_on = req.get('decoded_on', 'decode_a')
                    if decoded_on == 'decode_a':
                        decode_a_active += 1
                    elif decoded_on == 'decode_b':
                        decode_b_active += 1
        
        timeline.append(TimePoint(
            time=current_time - min_time,  # Relative time
            arrived=arrived,
            active=active,
            completed=completed,
            decode_a_active=decode_a_active,
            decode_b_active=decode_b_active,
            prefill_active=prefill_active
        ))
    
    return timeline


def create_ascii_chart(values: List[float], width: int = 80, height: int = 15,
                       title: str = "", labels: List[str] = None, 
                       show_legend: bool = True) -> str:
    """Create ASCII chart with optional multiple series"""
    if not values:
        return "No data"
    
    chart_lines = []
    
    # Title
    if title:
        chart_lines.append(title)
        chart_lines.append("=" * len(title))
    
    max_val = max(values) if values else 1
    if max_val == 0:
        max_val = 1
    
    # Y-axis labels
    chart_lines.append(f"Max: {max_val:.0f}")
    
    # Create chart rows
    for row in range(height):
        threshold = max_val - (row / height) * max_val
        line = "|"
        
        for i in range(0, len(values), max(1, len(values) // width)):
            val = values[i]
            if val >= threshold:
                line += "█"
            elif val >= threshold - (max_val / (height * 2)):
                line += "▄"
            else:
                line += " "
        
        chart_lines.append(line)
    
    chart_lines.append(f"Min: 0")
    chart_lines.append("+" + "-" * min(width, len(values)) + "> time (s)")
    
    return "\n".join(chart_lines)


def create_stacked_chart(timeline: List[TimePoint], width: int = 80, height: int = 20) -> str:
    """Create stacked area chart showing active requests by stage"""
    if not timeline:
        return "No data"
    
    chart_lines = []
    chart_lines.append("\nACTIVE REQUESTS BY STAGE (Stacked)")
    chart_lines.append("=" * 80)
    
    # Extract values
    prefill = [t.prefill_active for t in timeline]
    decode_a = [t.decode_a_active for t in timeline]
    decode_b = [t.decode_b_active for t in timeline]
    
    # Stack them
    stacked = []
    for i in range(len(timeline)):
        stacked.append(prefill[i] + decode_a[i] + decode_b[i])
    
    max_val = max(stacked) if stacked else 1
    if max_val == 0:
        max_val = 1
    
    chart_lines.append(f"Max: {max_val:.0f} active")
    
    # Create chart
    for row in range(height):
        threshold = max_val - (row / height) * max_val
        line = "|"
        
        for i in range(0, len(timeline), max(1, len(timeline) // width)):
            # Determine which stage shows at this height
            total = stacked[i]
            p = prefill[i]
            da = decode_a[i]
            
            if total >= threshold:
                # Determine which segment
                if threshold <= p:
                    line += "P"  # Prefill
                elif threshold <= p + da:
                    line += "A"  # Decode-A
                else:
                    line += "B"  # Decode-B
            else:
                line += " "
        
        chart_lines.append(line)
    
    chart_lines.append(f"Min: 0")
    chart_lines.append("+" + "-" * min(width, len(timeline)) + f"> time (0-{timeline[-1].time:.1f}s)")
    chart_lines.append("\nLegend: P=Prefill | A=Decode-A | B=Decode-B")
    
    return "\n".join(chart_lines)


def create_arrival_chart(timeline: List[TimePoint], width: int = 80) -> str:
    """Create chart showing request arrivals over time"""
    if not timeline:
        return "No data"
    
    chart_lines = []
    chart_lines.append("\nREQUEST ARRIVALS OVER TIME")
    chart_lines.append("=" * 80)
    
    # Calculate arrival rate (requests per time window)
    window_size = 10  # Look at windows of 10 samples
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
    
    max_rate = max(arrival_rates) if arrival_rates else 1
    
    chart_lines.append(f"Max arrival rate: {max_rate:.1f} req/s")
    chart_lines.append("")
    
    # Simple bar chart
    for i in range(0, len(timeline), max(1, len(timeline) // width)):
        rate = arrival_rates[i]
        bar_len = int((rate / max_rate) * 40) if max_rate > 0 else 0
        time_s = timeline[i].time
        chart_lines.append(f"{time_s:6.1f}s |{'█' * bar_len} {rate:.1f} req/s")
    
    return "\n".join(chart_lines)


def analyze_load_patterns(timeline: List[TimePoint], results: Dict[str, Any]):
    """Analyze and report load patterns"""
    if not timeline:
        print("No timeline data")
        return
    
    print("\n" + "="*80)
    print("REQUEST LOAD ANALYSIS")
    print("="*80)
    
    # Overall statistics
    total_requests = results.get('summary', {}).get('total_requests', len(results.get('results', [])))
    duration = timeline[-1].time
    
    print(f"\nOverall Statistics:")
    print(f"  Total requests: {total_requests}")
    print(f"  Duration: {duration:.2f}s")
    print(f"  Average throughput: {total_requests/duration:.2f} req/s")
    
    # Active request statistics
    active_counts = [t.active for t in timeline]
    print(f"\nConcurrent Active Requests:")
    print(f"  Min: {min(active_counts)}")
    print(f"  Max: {max(active_counts)}")
    print(f"  Avg: {sum(active_counts)/len(active_counts):.1f}")
    
    # By stage
    prefill_counts = [t.prefill_active for t in timeline]
    decode_a_counts = [t.decode_a_active for t in timeline]
    decode_b_counts = [t.decode_b_active for t in timeline]
    
    print(f"\nActive by Stage (averages):")
    print(f"  Prefill:  {sum(prefill_counts)/len(prefill_counts):.1f}")
    print(f"  Decode-A: {sum(decode_a_counts)/len(decode_a_counts):.1f}")
    print(f"  Decode-B: {sum(decode_b_counts)/len(decode_b_counts):.1f}")
    
    # Peak load times
    max_active = max(active_counts)
    peak_times = [t.time for t in timeline if t.active == max_active]
    
    print(f"\nPeak Load:")
    print(f"  Peak active: {max_active} requests")
    print(f"  Peak times: {len(peak_times)} samples")
    if peak_times:
        print(f"  First peak at: {peak_times[0]:.1f}s")
        print(f"  Last peak at: {peak_times[-1]:.1f}s")
    
    # Load distribution
    decode_a_pct = (sum(decode_a_counts) / sum(active_counts) * 100) if sum(active_counts) > 0 else 0
    decode_b_pct = (sum(decode_b_counts) / sum(active_counts) * 100) if sum(active_counts) > 0 else 0
    prefill_pct = (sum(prefill_counts) / sum(active_counts) * 100) if sum(active_counts) > 0 else 0
    
    print(f"\nLoad Distribution:")
    print(f"  Prefill:  {prefill_pct:.1f}%")
    print(f"  Decode-A: {decode_a_pct:.1f}%")
    print(f"  Decode-B: {decode_b_pct:.1f}%")
    
    # Migration impact on Decode-A load
    migration_time = results.get('summary', {}).get('straggler_migration_time')
    if migration_time is not None:
        # Find load before and after migration
        before_idx = int((migration_time / duration) * len(timeline))
        after_idx = min(before_idx + 100, len(timeline))
        
        if before_idx > 0 and after_idx < len(timeline):
            before_avg = sum(t.decode_a_active for t in timeline[:before_idx]) / before_idx
            after_avg = sum(t.decode_a_active for t in timeline[before_idx:after_idx]) / (after_idx - before_idx)
            
            print(f"\nMigration Impact on Decode-A:")
            print(f"  Migration time: {migration_time:.2f}s")
            print(f"  Decode-A active before: {before_avg:.1f}")
            print(f"  Decode-A active after:  {after_avg:.1f}")
            print(f"  Change: {after_avg - before_avg:+.1f} ({(after_avg/before_avg - 1)*100:+.1f}%)")


def visualize_request_load(results_file: str, resolution: float = 0.1):
    """Main visualization function"""
    
    print("="*80)
    print("REQUEST LOAD VISUALIZATION")
    print("="*80)
    
    # Load data
    results = load_results(results_file)
    
    # Create timeline
    print(f"\nGenerating timeline (resolution: {resolution}s)...")
    timeline = create_timeline(results, resolution)
    
    if not timeline:
        print("Error: No timeline data generated")
        return
    
    print(f"Timeline created: {len(timeline)} points over {timeline[-1].time:.1f}s")
    
    # Chart 1: Total active requests
    print("\n" + "="*80)
    print("TOTAL ACTIVE REQUESTS OVER TIME")
    print("="*80)
    active_values = [t.active for t in timeline]
    print(create_ascii_chart(active_values, title="", height=12))
    
    # Chart 2: Stacked by stage
    print(create_stacked_chart(timeline))
    
    # Chart 3: Decode-A vs Decode-B
    print("\n" + "="*80)
    print("DECODE-A vs DECODE-B LOAD")
    print("="*80)
    print("\nDecode-A active:")
    decode_a_values = [t.decode_a_active for t in timeline]
    print(create_ascii_chart(decode_a_values, height=8))
    
    print("\nDecode-B active:")
    decode_b_values = [t.decode_b_active for t in timeline]
    print(create_ascii_chart(decode_b_values, height=8))
    
    # Chart 4: Arrival pattern
    print(create_arrival_chart(timeline))
    
    # Analysis
    analyze_load_patterns(timeline, results)
    
    # Timeline statistics
    print("\n" + "="*80)
    print("TIMELINE SAMPLES")
    print("="*80)
    print("\nKey time points:")
    print(f"{'Time (s)':<10} {'Arrived':<10} {'Active':<10} {'Prefill':<10} {'Dec-A':<10} {'Dec-B':<10}")
    print("-"*70)
    
    # Show samples at regular intervals
    step = max(1, len(timeline) // 20)
    for i in range(0, len(timeline), step):
        t = timeline[i]
        print(f"{t.time:<10.1f} {t.arrived:<10} {t.active:<10} {t.prefill_active:<10} "
              f"{t.decode_a_active:<10} {t.decode_b_active:<10}")
    
    # Show final point
    t = timeline[-1]
    print(f"{t.time:<10.1f} {t.arrived:<10} {t.active:<10} {t.prefill_active:<10} "
          f"{t.decode_a_active:<10} {t.decode_b_active:<10}")
    
    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize request load patterns from experiment results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize test results
  python3 visualize_request_load.py experiment_results.json
  
  # Higher resolution timeline
  python3 visualize_request_load.py experiment_results.json --resolution 0.05
  
  # Lower resolution (faster, less detail)
  python3 visualize_request_load.py experiment_results.json --resolution 0.5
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
    
    args = parser.parse_args()
    
    visualize_request_load(args.results_file, args.resolution)


if __name__ == '__main__':
    main()
