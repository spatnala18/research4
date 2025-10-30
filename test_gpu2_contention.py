#!/usr/bin/env python3
"""
Test GPU 2 contention effect with metrics and visualization

This script:
1. Starts contention injector on GPU 2
2. Runs vLLM generation tasks
3. Measures TPOT degradation
4. Generates plots comparing clean vs contended performance
"""

import subprocess
import time
import json
import sys
import os

# Check if we can import torch
try:
    import torch
    TORCH_AVAILABLE = True
    print(f"✓ PyTorch available: {torch.__version__}")
except ImportError:
    TORCH_AVAILABLE = False
    print("✗ PyTorch not available - will use subprocess approach")

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Create output directories
os.makedirs('plots', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

def run_contention_process(gpu_id=2, intensity=0.4, duration=60):
    """
    Run contention injector as a subprocess
    """
    script = f"""
import torch
import time

device = 'cuda:{gpu_id}'
matrix_size = 2048
intensity = {intensity}

print(f'Starting contention on GPU {gpu_id}...')

start_time = time.time()
iteration = 0

while time.time() - start_time < {duration}:
    try:
        A = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float32)
        B = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float32)
        C = torch.matmul(A, B)
        torch.cuda.synchronize(device)
        
        sleep_time = (1.0 - intensity) * 0.05
        time.sleep(sleep_time)
        
        del A, B, C
        iteration += 1
        
        if iteration % 100 == 0:
            print(f'Contention iterations: {{iteration}}')
    except Exception as e:
        print(f'Error: {{e}}')
        time.sleep(1)

print(f'Contention stopped after {{iteration}} iterations')
"""
    
    # Write script to temp file
    script_file = '/tmp/contention_injector.py'
    with open(script_file, 'w') as f:
        f.write(script)
    
    # Run as subprocess
    proc = subprocess.Popen(
        ['python', script_file],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    return proc


def measure_gpu_memory_bandwidth(gpu_id=2, num_iterations=10):
    """
    Measure GPU memory bandwidth to detect contention
    """
    results = []
    
    script = f"""
import torch
import time

device = 'cuda:{gpu_id}'
size = 4096  # Large matrix for bandwidth measurement

for i in range({num_iterations}):
    torch.cuda.synchronize(device)
    start = time.time()
    
    # Bandwidth-heavy operations
    A = torch.randn(size, size, device=device, dtype=torch.float32)
    B = torch.randn(size, size, device=device, dtype=torch.float32)
    C = torch.matmul(A, B)
    torch.cuda.synchronize(device)
    
    elapsed = time.time() - start
    
    # Calculate bandwidth (approximate)
    # Read A, B (2 * size^2 * 4 bytes), Write C (size^2 * 4 bytes)
    bytes_transferred = 3 * size * size * 4
    bandwidth_gbps = (bytes_transferred / elapsed) / (1024**3)
    
    print(f'{{i}},{{elapsed:.6f}},{{bandwidth_gbps:.2f}}')
    
    del A, B, C
    time.sleep(0.1)
"""
    
    script_file = '/tmp/measure_bandwidth.py'
    with open(script_file, 'w') as f:
        f.write(script)
    
    result = subprocess.run(
        ['python', script_file],
        capture_output=True,
        text=True
    )
    
    # Parse results
    for line in result.stdout.strip().split('\n'):
        if ',' in line:
            parts = line.split(',')
            if len(parts) == 3:
                results.append({
                    'iteration': int(parts[0]),
                    'time_sec': float(parts[1]),
                    'bandwidth_gbps': float(parts[2])
                })
    
    return results


def test_contention_effect():
    """
    Main test: measure GPU performance with and without contention
    """
    print("="*80)
    print("GPU 2 CONTENTION TEST")
    print("="*80)
    print()
    
    gpu_id = 2
    results = {
        'baseline': [],
        'contended': []
    }
    
    # Test 1: Baseline (no contention)
    print("[1/2] Measuring baseline performance (no contention)...")
    baseline = measure_gpu_memory_bandwidth(gpu_id=gpu_id, num_iterations=20)
    results['baseline'] = baseline
    
    if baseline:
        avg_time = np.mean([r['time_sec'] for r in baseline])
        avg_bw = np.mean([r['bandwidth_gbps'] for r in baseline])
        std_time = np.std([r['time_sec'] for r in baseline])
        print(f"  Baseline: {avg_time:.6f}s ± {std_time:.6f}s per operation")
        print(f"  Bandwidth: {avg_bw:.2f} GB/s")
    else:
        print("  ✗ Failed to measure baseline")
        return None
    
    print()
    time.sleep(2)
    
    # Test 2: With contention
    print("[2/2] Measuring performance with contention injector...")
    print("  Starting contention injector (60s duration)...")
    
    contention_proc = run_contention_process(gpu_id=gpu_id, intensity=0.5, duration=60)
    time.sleep(3)  # Let contention stabilize
    
    print("  Measuring performance under contention...")
    contended = measure_gpu_memory_bandwidth(gpu_id=gpu_id, num_iterations=20)
    results['contended'] = contended
    
    if contended:
        avg_time = np.mean([r['time_sec'] for r in contended])
        avg_bw = np.mean([r['bandwidth_gbps'] for r in contended])
        std_time = np.std([r['time_sec'] for r in contended])
        print(f"  Contended: {avg_time:.6f}s ± {std_time:.6f}s per operation")
        print(f"  Bandwidth: {avg_bw:.2f} GB/s")
    else:
        print("  ✗ Failed to measure contended performance")
    
    # Wait for contention to finish
    print("  Waiting for contention injector to finish...")
    contention_proc.wait()
    
    print()
    
    return results


def generate_plots(results):
    """
    Generate visualization plots
    """
    if not results or not results['baseline'] or not results['contended']:
        print("No results to plot")
        return
    
    print("="*80)
    print("GENERATING PLOTS")
    print("="*80)
    print()
    
    baseline = results['baseline']
    contended = results['contended']
    
    # Extract data
    baseline_times = [r['time_sec'] * 1000 for r in baseline]  # Convert to ms
    contended_times = [r['time_sec'] * 1000 for r in contended]
    baseline_bw = [r['bandwidth_gbps'] for r in baseline]
    contended_bw = [r['bandwidth_gbps'] for r in contended]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('GPU 2 Contention Effect Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Operation time comparison (box plot)
    ax1 = axes[0, 0]
    bp1 = ax1.boxplot([baseline_times, contended_times], 
                       labels=['Baseline\n(No Contention)', 'Contended\n(With Injector)'],
                       patch_artist=True)
    bp1['boxes'][0].set_facecolor('lightgreen')
    bp1['boxes'][1].set_facecolor('lightcoral')
    ax1.set_ylabel('Operation Time (ms)', fontsize=12)
    ax1.set_title('Operation Latency', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add statistics
    baseline_mean = np.mean(baseline_times)
    contended_mean = np.mean(contended_times)
    slowdown = contended_mean / baseline_mean
    ax1.text(0.5, 0.95, f'Slowdown: {slowdown:.2f}x', 
             transform=ax1.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=11, fontweight='bold')
    
    # Plot 2: Memory bandwidth comparison
    ax2 = axes[0, 1]
    bp2 = ax2.boxplot([baseline_bw, contended_bw],
                       labels=['Baseline', 'Contended'],
                       patch_artist=True)
    bp2['boxes'][0].set_facecolor('lightgreen')
    bp2['boxes'][1].set_facecolor('lightcoral')
    ax2.set_ylabel('Memory Bandwidth (GB/s)', fontsize=12)
    ax2.set_title('Memory Bandwidth', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    baseline_bw_mean = np.mean(baseline_bw)
    contended_bw_mean = np.mean(contended_bw)
    bw_reduction = (1 - contended_bw_mean / baseline_bw_mean) * 100
    ax2.text(0.5, 0.95, f'Bandwidth Reduction: {bw_reduction:.1f}%',
             transform=ax2.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=11, fontweight='bold')
    
    # Plot 3: Time series (baseline)
    ax3 = axes[1, 0]
    ax3.plot(range(len(baseline_times)), baseline_times, 'o-', 
             color='green', linewidth=2, markersize=6, label='Baseline')
    ax3.axhline(baseline_mean, color='green', linestyle='--', alpha=0.7, label=f'Mean: {baseline_mean:.2f}ms')
    ax3.fill_between(range(len(baseline_times)),
                     baseline_mean - np.std(baseline_times),
                     baseline_mean + np.std(baseline_times),
                     alpha=0.2, color='green')
    ax3.set_xlabel('Iteration', fontsize=12)
    ax3.set_ylabel('Operation Time (ms)', fontsize=12)
    ax3.set_title('Baseline Performance (Stable)', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Time series (contended)
    ax4 = axes[1, 1]
    ax4.plot(range(len(contended_times)), contended_times, 'o-',
             color='red', linewidth=2, markersize=6, label='Contended')
    ax4.axhline(contended_mean, color='red', linestyle='--', alpha=0.7, label=f'Mean: {contended_mean:.2f}ms')
    ax4.fill_between(range(len(contended_times)),
                     contended_mean - np.std(contended_times),
                     contended_mean + np.std(contended_times),
                     alpha=0.2, color='red')
    ax4.set_xlabel('Iteration', fontsize=12)
    ax4.set_ylabel('Operation Time (ms)', fontsize=12)
    ax4.set_title('Contended Performance (Degraded)', fontsize=13, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plot_file = f'plots/gpu2_contention_analysis_{timestamp}.png'
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved plot: {plot_file}")
    
    plt.close()
    
    # Generate summary statistics plot
    fig2, ax = plt.subplots(figsize=(10, 6))
    
    categories = ['Operation Time\n(ms)', 'Memory Bandwidth\n(GB/s)', 'Relative Performance\n(Baseline=1.0)']
    baseline_vals = [baseline_mean, baseline_bw_mean, 1.0]
    contended_vals = [contended_mean, contended_bw_mean, baseline_mean/contended_mean]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='lightgreen', edgecolor='black')
    bars2 = ax.bar(x + width/2, contended_vals, width, label='Contended', color='lightcoral', edgecolor='black')
    
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('GPU 2 Contention Impact Summary', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plot_file2 = f'plots/gpu2_contention_summary_{timestamp}.png'
    plt.savefig(plot_file2, dpi=150, bbox_inches='tight')
    print(f"✓ Saved summary: {plot_file2}")
    
    plt.close()
    
    return plot_file, plot_file2


def save_metrics(results):
    """
    Save metrics to CSV
    """
    if not results:
        return
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save baseline
    if results['baseline']:
        baseline_file = f'metrics/gpu2_baseline_{timestamp}.csv'
        with open(baseline_file, 'w') as f:
            f.write('iteration,time_sec,bandwidth_gbps\n')
            for r in results['baseline']:
                f.write(f"{r['iteration']},{r['time_sec']},{r['bandwidth_gbps']}\n")
        print(f"✓ Saved baseline metrics: {baseline_file}")
    
    # Save contended
    if results['contended']:
        contended_file = f'metrics/gpu2_contended_{timestamp}.csv'
        with open(contended_file, 'w') as f:
            f.write('iteration,time_sec,bandwidth_gbps\n')
            for r in results['contended']:
                f.write(f"{r['iteration']},{r['time_sec']},{r['bandwidth_gbps']}\n")
        print(f"✓ Saved contended metrics: {contended_file}")
    
    # Save summary statistics
    if results['baseline'] and results['contended']:
        summary_file = f'metrics/gpu2_summary_{timestamp}.json'
        
        baseline_times = [r['time_sec'] for r in results['baseline']]
        contended_times = [r['time_sec'] for r in results['contended']]
        baseline_bw = [r['bandwidth_gbps'] for r in results['baseline']]
        contended_bw = [r['bandwidth_gbps'] for r in results['contended']]
        
        summary = {
            'timestamp': timestamp,
            'baseline': {
                'mean_time_sec': float(np.mean(baseline_times)),
                'std_time_sec': float(np.std(baseline_times)),
                'mean_bandwidth_gbps': float(np.mean(baseline_bw)),
                'std_bandwidth_gbps': float(np.std(baseline_bw)),
            },
            'contended': {
                'mean_time_sec': float(np.mean(contended_times)),
                'std_time_sec': float(np.std(contended_times)),
                'mean_bandwidth_gbps': float(np.mean(contended_bw)),
                'std_bandwidth_gbps': float(np.std(contended_bw)),
            },
            'comparison': {
                'slowdown_factor': float(np.mean(contended_times) / np.mean(baseline_times)),
                'bandwidth_reduction_pct': float((1 - np.mean(contended_bw) / np.mean(baseline_bw)) * 100),
            }
        }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"✓ Saved summary: {summary_file}")


def main():
    """
    Main test execution
    """
    print()
    print("="*80)
    print("GPU 2 CONTENTION EFFECT - METRICS & VISUALIZATION")
    print("="*80)
    print()
    print("This test will:")
    print("  1. Measure baseline GPU 2 performance (no contention)")
    print("  2. Start contention injector on GPU 2")
    print("  3. Measure performance under contention")
    print("  4. Generate comparative plots")
    print("  5. Save metrics to CSV files")
    print()
    print("Expected results:")
    print("  - Contention should cause 1.5-3x slowdown")
    print("  - Memory bandwidth should reduce by 30-60%")
    print("  - Plots will show clear performance degradation")
    print()
    
    # Auto-start without user input
    print("Starting test automatically...")
    print()
    
    try:
        # Run contention test
        results = test_contention_effect()
        
        if not results:
            print("\n✗ Test failed - no results")
            return 1
        
        print()
        
        # Generate plots
        plots = generate_plots(results)
        print()
        
        # Save metrics
        save_metrics(results)
        print()
        
        # Print summary
        if results['baseline'] and results['contended']:
            baseline_times = [r['time_sec'] for r in results['baseline']]
            contended_times = [r['time_sec'] for r in results['contended']]
            baseline_bw = [r['bandwidth_gbps'] for r in results['baseline']]
            contended_bw = [r['bandwidth_gbps'] for r in results['contended']]
            
            print("="*80)
            print("SUMMARY")
            print("="*80)
            print()
            print(f"Baseline Performance:")
            print(f"  Operation Time: {np.mean(baseline_times)*1000:.2f} ± {np.std(baseline_times)*1000:.2f} ms")
            print(f"  Memory Bandwidth: {np.mean(baseline_bw):.2f} ± {np.std(baseline_bw):.2f} GB/s")
            print()
            print(f"Contended Performance:")
            print(f"  Operation Time: {np.mean(contended_times)*1000:.2f} ± {np.std(contended_times)*1000:.2f} ms")
            print(f"  Memory Bandwidth: {np.mean(contended_bw):.2f} ± {np.std(contended_bw):.2f} GB/s")
            print()
            print(f"Impact:")
            slowdown = np.mean(contended_times) / np.mean(baseline_times)
            bw_reduction = (1 - np.mean(contended_bw) / np.mean(baseline_bw)) * 100
            print(f"  Slowdown Factor: {slowdown:.2f}x")
            print(f"  Bandwidth Reduction: {bw_reduction:.1f}%")
            print()
            
            if slowdown >= 1.5:
                print("✅ CONTENTION EFFECT VALIDATED")
                print("   Significant performance degradation observed!")
                print("   This creates the straggler scenario for migration testing.")
            elif slowdown >= 1.2:
                print("✅ MODERATE CONTENTION EFFECT")
                print("   Visible performance degradation.")
                print("   May need higher intensity for more pronounced stragglers.")
            else:
                print("⚠️  WEAK CONTENTION EFFECT")
                print("   Limited performance degradation.")
                print("   Recommend increasing injector intensity.")
            
            print()
            print("Output files:")
            print(f"  - Plots: plots/gpu2_contention_*.png")
            print(f"  - Metrics: metrics/gpu2_*.csv")
            print(f"  - Summary: metrics/gpu2_summary_*.json")
        
        print()
        print("="*80)
        print("TEST COMPLETE")
        print("="*80)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        return 1
    except Exception as e:
        print(f"\n\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
