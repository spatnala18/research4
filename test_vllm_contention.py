#!/usr/bin/env python3
"""
Test GPU 2 contention with vLLM-like workload patterns
This simulates KV cache access patterns and decode token generation
"""

import torch
import time
import json
import os
import threading
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

os.makedirs('plots', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

print(f"✓ PyTorch: {torch.__version__}")
print(f"✓ CUDA: {torch.cuda.is_available()}, {torch.cuda.device_count()} GPUs")
print()

class VLLMContentionInjector:
    """
    Simulate vLLM-like contention with KV cache operations
    """
    
    def __init__(self, gpu_id=2, intensity=0.7):
        self.gpu_id = gpu_id
        self.intensity = intensity
        self.device = f'cuda:{gpu_id}'
        self.running = False
        self.thread = None
        self.iteration_count = 0
        
        # Simulate KV cache - typical size for multiple requests
        # Each request: batch_size x num_heads x seq_len x head_dim
        # Llama-2: 32 heads, 128 head_dim, varying seq_len
        self.kv_caches = []
        
    def _setup_kv_cache(self):
        """Create simulated KV cache tensors"""
        # Simulate 8 concurrent requests with varying lengths
        seq_lengths = [512, 1024, 768, 1536, 900, 1200, 650, 1800]
        num_heads = 32
        head_dim = 128
        
        for seq_len in seq_lengths:
            # Key and Value caches
            k_cache = torch.randn(1, num_heads, seq_len, head_dim, 
                                device=self.device, dtype=torch.float16)
            v_cache = torch.randn(1, num_heads, seq_len, head_dim,
                                device=self.device, dtype=torch.float16)
            self.kv_caches.append((k_cache, v_cache))
    
    def _inject_contention(self):
        """Simulate decode phase with KV cache attention"""
        self._setup_kv_cache()
        
        # Query tensor for new token (1 token per request)
        num_heads = 32
        head_dim = 128
        
        while self.running:
            try:
                # Simulate decode step for each request
                for k_cache, v_cache in self.kv_caches:
                    # New token query
                    query = torch.randn(1, num_heads, 1, head_dim,
                                      device=self.device, dtype=torch.float16)
                    
                    # Attention: Q @ K^T
                    attn_scores = torch.matmul(query, k_cache.transpose(-2, -1))
                    attn_scores = attn_scores / (head_dim ** 0.5)
                    
                    # Softmax
                    attn_probs = torch.softmax(attn_scores, dim=-1)
                    
                    # Attention output: attn_probs @ V
                    output = torch.matmul(attn_probs, v_cache)
                    
                    # Projection (simulate FFN)
                    proj = torch.matmul(output.reshape(1, -1), 
                                      torch.randn(num_heads * head_dim, num_heads * head_dim,
                                                device=self.device, dtype=torch.float16))
                    
                    torch.cuda.synchronize(self.device)
                    
                    del query, attn_scores, attn_probs, output, proj
                
                # Control intensity
                sleep_time = (1.0 - self.intensity) * 0.01
                time.sleep(sleep_time)
                
                self.iteration_count += 1
                
            except Exception as e:
                print(f"Contention error: {e}")
                time.sleep(1)
    
    def start(self):
        if not self.running:
            self.running = True
            self.iteration_count = 0
            self.thread = threading.Thread(target=self._inject_contention, daemon=True)
            self.thread.start()
            print(f"✓ Started vLLM-like contention on GPU {self.gpu_id}")
    
    def stop(self):
        if self.running:
            self.running = False
            if self.thread:
                self.thread.join(timeout=2)
            print(f"✓ Stopped contention ({self.iteration_count} iterations)")
            # Clean up
            self.kv_caches = []


def measure_decode_performance(gpu_id=2, num_iterations=30, warmup=5):
    """
    Measure decode-like performance (single token generation with KV cache access)
    """
    device = f'cuda:{gpu_id}'
    results = []
    
    # Setup KV cache (simulate one long request being decoded)
    seq_len = 1500
    num_heads = 32
    head_dim = 128
    
    k_cache = torch.randn(1, num_heads, seq_len, head_dim, device=device, dtype=torch.float16)
    v_cache = torch.randn(1, num_heads, seq_len, head_dim, device=device, dtype=torch.float16)
    
    # Warmup
    for _ in range(warmup):
        query = torch.randn(1, num_heads, 1, head_dim, device=device, dtype=torch.float16)
        attn_scores = torch.matmul(query, k_cache.transpose(-2, -1)) / (head_dim ** 0.5)
        attn_probs = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, v_cache)
        torch.cuda.synchronize(device)
        del query, attn_scores, attn_probs, output
    
    # Measure
    for i in range(num_iterations):
        torch.cuda.synchronize(device)
        start = time.time()
        
        # Decode one token (attention over KV cache)
        query = torch.randn(1, num_heads, 1, head_dim, device=device, dtype=torch.float16)
        attn_scores = torch.matmul(query, k_cache.transpose(-2, -1))
        attn_scores = attn_scores / (head_dim ** 0.5)
        attn_probs = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, v_cache)
        
        # Projection (simulate output projection)
        proj = torch.matmul(output.reshape(1, -1),
                          torch.randn(num_heads * head_dim, num_heads * head_dim,
                                    device=device, dtype=torch.float16))
        
        torch.cuda.synchronize(device)
        elapsed = time.time() - start
        
        # Calculate tokens per second
        tps = 1.0 / elapsed if elapsed > 0 else 0
        
        results.append({
            'iteration': i,
            'time_sec': elapsed,
            'time_ms': elapsed * 1000,
            'tokens_per_sec': tps
        })
        
        del query, attn_scores, attn_probs, output, proj
        time.sleep(0.05)
    
    del k_cache, v_cache
    return results


def generate_plots(baseline, contended):
    """Generate comprehensive visualization"""
    
    baseline_times = [r['time_ms'] for r in baseline]
    contended_times = [r['time_ms'] for r in contended]
    baseline_tps = [r['tokens_per_sec'] for r in baseline]
    contended_tps = [r['tokens_per_sec'] for r in contended]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('GPU 2 Contention: vLLM Decode Workload', fontsize=16, fontweight='bold')
    
    # Plot 1: Token generation latency
    ax1 = axes[0, 0]
    bp1 = ax1.boxplot([baseline_times, contended_times],
                       tick_labels=['Baseline\n(No Contention)', 'Contended\n(With Traffic)'],
                       patch_artist=True)
    bp1['boxes'][0].set_facecolor('lightgreen')
    bp1['boxes'][1].set_facecolor('lightcoral')
    ax1.set_ylabel('Time Per Token (ms)', fontsize=12)
    ax1.set_title('Decode Latency (TPOT)', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    baseline_mean = np.mean(baseline_times)
    contended_mean = np.mean(contended_times)
    slowdown = contended_mean / baseline_mean
    ax1.text(0.5, 0.95, f'Slowdown: {slowdown:.2f}x',
             transform=ax1.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=11, fontweight='bold')
    
    # Plot 2: Throughput
    ax2 = axes[0, 1]
    bp2 = ax2.boxplot([baseline_tps, contended_tps],
                       tick_labels=['Baseline', 'Contended'],
                       patch_artist=True)
    bp2['boxes'][0].set_facecolor('lightgreen')
    bp2['boxes'][1].set_facecolor('lightcoral')
    ax2.set_ylabel('Tokens/Second', fontsize=12)
    ax2.set_title('Decode Throughput', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    tps_reduction = (1 - np.mean(contended_tps) / np.mean(baseline_tps)) * 100
    ax2.text(0.5, 0.95, f'Throughput Drop: {tps_reduction:.1f}%',
             transform=ax2.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=11, fontweight='bold')
    
    # Plot 3: Time series baseline
    ax3 = axes[1, 0]
    ax3.plot(range(len(baseline_times)), baseline_times, 'o-',
             color='green', linewidth=2, markersize=6, label='Baseline')
    ax3.axhline(baseline_mean, color='green', linestyle='--', alpha=0.7,
                label=f'Mean: {baseline_mean:.2f}ms')
    ax3.fill_between(range(len(baseline_times)),
                     baseline_mean - np.std(baseline_times),
                     baseline_mean + np.std(baseline_times),
                     alpha=0.2, color='green')
    ax3.set_xlabel('Token Number', fontsize=12)
    ax3.set_ylabel('Time Per Token (ms)', fontsize=12)
    ax3.set_title('Baseline: Stable Decode', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Time series contended
    ax4 = axes[1, 1]
    ax4.plot(range(len(contended_times)), contended_times, 'o-',
             color='red', linewidth=2, markersize=6, label='Contended')
    ax4.axhline(contended_mean, color='red', linestyle='--', alpha=0.7,
                label=f'Mean: {contended_mean:.2f}ms')
    ax4.fill_between(range(len(contended_times)),
                     contended_mean - np.std(contended_times),
                     contended_mean + np.std(contended_times),
                     alpha=0.2, color='red')
    ax4.set_xlabel('Token Number', fontsize=12)
    ax4.set_ylabel('Time Per Token (ms)', fontsize=12)
    ax4.set_title('Contended: Degraded Decode', fontsize=13, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plot_file = f'plots/gpu2_vllm_contention_{timestamp}.png'
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"✓ Plot: {plot_file}")
    plt.close()
    
    return plot_file


def save_metrics(baseline, contended):
    """Save metrics"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # CSV files
    baseline_file = f'metrics/gpu2_vllm_baseline_{timestamp}.csv'
    with open(baseline_file, 'w') as f:
        f.write('iteration,time_ms,tokens_per_sec\n')
        for r in baseline:
            f.write(f"{r['iteration']},{r['time_ms']:.6f},{r['tokens_per_sec']:.2f}\n")
    
    contended_file = f'metrics/gpu2_vllm_contended_{timestamp}.csv'
    with open(contended_file, 'w') as f:
        f.write('iteration,time_ms,tokens_per_sec\n')
        for r in contended:
            f.write(f"{r['iteration']},{r['time_ms']:.6f},{r['tokens_per_sec']:.2f}\n")
    
    # JSON summary
    summary = {
        'timestamp': timestamp,
        'baseline': {
            'mean_tpot_ms': float(np.mean([r['time_ms'] for r in baseline])),
            'std_tpot_ms': float(np.std([r['time_ms'] for r in baseline])),
            'mean_tps': float(np.mean([r['tokens_per_sec'] for r in baseline])),
        },
        'contended': {
            'mean_tpot_ms': float(np.mean([r['time_ms'] for r in contended])),
            'std_tpot_ms': float(np.std([r['time_ms'] for r in contended])),
            'mean_tps': float(np.mean([r['tokens_per_sec'] for r in contended])),
        },
        'impact': {
            'slowdown_factor': float(np.mean([r['time_ms'] for r in contended]) / np.mean([r['time_ms'] for r in baseline])),
            'throughput_reduction_pct': float((1 - np.mean([r['tokens_per_sec'] for r in contended]) / np.mean([r['tokens_per_sec'] for r in baseline])) * 100),
        }
    }
    
    summary_file = f'metrics/gpu2_vllm_summary_{timestamp}.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✓ Metrics: {baseline_file}, {contended_file}")
    print(f"✓ Summary: {summary_file}")


def main():
    print("="*80)
    print("GPU 2 CONTENTION TEST: vLLM Decode Workload")
    print("="*80)
    print()
    
    gpu_id = 2
    
    # Test 1: Baseline
    print("[1/2] Baseline decode performance (no contention)...")
    baseline = measure_decode_performance(gpu_id=gpu_id, num_iterations=30, warmup=5)
    baseline_tpot = np.mean([r['time_ms'] for r in baseline])
    baseline_tps = np.mean([r['tokens_per_sec'] for r in baseline])
    print(f"  ✓ TPOT: {baseline_tpot:.2f}ms, Throughput: {baseline_tps:.0f} tokens/s")
    print()
    
    time.sleep(2)
    
    # Test 2: With contention
    print("[2/2] Decode performance with vLLM-like contention...")
    injector = VLLMContentionInjector(gpu_id=gpu_id, intensity=0.7)
    injector.start()
    time.sleep(5)  # Let contention stabilize
    
    contended = measure_decode_performance(gpu_id=gpu_id, num_iterations=30, warmup=5)
    injector.stop()
    
    contended_tpot = np.mean([r['time_ms'] for r in contended])
    contended_tps = np.mean([r['tokens_per_sec'] for r in contended])
    print(f"  ✓ TPOT: {contended_tpot:.2f}ms, Throughput: {contended_tps:.0f} tokens/s")
    print()
    
    # Generate plots
    print("="*80)
    print("GENERATING PLOTS")
    print("="*80)
    generate_plots(baseline, contended)
    print()
    
    # Save metrics
    print("="*80)
    print("SAVING METRICS")
    print("="*80)
    save_metrics(baseline, contended)
    print()
    
    # Summary
    print("="*80)
    print("SUMMARY")
    print("="*80)
    print()
    slowdown = contended_tpot / baseline_tpot
    throughput_drop = (1 - contended_tps / baseline_tps) * 100
    
    print(f"Baseline (Clean GPU):")
    print(f"  TPOT: {baseline_tpot:.2f}ms/token")
    print(f"  Throughput: {baseline_tps:.0f} tokens/s")
    print()
    print(f"Contended (With Traffic):")
    print(f"  TPOT: {contended_tpot:.2f}ms/token")
    print(f"  Throughput: {contended_tps:.0f} tokens/s")
    print()
    print(f"Impact:")
    print(f"  Slowdown: {slowdown:.2f}x")
    print(f"  Throughput Drop: {throughput_drop:.1f}%")
    print()
    
    if slowdown >= 1.5:
        print("✅ STRONG CONTENTION EFFECT")
        print("   GPU 2 shows significant straggler behavior!")
        print("   Ready for migration testing.")
    elif slowdown >= 1.2:
        print("✅ MODERATE CONTENTION EFFECT")
        print("   Visible performance degradation for straggler detection.")
    else:
        print("⚠️  WEAK CONTENTION EFFECT")
        print("   Limited degradation - may need adjustment.")
    
    print()
    print("="*80)
    print("TEST COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
