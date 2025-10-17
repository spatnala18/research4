"""
Experiment runner for comparing routing strategies.

This script runs the full experiment:
1. Load synthetic workload
2. Run with input_length router (baseline - ignores output length)
3. Run with load_aware router (oracle - knows output length)
4. Compare results and prove hypothesis
"""

import sys
import json
import logging
import asyncio
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.disaggregated.request import Request
from src.disaggregated.prefill_cluster import PrefillCluster
from src.disaggregated.decode_cluster import DecodeCluster
from src.disaggregated.router import create_router

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Runs comparative experiments with different routing strategies."""
    
    def __init__(
        self,
        model_name: str = "microsoft/DialoGPT-small",
        prefill_gpu: int = 0,
        decode_gpus: List[int] = [1, 2, 3],
        gpu_memory_utilization: float = 0.25
    ):
        self.model_name = model_name
        self.prefill_gpu = prefill_gpu
        self.decode_gpus = decode_gpus
        self.gpu_memory_utilization = gpu_memory_utilization
        
        self.prefill_cluster = None
        self.decode_cluster = None
    
    def setup(self):
        """Initialize clusters (load models once)."""
        logger.info("=" * 70)
        logger.info("Setting up clusters...")
        logger.info("=" * 70)
        
        # Initialize prefill cluster
        logger.info(f"\n1. Prefill Cluster (GPU {self.prefill_gpu})...")
        self.prefill_cluster = PrefillCluster(
            model_name=self.model_name,
            gpu_id=self.prefill_gpu,
            gpu_memory_utilization=self.gpu_memory_utilization
        )
        logger.info("  ✓ Prefill cluster ready")
        
        # Initialize decode cluster
        logger.info(f"\n2. Decode Cluster (GPUs {self.decode_gpus})...")
        self.decode_cluster = DecodeCluster(
            model_name=self.model_name,
            gpu_ids=self.decode_gpus,
            gpu_memory_utilization=self.gpu_memory_utilization
        )
        logger.info(f"  ✓ Decode cluster ready with {len(self.decode_gpus)} GPUs")
        
        logger.info("\n" + "=" * 70)
        logger.info("✅ SETUP COMPLETE")
        logger.info("=" * 70)
    
    async def run_experiment(
        self,
        workload: List[Dict],
        router_type: str,
        experiment_name: str
    ) -> Dict:
        """Run experiment with a specific router."""
        
        logger.info("\n" + "=" * 70)
        logger.info(f"Experiment: {experiment_name}")
        logger.info(f"Router: {router_type}")
        logger.info(f"Workload size: {len(workload)} requests")
        logger.info("=" * 70)
        
        # Create requests
        requests = []
        for sample in workload:
            req = Request(
                request_id=sample['id'],
                prompt=sample['input'],
                max_tokens=sample['output_length'],  # Use actual output length
                ground_truth_output_tokens=sample['output_length']  # For oracle router
            )
            req.mark_arrived()
            requests.append(req)
        
        # Create router
        router = create_router(router_type, num_gpus=len(self.decode_gpus))
        
        # Phase 1: Prefill
        logger.info("\n1. Prefill Phase...")
        logger.info("-" * 70)
        for i, req in enumerate(requests):
            self.prefill_cluster.process_request(req)
            if (i + 1) % 50 == 0:
                logger.info(f"  Processed {i+1}/{len(requests)} requests")
        
        prefill_stats = self.prefill_cluster.get_stats()
        logger.info(f"  ✓ Prefill complete: {prefill_stats['total_requests']} requests")
        logger.info(f"    Throughput: {prefill_stats.get('prefill_throughput_tokens_per_sec', 0):.1f} tokens/s")
        
        # Phase 2: Routing
        logger.info("\n2. Routing Phase...")
        logger.info("-" * 70)
        for req in requests:
            # Get current loads from all decode GPUs
            loads = [gpu.get_total_load() for gpu in self.decode_cluster.gpus]
            
            # Route request
            gpu_id = router.route(req, loads)
            
            # Add to selected GPU
            self.decode_cluster.route_and_add(req, gpu_id)
        
        logger.info(f"  ✓ Routing complete: {len(requests)} requests routed")
        
        # Show routing distribution
        routing_dist = [0] * len(self.decode_gpus)
        for req in requests:
            if req.assigned_gpu_id is not None:
                routing_dist[req.assigned_gpu_id] += 1
        
        logger.info(f"  Distribution: {routing_dist}")
        
        # Phase 3: Decode
        logger.info("\n3. Decode Phase...")
        logger.info("-" * 70)
        await self.decode_cluster.process_all()
        
        decode_stats = self.decode_cluster.get_cluster_stats()
        logger.info(f"  ✓ Decode complete: {decode_stats['total_requests']} requests")
        logger.info(f"    Throughput: {decode_stats['total_throughput']:.1f} tokens/s")
        
        # Collect metrics
        logger.info("\n4. Collecting Metrics...")
        logger.info("-" * 70)
        
        ttfts = []
        tbts = []  # All per-token TBTs
        tbt_means = []  # Mean TBT per request
        e2e_latencies = []
        
        for req in requests:
            if req.ttft is not None:
                ttfts.append(req.ttft)
            
            if req.tbt_list:
                tbts.extend(req.tbt_list)
                tbt_means.append(req.tbt_mean)
            
            if req.e2e_latency is not None:
                e2e_latencies.append(req.e2e_latency)
        
        results = {
            'experiment_name': experiment_name,
            'router_type': router_type,
            'workload_size': len(workload),
            'timestamp': datetime.now().isoformat(),
            
            # Prefill stats
            'prefill_throughput': prefill_stats.get('prefill_throughput_tokens_per_sec', 0),
            'prefill_avg_latency': prefill_stats.get('avg_prefill_latency', 0),
            
            # Decode stats
            'decode_throughput': decode_stats['total_throughput'],
            'routing_distribution': routing_dist,
            
            # Latency metrics
            'ttft': {
                'count': len(ttfts),
                'mean': float(np.mean(ttfts)) if ttfts else None,
                'median': float(np.median(ttfts)) if ttfts else None,
                'std': float(np.std(ttfts)) if ttfts else None,
                'p50': float(np.percentile(ttfts, 50)) if ttfts else None,
                'p95': float(np.percentile(ttfts, 95)) if ttfts else None,
                'p99': float(np.percentile(ttfts, 99)) if ttfts else None,
            },
            'tbt': {
                'count': len(tbts),
                'mean': float(np.mean(tbts)) if tbts else None,
                'median': float(np.median(tbts)) if tbts else None,
                'std': float(np.std(tbts)) if tbts else None,
                'p50': float(np.percentile(tbts, 50)) if tbts else None,
                'p95': float(np.percentile(tbts, 95)) if tbts else None,
                'p99': float(np.percentile(tbts, 99)) if tbts else None,
            },
            'tbt_mean_per_request': {
                'count': len(tbt_means),
                'mean': float(np.mean(tbt_means)) if tbt_means else None,
                'p95': float(np.percentile(tbt_means, 95)) if tbt_means else None,
                'p99': float(np.percentile(tbt_means, 99)) if tbt_means else None,
            },
            'e2e_latency': {
                'count': len(e2e_latencies),
                'mean': float(np.mean(e2e_latencies)) if e2e_latencies else None,
                'p95': float(np.percentile(e2e_latencies, 95)) if e2e_latencies else None,
                'p99': float(np.percentile(e2e_latencies, 99)) if e2e_latencies else None,
            },
            
            # Per-request details
            'requests': [req.to_dict() for req in requests]
        }
        
        # Print summary
        logger.info(f"\n  TTFT:  mean={results['ttft']['mean']:.3f}s, p95={results['ttft']['p95']:.3f}s, p99={results['ttft']['p99']:.3f}s")
        logger.info(f"  TBT:   mean={results['tbt']['mean']:.4f}s, p95={results['tbt']['p95']:.4f}s, p99={results['tbt']['p99']:.4f}s")
        logger.info(f"  E2E:   mean={results['e2e_latency']['mean']:.3f}s, p95={results['e2e_latency']['p95']:.3f}s")
        
        logger.info("\n" + "=" * 70)
        logger.info("✅ EXPERIMENT COMPLETE")
        logger.info("=" * 70)
        
        return results
    
    def cleanup(self):
        """Cleanup resources."""
        # vLLM handles cleanup automatically
        pass


def compare_results(baseline_results: Dict, oracle_results: Dict):
    """Compare results between baseline and oracle routing."""
    
    logger.info("\n" + "=" * 70)
    logger.info("COMPARATIVE ANALYSIS")
    logger.info("=" * 70)
    
    logger.info("\n1. Routing Strategy Comparison")
    logger.info("-" * 70)
    logger.info(f"  Baseline: {baseline_results['router_type']}")
    logger.info(f"  Oracle:   {oracle_results['router_type']}")
    
    logger.info("\n2. Time to First Token (TTFT)")
    logger.info("-" * 70)
    logger.info(f"  Baseline: p95={baseline_results['ttft']['p95']:.3f}s, p99={baseline_results['ttft']['p99']:.3f}s")
    logger.info(f"  Oracle:   p95={oracle_results['ttft']['p95']:.3f}s, p99={oracle_results['ttft']['p99']:.3f}s")
    
    ttft_p95_improvement = (baseline_results['ttft']['p95'] - oracle_results['ttft']['p95']) / baseline_results['ttft']['p95'] * 100
    ttft_p99_improvement = (baseline_results['ttft']['p99'] - oracle_results['ttft']['p99']) / baseline_results['ttft']['p99'] * 100
    logger.info(f"  Improvement: p95={ttft_p95_improvement:+.1f}%, p99={ttft_p99_improvement:+.1f}%")
    
    logger.info("\n3. Time Between Tokens (TBT) - KEY METRIC")
    logger.info("-" * 70)
    logger.info(f"  Baseline: p95={baseline_results['tbt']['p95']:.4f}s, p99={baseline_results['tbt']['p99']:.4f}s")
    logger.info(f"  Oracle:   p95={oracle_results['tbt']['p95']:.4f}s, p99={oracle_results['tbt']['p99']:.4f}s")
    
    tbt_p95_improvement = (baseline_results['tbt']['p95'] - oracle_results['tbt']['p95']) / baseline_results['tbt']['p95'] * 100
    tbt_p99_improvement = (baseline_results['tbt']['p99'] - oracle_results['tbt']['p99']) / baseline_results['tbt']['p99'] * 100
    logger.info(f"  Improvement: p95={tbt_p95_improvement:+.1f}%, p99={tbt_p99_improvement:+.1f}%")
    
    logger.info("\n4. End-to-End Latency")
    logger.info("-" * 70)
    logger.info(f"  Baseline: p95={baseline_results['e2e_latency']['p95']:.3f}s, p99={baseline_results['e2e_latency']['p99']:.3f}s")
    logger.info(f"  Oracle:   p95={oracle_results['e2e_latency']['p95']:.3f}s, p99={oracle_results['e2e_latency']['p99']:.3f}s")
    
    e2e_p95_improvement = (baseline_results['e2e_latency']['p95'] - oracle_results['e2e_latency']['p95']) / baseline_results['e2e_latency']['p95'] * 100
    logger.info(f"  Improvement: p95={e2e_p95_improvement:+.1f}%")
    
    logger.info("\n5. Hypothesis Validation")
    logger.info("=" * 70)
    
    hypothesis = """
    HYPOTHESIS: Routers that consider only input load and ignore decode/output 
    load will result in higher tail Time-Between-Tokens (TBT).
    """
    logger.info(hypothesis)
    
    if tbt_p95_improvement > 0 or tbt_p99_improvement > 0:
        logger.info("✅ HYPOTHESIS VALIDATED!")
        logger.info(f"   Load-aware (oracle) routing reduced tail TBT:")
        logger.info(f"   - P95: {tbt_p95_improvement:.1f}% improvement")
        logger.info(f"   - P99: {tbt_p99_improvement:.1f}% improvement")
        logger.info("\n   WHY: Input-only routing doesn't know output length, so it")
        logger.info("   can route short inputs with long outputs to busy GPUs,")
        logger.info("   causing queue buildup and high tail latency.")
    else:
        logger.info("⚠️  Hypothesis not clearly validated in this run.")
        logger.info("   This can happen with small workloads or when distribution")
        logger.info("   doesn't create enough load imbalance.")
    
    logger.info("\n" + "=" * 70)
    
    return {
        'ttft_p95_improvement_pct': ttft_p95_improvement,
        'ttft_p99_improvement_pct': ttft_p99_improvement,
        'tbt_p95_improvement_pct': tbt_p95_improvement,
        'tbt_p99_improvement_pct': tbt_p99_improvement,
        'e2e_p95_improvement_pct': e2e_p95_improvement,
        'hypothesis_validated': tbt_p95_improvement > 0 or tbt_p99_improvement > 0
    }


async def main(
    workload_path: str = "data/synthetic_workload.json",
    output_dir: str = "experiments/results"
):
    """Main experiment runner."""
    
    logger.info("=" * 70)
    logger.info("DISAGGREGATED PREFILL/DECODE ROUTING EXPERIMENT")
    logger.info("=" * 70)
    
    # Load workload
    logger.info(f"\n1. Loading workload from {workload_path}...")
    logger.info("-" * 70)
    
    with open(workload_path, 'r') as f:
        workload_data = json.load(f)
    
    workload = workload_data['samples']
    logger.info(f"  ✓ Loaded {len(workload)} samples")
    logger.info(f"    Input lengths: {workload_data['metadata']['input_stats']['p50']:.0f} (p50) to {workload_data['metadata']['input_stats']['p95']:.0f} (p95)")
    logger.info(f"    Output lengths: {workload_data['metadata']['output_stats']['p50']:.0f} (p50) to {workload_data['metadata']['output_stats']['p95']:.0f} (p95)")
    logger.info(f"    Correlation: {workload_data['metadata']['correlation']:.3f}")
    
    # Initialize runner
    logger.info("\n2. Initializing experiment runner...")
    logger.info("-" * 70)
    
    runner = ExperimentRunner(
        model_name="microsoft/DialoGPT-small",
        prefill_gpu=0,
        decode_gpus=[1, 2, 3],
        gpu_memory_utilization=0.25
    )
    
    runner.setup()
    
    # Run baseline experiment (input-length only)
    logger.info("\n" + "=" * 70)
    logger.info("BASELINE: Input-Length Router")
    logger.info("=" * 70)
    
    baseline_results = await runner.run_experiment(
        workload=workload,
        router_type="input_length",
        experiment_name="baseline_input_only"
    )
    
    # Run oracle experiment (load-aware with output length)
    logger.info("\n" + "=" * 70)
    logger.info("ORACLE: Load-Aware Router (with output length)")
    logger.info("=" * 70)
    
    oracle_results = await runner.run_experiment(
        workload=workload,
        router_type="load_aware",
        experiment_name="oracle_load_aware"
    )
    
    # Compare results
    comparison = compare_results(baseline_results, oracle_results)
    
    # Save results
    logger.info("\n3. Saving results...")
    logger.info("-" * 70)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    results_file = output_path / f"experiment_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump({
            'baseline': baseline_results,
            'oracle': oracle_results,
            'comparison': comparison
        }, f, indent=2)
    
    logger.info(f"  ✓ Saved results to {results_file}")
    
    # Cleanup
    runner.cleanup()
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ ALL EXPERIMENTS COMPLETE")
    logger.info("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run routing experiment")
    parser.add_argument(
        '--workload',
        type=str,
        default='data/synthetic_workload.json',
        help='Path to workload file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='experiments/results',
        help='Output directory for results'
    )
    
    args = parser.parse_args()
    
    asyncio.run(main(
        workload_path=args.workload,
        output_dir=args.output_dir
    ))
