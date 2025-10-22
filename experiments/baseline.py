#!/usr/bin/env python3
"""
Run baseline experiment (no load injection).

This script:
1. Loads workload JSON
2. Sends requests to vLLM
3. Collects token events and metrics
4. Saves results to data/runs/baseline_<timestamp>/

Prerequisites:
- vLLM instances must be running (run scripts/start_vllm_instances.sh first)
- Workload JSON must exist (run scripts/generate_workload.py first)

Usage:
    python experiments/baseline.py --workload data/workloads/synth_100req_seed42.json
"""

import argparse
import asyncio
import time
from pathlib import Path
from datetime import datetime
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.common.utils import load_yaml_config, ensure_dir, setup_logging
from src.common.types import RunManifest
from src.workload.generator import WorkloadGenerator
from src.orchestrator.client import OrchestratorClient
from src.orchestrator.metrics import MetricsCollector

logger = setup_logging(__name__)


async def run_baseline_experiment(workload_path: str, output_dir: str, endpoint: str):
    """Run baseline experiment without load injection.
    
    Args:
        workload_path: Path to workload JSON file
        output_dir: Directory to save results
        endpoint: vLLM endpoint URL to send requests to
    """
    # Load workload
    logger.info(f"Loading workload from {workload_path}")
    requests = WorkloadGenerator.load_workload(workload_path)
    logger.info(f"Loaded {len(requests)} requests")
    
    # Create orchestrator client (aggregated mode)
    logger.info(f"Using endpoint: {endpoint}")
    client = OrchestratorClient(
        decode_url=endpoint,
        use_disaggregated=False  # Aggregated inference mode
    )
    
    # Run workload
    logger.info("Starting baseline experiment...")
    start_time = time.monotonic()
    token_events = await client.run_workload(requests)
    
    # Compute metrics
    logger.info("Computing metrics...")
    metrics = MetricsCollector.aggregate_all_metrics(
        requests, token_events, start_time
    )
    
    # Save results
    ensure_dir(output_dir)
    
    # Save token events (JSONL)
    token_events_path = Path(output_dir) / "token_events.jsonl"
    MetricsCollector.save_token_events(token_events, str(token_events_path))
    
    # Save request metrics (JSON)
    metrics_path = Path(output_dir) / "request_metrics.json"
    MetricsCollector.save_request_metrics(metrics, str(metrics_path))
    
    # Create and save run manifest
    manifest = RunManifest(
        run_id=Path(output_dir).name,
        run_type="baseline",
        timestamp=datetime.now().isoformat(),
        workload_path=workload_path,
        model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        max_model_len=4096,
        num_requests=len(requests),
        injector_config=None,
        vllm_config={
            "prefill_port": 8100,
            "decode_port": 8200,
            "gpu_memory_utilization": 0.65
        },
        notes="Baseline run without load injection"
    )
    manifest_path = Path(output_dir) / "run_manifest.json"
    manifest.save(str(manifest_path))
    
    # Print summary
    MetricsCollector.print_summary(metrics)
    
    logger.info(f"\n✓ Baseline experiment complete!")
    logger.info(f"Results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Run baseline experiment')
    parser.add_argument(
        '--workload',
        required=True,
        help='Path to workload JSON file'
    )
    parser.add_argument(
        '--endpoint',
        default='http://localhost:8100/v1',
        help='vLLM endpoint URL (default: http://localhost:8100/v1 - clean GPU 0)'
    )
    parser.add_argument(
        '--output-dir',
        help='Output directory (default: data/runs/baseline_<timestamp>)'
    )
    
    args = parser.parse_args()
    
    # Determine output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = str(project_root / "data" / "runs" / f"baseline_{timestamp}")
    
    # Run experiment
    asyncio.run(run_baseline_experiment(args.workload, output_dir, args.endpoint))


if __name__ == '__main__':
    main()
