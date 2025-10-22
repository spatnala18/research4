#!/usr/bin/env python3
"""
Run experiment with load injection.

This script:
1. Starts load injector on GPU 1
2. Loads workload JSON
3. Sends requests to vLLM (with contention)
4. Collects token events and metrics
5. Saves results to data/runs/injected_<preset>_<timestamp>/

Prerequisites:
- vLLM instances must be running (run scripts/start_vllm_instances.sh first)
- Workload JSON must exist (run scripts/generate_workload.py first)

Usage:
    python experiments/run_injected.py --workload data/workloads/synth_100req_seed42.json --preset medium
    python experiments/run_injected.py --workload data/workloads/synth_100req_seed42.json --preset heavy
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
from src.workload.injector import LoadInjector
from src.orchestrator.client import OrchestratorClient
from src.orchestrator.metrics import MetricsCollector

logger = setup_logging(__name__)


async def run_injected_experiment(
    workload_path: str,
    output_dir: str,
    endpoint: str,
    injector_preset: str = "medium"
):
    """Run experiment with load injection.
    
    Args:
        workload_path: Path to workload JSON file
        output_dir: Directory to save results
        endpoint: vLLM endpoint URL to send requests to
        injector_preset: Injector intensity ("medium" or "heavy")
    """
    # Load workload
    logger.info(f"Loading workload from {workload_path}")
    requests = WorkloadGenerator.load_workload(workload_path)
    logger.info(f"Loaded {len(requests)} requests")
    
    # Start load injector
    logger.info(f"Starting load injector ({injector_preset} preset)...")
    injector = LoadInjector(gpu_id=1, port=9999)
    try:
        injector.start(preset=injector_preset)
        
        # Start injector traffic in background
        await injector.start_traffic()
        
        # Wait a bit for injector to stabilize
        logger.info("Warming up injector (10s)...")
        await asyncio.sleep(10)
        
        # Create orchestrator client (aggregated mode)
        logger.info(f"Using endpoint: {endpoint}")
        client = OrchestratorClient(
            decode_url=endpoint,
            use_disaggregated=False  # Aggregated inference mode
        )
        
        # Run workload
        logger.info(f"Starting experiment with {injector_preset} injection...")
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
        
        # Get injector config
        injector_config = {
            "preset": injector_preset,
            "gpu_id": 1,
            "port": 9999,
            "model": "facebook/opt-125m"
        }
        
        # Create and save run manifest
        manifest = RunManifest(
            run_id=Path(output_dir).name,
            run_type=f"injected_{injector_preset}",
            timestamp=datetime.now().isoformat(),
            workload_path=workload_path,
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            max_model_len=4096,
            num_requests=len(requests),
            injector_config=injector_config,
            vllm_config={
                "prefill_port": 8100,
                "decode_port": 8200,
                "gpu_memory_utilization": 0.65
            },
            notes=f"Run with {injector_preset} load injection on GPU 1"
        )
        manifest_path = Path(output_dir) / "run_manifest.json"
        manifest.save(str(manifest_path))
        
        # Print summary
        MetricsCollector.print_summary(metrics)
        
        logger.info(f"\n✓ Injected experiment complete!")
        logger.info(f"Results saved to: {output_dir}")
    
    finally:
        # Always stop injector
        logger.info("Stopping load injector...")
        injector.stop()


def main():
    parser = argparse.ArgumentParser(description='Run experiment with load injection')
    parser.add_argument(
        '--workload',
        required=True,
        help='Path to workload JSON file'
    )
    parser.add_argument(
        '--endpoint',
        default='http://localhost:8200/v1',
        help='vLLM endpoint URL (default: http://localhost:8200/v1 - primary GPU 1)'
    )
    parser.add_argument(
        '--preset',
        choices=['medium', 'heavy'],
        default='medium',
        help='Injector intensity preset (default: medium)'
    )
    parser.add_argument(
        '--output-dir',
        help='Output directory (default: data/runs/injected_<preset>_<timestamp>)'
    )
    
    args = parser.parse_args()
    
    # Determine output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = str(project_root / "data" / "runs" / f"injected_{args.preset}_{timestamp}")
    
    # Run experiment
    asyncio.run(run_injected_experiment(args.workload, output_dir, args.endpoint, args.preset))


if __name__ == '__main__':
    main()
