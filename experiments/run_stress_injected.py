#!/usr/bin/env python3
"""
Run experiment with GPU stress injection (simplified version).

Instead of using vLLM injector, uses simple matrix multiplication stress.
"""

import argparse
import asyncio
import subprocess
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


async def run_stress_injected_experiment(
    workload_path: str,
    output_dir: str,
    endpoint: str,
    stress_intensity: str = "medium"
):
    """Run experiment with GPU stress injection.
    
    Args:
        workload_path: Path to workload JSON file
        output_dir: Directory to save results
        endpoint: vLLM endpoint URL to send requests to
        stress_intensity: Stress intensity ("low", "medium", or "heavy")
    """
    # Load workload
    logger.info(f"Loading workload from {workload_path}")
    requests = WorkloadGenerator.load_workload(workload_path)
    logger.info(f"Loaded {len(requests)} requests")
    
    # Start GPU stress script
    logger.info(f"Starting GPU stress ({stress_intensity} intensity) on GPU 1...")
    stress_process = subprocess.Popen(
        [
            sys.executable,
            str(project_root / "scripts" / "stress_gpu.py"),
            "--gpu", "1",
            "--intensity", stress_intensity,
            "--duration", "0"  # Run indefinitely
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT
    )
    
    try:
        # Wait a bit for stress to stabilize
        logger.info("Warming up stress (5s)...")
        await asyncio.sleep(5)
        
        # Create orchestrator client (aggregated mode)
        logger.info(f"Using endpoint: {endpoint}")
        client = OrchestratorClient(
            decode_url=endpoint,
            use_disaggregated=False  # Aggregated inference mode
        )
        
        # Run workload
        logger.info(f"Starting experiment with {stress_intensity} stress injection...")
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
        
        # Get stress config
        stress_config = {
            "type": "gpu_stress",
            "intensity": stress_intensity,
            "gpu_id": 1,
            "method": "matrix_multiplication"
        }
        
        # Create and save run manifest
        manifest = RunManifest(
            run_id=Path(output_dir).name,
            run_type=f"stress_injected_{stress_intensity}",
            timestamp=datetime.now().isoformat(),
            workload_path=workload_path,
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            max_model_len=4096,
            num_requests=len(requests),
            injector_config=stress_config,
            vllm_config={
                "port": 8200,
                "gpu_memory_utilization": 0.65
            },
            notes=f"Run with {stress_intensity} GPU stress on GPU 1"
        )
        manifest_path = Path(output_dir) / "run_manifest.json"
        manifest.save(str(manifest_path))
        
        # Print summary
        MetricsCollector.print_summary(metrics)
        
        logger.info(f"\n✓ Stress-injected experiment complete!")
        logger.info(f"Results saved to: {output_dir}")
    
    finally:
        # Always stop stress
        logger.info("Stopping GPU stress...")
        stress_process.terminate()
        try:
            stress_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            stress_process.kill()
        logger.info("✓ Stress stopped")


def main():
    parser = argparse.ArgumentParser(description='Run experiment with GPU stress injection')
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
        '--intensity',
        choices=['low', 'medium', 'heavy'],
        default='medium',
        help='Stress intensity (default: medium)'
    )
    parser.add_argument(
        '--output-dir',
        help='Output directory (default: data/runs/stress_<intensity>_<timestamp>)'
    )
    
    args = parser.parse_args()
    
    # Determine output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = str(project_root / "data" / "runs" / f"stress_{args.intensity}_{timestamp}")
    
    # Run experiment
    asyncio.run(run_stress_injected_experiment(
        args.workload, output_dir, args.endpoint, args.intensity
    ))


if __name__ == '__main__':
    main()
