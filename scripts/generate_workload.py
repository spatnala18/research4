#!/usr/bin/env python3
"""
Generate synthetic workload for straggler experiments.

Usage:
    python scripts/generate_workload.py
    python scripts/generate_workload.py --num-requests 200 --seed 123
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.common.utils import load_yaml_config, ensure_dir
from src.common.types import WorkloadConfig
from src.workload.generator import WorkloadGenerator


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic workload')
    parser.add_argument(
        '--config',
        default='config/experiment_config.yaml',
        help='Path to experiment config (default: config/experiment_config.yaml)'
    )
    parser.add_argument(
        '--num-requests',
        type=int,
        help='Override number of requests (default: from config)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        help='Override random seed (default: from config)'
    )
    parser.add_argument(
        '--output',
        help='Output path (default: data/workloads/synth_<num>req_seed<seed>.json)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config_path = project_root / args.config
    config_dict = load_yaml_config(str(config_path))
    workload_cfg_dict = config_dict['workload']
    
    # Apply overrides
    if args.num_requests:
        workload_cfg_dict['num_requests'] = args.num_requests
    if args.seed:
        workload_cfg_dict['seed'] = args.seed
    
    # Create WorkloadConfig
    workload_config = WorkloadConfig.from_dict(workload_cfg_dict)
    
    # Determine output path
    if args.output:
        output_path = project_root / args.output
    else:
        workload_dir = project_root / config_dict['paths']['workloads']
        ensure_dir(workload_dir)
        filename = f"synth_{workload_config.num_requests}req_seed{workload_config.seed}.json"
        output_path = workload_dir / filename
    
    # Generate workload
    print(f"Generating workload with {workload_config.num_requests} requests (seed={workload_config.seed})...")
    generator = WorkloadGenerator(workload_config)
    requests = generator.generate()
    
    # Save to file
    generator.save_workload(requests, str(output_path))
    print(f"\n✓ Workload generation complete!")


if __name__ == '__main__':
    main()
