#!/usr/bin/env python3
"""
Quick test of the request submitter with a small workload
"""

import asyncio
from workload_generator import WorkloadGenerator
from request_submitter import RequestSubmitter


async def test_small_workload():
    """Test with a very small workload"""
    print("=" * 80)
    print("Testing Request Submitter with Small Workload")
    print("=" * 80)
    
    # Create a minimal workload
    generator = WorkloadGenerator()
    
    # Override settings for quick test
    generator.num_initial_smalls = 5  # Just 5 small requests
    generator.straggler_tokens = 1000  # Shorter straggler for testing
    
    # Generate small workload (5s continuous)
    workload = generator.generate_full_workload(continuous_duration=5)
    
    print(f"\nTest workload:")
    print(f"  Initial: {len(workload['initial_batch'])} requests")
    print(f"  Continuous: {len(workload['continuous_requests'])} requests")
    print(f"  Total: {len(workload['initial_batch']) + len(workload['continuous_requests'])} requests")
    
    # Run with submitter
    print("\n" + "=" * 80)
    print("Running Simulation")
    print("=" * 80)
    
    submitter = RequestSubmitter(dry_run=True)
    await submitter.run_workload(workload)
    
    # Print results
    submitter.print_results_summary()
    submitter.save_results("experiment_results.json")
    
    print("\n✅ Test complete!")


if __name__ == "__main__":
    asyncio.run(test_small_workload())
