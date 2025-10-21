"""Baseline experiment."""

from src.workload.generator import WorkloadGenerator
from src.orchestrator.client import OrchestrationClient
from config.experiment_config import EXPERIMENT_CONFIG

def run_baseline():
    """Run baseline experiment."""
    generator = WorkloadGenerator(EXPERIMENT_CONFIG)
    client = OrchestrationClient()
    
    # Implementation
    raise NotImplementedError

if __name__ == "__main__":
    run_baseline()