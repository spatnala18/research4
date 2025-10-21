"""Ablation studies."""

from src.orchestrator.client import OrchestrationClient
from src.workload.generator import WorkloadGenerator
from src.workload.injector import StragglerInjector

def run_ablation():
    """Run ablation studies."""
    client = OrchestrationClient()
    generator = WorkloadGenerator({})
    injector = StragglerInjector(0.1)
    
    # Implementation
    raise NotImplementedError

if __name__ == "__main__":
    run_ablation()