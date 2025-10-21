"""Workload generation."""

class WorkloadGenerator:
    def __init__(self, config):
        self.config = config
        
    def generate_batch(self, batch_size):
        """Generate a batch of requests."""
        raise NotImplementedError