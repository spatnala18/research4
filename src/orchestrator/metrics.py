"""Metrics collection for orchestrator."""

class MetricsCollector:
    def __init__(self):
        self.latencies = []
        self.throughput = []
        
    def record_latency(self, latency):
        """Record request latency."""
        self.latencies.append(latency)
        
    def compute_statistics(self):
        """Compute summary statistics."""
        raise NotImplementedError