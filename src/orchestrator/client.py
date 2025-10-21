"""Main orchestration client for managing vLLM instances."""

from ..common.types import Request, Response
from .detector import StragglerDetector
from .metrics import MetricsCollector

class OrchestrationClient:
    def __init__(self):
        self.detector = StragglerDetector()
        self.metrics = MetricsCollector()
        
    def handle_request(self, request: Request) -> Response:
        """Handle an incoming request."""
        raise NotImplementedError