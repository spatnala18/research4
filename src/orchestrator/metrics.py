"""
Metrics collector for aggregating token events into request statistics.

Computes:
- TTFT (time to first token)
- E2E latency
- ITL percentiles (p50, p95, p99)
"""

import numpy as np
import json
from pathlib import Path
from typing import List, Dict
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.common.types import TokenEvent, RequestMetrics, Request
from src.common.utils import setup_logging, ensure_dir

logger = setup_logging(__name__)


class MetricsCollector:
    """Aggregate token events into request-level metrics."""
    
    @staticmethod
    def compute_request_metrics(
        request: Request,
        events: List[TokenEvent],
        experiment_start_time: float
    ) -> RequestMetrics:
        """Compute metrics for a single request from its token events.
        
        Args:
            request: Original Request object
            events: List of TokenEvent objects for this request
            experiment_start_time: Monotonic time when experiment started
        
        Returns:
            RequestMetrics object
        """
        if not events:
            logger.warning(f"No events for {request.request_id}")
            return RequestMetrics(
                request_id=request.request_id,
                ttft=0.0,
                e2e_latency=0.0,
                num_tokens=0,
                itl_mean=0.0,
                itl_p50=0.0,
                itl_p95=0.0,
                itl_p99=0.0,
                is_straggler_trigger=request.is_straggler_trigger
            )
        
        # Sort events by token_index to ensure correct order
        events = sorted(events, key=lambda e: e.token_index)
        
        # Calculate TTFT (time from experiment start + arrival_time to first token)
        request_send_time = experiment_start_time + request.arrival_time
        first_token_time = events[0].timestamp
        ttft = first_token_time - request_send_time
        
        # Calculate E2E latency
        last_token_time = events[-1].timestamp
        e2e_latency = last_token_time - request_send_time
        
        # Calculate inter-token latencies
        itls = []
        for i in range(1, len(events)):
            itl = events[i].timestamp - events[i-1].timestamp
            itls.append(itl)
        
        # Compute statistics
        if itls:
            itl_mean = np.mean(itls)
            itl_p50 = np.percentile(itls, 50)
            itl_p95 = np.percentile(itls, 95)
            itl_p99 = np.percentile(itls, 99)
        else:
            itl_mean = itl_p50 = itl_p95 = itl_p99 = 0.0
        
        return RequestMetrics(
            request_id=request.request_id,
            ttft=ttft,
            e2e_latency=e2e_latency,
            num_tokens=len(events),
            itl_mean=itl_mean,
            itl_p50=itl_p50,
            itl_p95=itl_p95,
            itl_p99=itl_p99,
            is_straggler_trigger=request.is_straggler_trigger
        )
    
    @staticmethod
    def aggregate_all_metrics(
        requests: List[Request],
        all_events: List[TokenEvent],
        experiment_start_time: float
    ) -> List[RequestMetrics]:
        """Compute metrics for all requests.
        
        Args:
            requests: List of original Request objects
            all_events: All TokenEvent objects collected
            experiment_start_time: Monotonic time when experiment started
        
        Returns:
            List of RequestMetrics objects
        """
        # Group events by request_id
        events_by_request: Dict[str, List[TokenEvent]] = {}
        for event in all_events:
            if event.request_id not in events_by_request:
                events_by_request[event.request_id] = []
            events_by_request[event.request_id].append(event)
        
        # Compute metrics for each request
        metrics_list = []
        for request in requests:
            events = events_by_request.get(request.request_id, [])
            metrics = MetricsCollector.compute_request_metrics(
                request, events, experiment_start_time
            )
            metrics_list.append(metrics)
        
        logger.info(f"Computed metrics for {len(metrics_list)} requests")
        return metrics_list
    
    @staticmethod
    def save_token_events(events: List[TokenEvent], filepath: str):
        """Save token events to JSONL file (one event per line).
        
        Args:
            events: List of TokenEvent objects
            filepath: Output file path
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            for event in events:
                f.write(json.dumps(event.to_dict()) + '\n')
        
        logger.info(f"Saved {len(events)} token events to {filepath}")
    
    @staticmethod
    def save_request_metrics(metrics: List[RequestMetrics], filepath: str):
        """Save request metrics to JSON file.
        
        Args:
            metrics: List of RequestMetrics objects
            filepath: Output file path
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        data = [m.to_dict() for m in metrics]
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved metrics for {len(metrics)} requests to {filepath}")
    
    @staticmethod
    def load_request_metrics(filepath: str) -> List[RequestMetrics]:
        """Load request metrics from JSON file.
        
        Args:
            filepath: Path to metrics JSON file
        
        Returns:
            List of RequestMetrics objects
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        metrics = []
        for item in data:
            metrics.append(RequestMetrics(**item))
        
        return metrics
    
    @staticmethod
    def print_summary(metrics: List[RequestMetrics]):
        """Print summary statistics to console.
        
        Args:
            metrics: List of RequestMetrics objects
        """
        if not metrics:
            logger.warning("No metrics to summarize")
            return
        
        # Extract ITL and E2E values
        itl_p95_values = [m.itl_p95 for m in metrics]
        itl_p99_values = [m.itl_p99 for m in metrics]
        e2e_values = [m.e2e_latency for m in metrics]
        ttft_values = [m.ttft for m in metrics]
        
        # Compute global percentiles
        global_itl_p50 = np.percentile(itl_p95_values, 50)
        global_itl_p95 = np.percentile(itl_p95_values, 95)
        global_itl_p99 = np.percentile(itl_p99_values, 99)
        
        global_e2e_p50 = np.percentile(e2e_values, 50)
        global_e2e_p95 = np.percentile(e2e_values, 95)
        global_e2e_p99 = np.percentile(e2e_values, 99)
        
        global_ttft_p50 = np.percentile(ttft_values, 50)
        global_ttft_p95 = np.percentile(ttft_values, 95)
        
        # Count stragglers
        num_triggers = sum(1 for m in metrics if m.is_straggler_trigger)
        
        print("\n" + "="*60)
        print("METRICS SUMMARY")
        print("="*60)
        print(f"Total Requests:       {len(metrics)}")
        print(f"Straggler Triggers:   {num_triggers} ({100*num_triggers/len(metrics):.1f}%)")
        print()
        print(f"TTFT (Time to First Token):")
        print(f"  p50: {global_ttft_p50*1000:.1f} ms")
        print(f"  p95: {global_ttft_p95*1000:.1f} ms")
        print()
        print(f"Inter-Token Latency (ITL):")
        print(f"  p50: {global_itl_p50*1000:.1f} ms")
        print(f"  p95: {global_itl_p95*1000:.1f} ms")
        print(f"  p99: {global_itl_p99*1000:.1f} ms")
        print()
        print(f"End-to-End Latency:")
        print(f"  p50: {global_e2e_p50:.2f} s")
        print(f"  p95: {global_e2e_p95:.2f} s")
        print(f"  p99: {global_e2e_p99:.2f} s")
        print("="*60 + "\n")
