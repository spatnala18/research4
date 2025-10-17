"""Routing strategies for disaggregated prefill/decode system"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List
import numpy as np

if TYPE_CHECKING:
    from .request import Request
    from .decode_cluster import DecodeCluster


class Router(ABC):
    """Base class for routing strategies"""
    
    def __init__(self, name: str):
        self.name = name
        self.total_routed = 0
        self.routing_decisions = []  # For analysis
    
    @abstractmethod
    def route(self, request: "Request", decode_cluster: "DecodeCluster") -> int:
        """
        Select which decode GPU to route request to.
        
        Args:
            request: The incoming request
            decode_cluster: Cluster of decode GPUs
        
        Returns:
            GPU index (0-based within decode cluster)
        """
        pass
    
    def record_decision(self, request: "Request", gpu_id: int, loads: List[float]):
        """Record routing decision for analysis"""
        self.total_routed += 1
        self.routing_decisions.append({
            "request_id": request.request_id,
            "gpu_id": gpu_id,
            "loads": loads.copy() if loads else None,
            "input_tokens": request.input_tokens,
            "output_tokens": request.ground_truth_output_tokens,
        })


class InputLengthRouter(Router):
    """
    Routes based on queue depth only (ignores decode load).
    
    This is the baseline "naive" strategy that will demonstrate
    the problem with tail latency - it can route new requests to
    GPUs that are busy with long generations.
    """
    
    def __init__(self):
        super().__init__("input_length_only")
    
    def route(self, request: "Request", decode_cluster: "DecodeCluster") -> int:
        """Route to GPU with shortest queue"""
        queue_depths = [gpu.get_queue_depth() for gpu in decode_cluster.gpus]
        gpu_id = int(np.argmin(queue_depths))
        
        self.record_decision(request, gpu_id, queue_depths)
        return gpu_id


class LoadAwareRouter(Router):
    """
    Routes based on total load (queue + active decode work).
    
    This considers:
    - Queued requests (not yet started)
    - Active generations (in-progress, with remaining tokens to generate)
    
    Should reduce tail TBT by avoiding GPUs busy with long generations.
    """
    
    def __init__(self):
        super().__init__("load_aware")
    
    def route(self, request: "Request", decode_cluster: "DecodeCluster") -> int:
        """Route to GPU with least total load"""
        loads = [gpu.get_total_load() for gpu in decode_cluster.gpus]
        gpu_id = int(np.argmin(loads))
        
        self.record_decision(request, gpu_id, loads)
        return gpu_id


class OracleRouter(Router):
    """
    Routes with perfect knowledge of output lengths (from dataset).
    
    This is the "upper bound" - shows best possible performance
    if we had a perfect output length predictor. In practice,
    you'd use a learned model to predict output length from the prompt.
    
    Uses ground_truth_output_tokens from the request.
    """
    
    def __init__(self):
        super().__init__("oracle")
    
    def route(self, request: "Request", decode_cluster: "DecodeCluster") -> int:
        """Route considering perfect output length knowledge"""
        loads = []
        
        for gpu in decode_cluster.gpus:
            # Queue load: sum of expected output tokens for queued requests
            queue_load = sum(
                req.ground_truth_output_tokens or req.max_tokens
                for req in gpu.get_queue()
            )
            
            # Active load: remaining tokens for in-progress generations
            active_load = sum(
                req.remaining_tokens
                for req in gpu.get_active_requests()
            )
            
            total_load = queue_load + active_load
            loads.append(total_load)
        
        gpu_id = int(np.argmin(loads))
        self.record_decision(request, gpu_id, loads)
        return gpu_id


class RoundRobinRouter(Router):
    """
    Simple round-robin routing (for comparison).
    
    Doesn't consider any load - just cycles through GPUs.
    Will perform poorly under unbalanced workloads.
    """
    
    def __init__(self, num_gpus: int):
        super().__init__("round_robin")
        self.num_gpus = num_gpus
        self.next_gpu = 0
    
    def route(self, request: "Request", decode_cluster: "DecodeCluster") -> int:
        """Route in round-robin fashion"""
        gpu_id = self.next_gpu
        self.next_gpu = (self.next_gpu + 1) % self.num_gpus
        
        self.record_decision(request, gpu_id, [])
        return gpu_id


def create_router(router_type: str, **kwargs) -> Router:
    """Factory function to create routers"""
    if router_type == "input_length":
        return InputLengthRouter()
    elif router_type == "load_aware":
        return LoadAwareRouter()
    elif router_type == "oracle":
        return OracleRouter()
    elif router_type == "round_robin":
        return RoundRobinRouter(kwargs.get("num_gpus", 3))
    else:
        raise ValueError(f"Unknown router type: {router_type}")
