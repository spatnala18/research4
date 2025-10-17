"""Decode cluster - multiple GPUs for token generation"""

import time
import torch
import asyncio
from vllm import LLM, SamplingParams
from typing import List, Optional
import logging
from collections import deque

from .request import Request, RequestStatus

logger = logging.getLogger(__name__)


class DecodeGPU:
    """
    Single GPU in the decode cluster.
    
    Decode is memory-bound: generates tokens autoregressively,
    one at a time. Can handle multiple concurrent requests via
    continuous batching.
    """
    
    def __init__(
        self,
        gpu_id: int,
        model_name: str,
        gpu_memory_utilization: float = 0.95,
        max_model_len: Optional[int] = None,
    ):
        self.gpu_id = gpu_id
        self.model_name = model_name
        
        logger.info(f"Initializing DecodeGPU on GPU {gpu_id}")
        
        # Load model on this GPU
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            enforce_eager=False,
            max_model_len=max_model_len,
        )
        
        self.tokenizer = self.llm.get_tokenizer()
        
        # Request queues
        self.queue = deque()  # Waiting to start
        self.active_requests: List[Request] = []  # Currently generating
        
        # Statistics
        self.stats = {
            "total_requests": 0,
            "total_tokens_generated": 0,
            "total_decode_time": 0.0,
        }
        
        logger.info(f"✅ DecodeGPU initialized on GPU {gpu_id}")
    
    def add_request(self, request: Request):
        """Add request to queue"""
        request.mark_decode_queued()
        self.queue.append(request)
        logger.debug(
            f"GPU {self.gpu_id}: Added request {request.request_id} to queue "
            f"(queue_depth={len(self.queue)})"
        )
    
    def generate_tokens(self, request: Request) -> Request:
        """
        Generate tokens for a single request.
        
        In a real system with streaming, we'd yield tokens one at a time.
        For simulation, we generate all tokens and record timestamps.
        """
        request.mark_decode_start()
        self.active_requests.append(request)
        
        try:
            logger.debug(
                f"GPU {self.gpu_id}: Starting decode for request {request.request_id}"
            )
            
            # Use ground truth output tokens if available, else max_tokens
            max_tokens = request.ground_truth_output_tokens or request.max_tokens
            
            sampling_params = SamplingParams(
                max_tokens=max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
            )
            
            # Generate
            decode_start = time.time()
            outputs = self.llm.generate(
                [request.prompt],
                sampling_params,
                use_tqdm=False,
            )
            decode_time = time.time() - decode_start
            
            output = outputs[0]
            num_tokens = len(output.outputs[0].token_ids)
            
            # Simulate per-token timestamps (uniform distribution)
            # In real streaming, vLLM would give actual per-token times
            time_per_token = decode_time / num_tokens if num_tokens > 0 else 0
            for i in range(num_tokens):
                request.mark_token_generated()
                # Simulate realistic timestamp
                request.token_times[-1] = decode_start + (i + 1) * time_per_token
            
            request.mark_completed()
            
            # Update stats
            self.stats["total_requests"] += 1
            self.stats["total_tokens_generated"] += num_tokens
            self.stats["total_decode_time"] += decode_time
            
            logger.debug(
                f"GPU {self.gpu_id}: Completed request {request.request_id} - "
                f"{num_tokens} tokens in {decode_time:.3f}s "
                f"({num_tokens / decode_time:.1f} tokens/s)"
            )
            
            return request
            
        except Exception as e:
            logger.error(
                f"GPU {self.gpu_id}: Decode failed for request {request.request_id}: {e}"
            )
            request.mark_failed(str(e))
            raise
        finally:
            # Remove from active
            if request in self.active_requests:
                self.active_requests.remove(request)
    
    async def process_queue(self):
        """
        Process queued requests.
        
        In a real system, this would run continuously and handle
        requests asynchronously. For simulation, we process sequentially.
        """
        while self.queue:
            request = self.queue.popleft()
            self.generate_tokens(request)
    
    # ------------------------------------------------------------------
    # Load tracking for routing
    # ------------------------------------------------------------------
    
    def get_queue_depth(self) -> int:
        """Number of requests waiting in queue"""
        return len(self.queue)
    
    def get_active_count(self) -> int:
        """Number of requests actively generating"""
        return len(self.active_requests)
    
    def get_queue(self) -> List[Request]:
        """Get queued requests (for oracle router)"""
        return list(self.queue)
    
    def get_active_requests(self) -> List[Request]:
        """Get active requests (for oracle router)"""
        return self.active_requests.copy()
    
    def get_total_load(self) -> int:
        """
        Estimate total load on this GPU (for load-aware routing).
        
        Load = queued work + active work
        - Queued: assume average input length (100 tokens)
        - Active: sum remaining tokens to generate
        """
        # Queue load (use ground truth if available, else estimate)
        queue_load = sum(
            req.ground_truth_output_tokens if req.ground_truth_output_tokens else 100
            for req in self.queue
        )
        
        # Active load (remaining tokens)
        active_load = sum(req.remaining_tokens for req in self.active_requests)
        
        return queue_load + active_load
    
    def get_stats(self) -> dict:
        """Get decode GPU statistics"""
        stats = self.stats.copy()
        stats["gpu_id"] = self.gpu_id
        stats["queue_depth"] = len(self.queue)
        stats["active_requests"] = len(self.active_requests)
        stats["total_load"] = self.get_total_load()
        
        if stats["total_requests"] > 0:
            stats["avg_tokens_per_request"] = (
                stats["total_tokens_generated"] / stats["total_requests"]
            )
            stats["avg_decode_latency"] = (
                stats["total_decode_time"] / stats["total_requests"]
            )
        
        if stats["total_decode_time"] > 0:
            stats["decode_throughput_tokens_per_sec"] = (
                stats["total_tokens_generated"] / stats["total_decode_time"]
            )
        
        return stats
    
    def __repr__(self) -> str:
        return (
            f"DecodeGPU(gpu={self.gpu_id}, "
            f"queue={len(self.queue)}, "
            f"active={len(self.active_requests)}, "
            f"load={self.get_total_load()})"
        )


class DecodeCluster:
    """Manages multiple decode GPUs"""
    
    def __init__(
        self,
        gpu_ids: List[int],
        model_name: str,
        gpu_memory_utilization: float = 0.95,
        max_model_len: Optional[int] = None,
    ):
        self.gpu_ids = gpu_ids
        self.model_name = model_name
        
        logger.info(f"Initializing DecodeCluster on GPUs {gpu_ids}")
        
        # Create decode GPUs
        self.gpus = [
            DecodeGPU(
                gpu_id=gpu_id,
                model_name=model_name,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
            )
            for gpu_id in gpu_ids
        ]
        
        logger.info(f"✅ DecodeCluster initialized with {len(self.gpus)} GPUs")
    
    def route_and_add(self, request: Request, gpu_id: int):
        """Route request to specific GPU"""
        if gpu_id < 0 or gpu_id >= len(self.gpus):
            raise ValueError(f"Invalid GPU ID {gpu_id} (have {len(self.gpus)} GPUs)")
        
        self.gpus[gpu_id].add_request(request)
    
    async def process_all(self):
        """Process all queued requests on all GPUs"""
        tasks = [gpu.process_queue() for gpu in self.gpus]
        await asyncio.gather(*tasks)
    
    def get_cluster_stats(self) -> dict:
        """Get cluster-wide statistics"""
        gpu_stats = [gpu.get_stats() for gpu in self.gpus]
        
        total_requests = sum(s["total_requests"] for s in gpu_stats)
        total_tokens = sum(s["total_tokens_generated"] for s in gpu_stats)
        total_time = sum(s["total_decode_time"] for s in gpu_stats)
        
        return {
            "num_gpus": len(self.gpus),
            "total_requests": total_requests,
            "total_tokens_generated": total_tokens,
            "total_decode_time": total_time,
            "cluster_throughput_tokens_per_sec": (
                total_tokens / total_time if total_time > 0 else 0
            ),
            "gpu_stats": gpu_stats,
        }
    
    def __repr__(self) -> str:
        return f"DecodeCluster(gpus={len(self.gpus)})"
