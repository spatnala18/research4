"""Prefill cluster - dedicated GPU for processing prompts"""

import time
import torch
from vllm import LLM, SamplingParams
from typing import Optional
import logging

from .request import Request

logger = logging.getLogger(__name__)


class PrefillCluster:
    """
    Single GPU dedicated to prefill (prompt processing).
    
    Prefill is compute-bound: runs a single forward pass through
    the full prompt to generate KV cache for all tokens.
    
    This GPU has high utilization and can batch multiple prompts
    together efficiently.
    """
    
    def __init__(
        self,
        gpu_id: int,
        model_name: str,
        gpu_memory_utilization: float = 0.9,
        max_model_len: Optional[int] = None,
    ):
        self.gpu_id = gpu_id
        self.model_name = model_name
        
        logger.info(f"Initializing PrefillCluster on GPU {gpu_id}")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  GPU memory utilization: {gpu_memory_utilization}")
        
        # Set CUDA device for this process
        torch.cuda.set_device(gpu_id)
        
        # Load model on this GPU
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            enforce_eager=False,  # Use CUDA graphs for speed
            max_model_len=max_model_len,
        )
        
        self.tokenizer = self.llm.get_tokenizer()
        
        # Statistics
        self.stats = {
            "total_requests": 0,
            "total_input_tokens": 0,
            "total_prefill_time": 0.0,
        }
        
        logger.info(f"✅ PrefillCluster initialized on GPU {gpu_id}")
    
    def process_request(self, request: Request) -> Request:
        """
        Process a single request through prefill.
        
        This tokenizes the prompt, runs the forward pass, and
        generates the KV cache. In a real disaggregated system,
        the KV cache would be transferred to the decode GPU.
        
        For now, we'll simulate this by running a prefill-only
        generation (max_tokens=1 with prompt_logprobs enabled).
        """
        request.mark_prefill_start()
        
        try:
            # Tokenize to get input length
            input_ids = self.tokenizer.encode(request.prompt)
            request.input_tokens = len(input_ids)
            
            logger.debug(
                f"Prefilling request {request.request_id}: "
                f"{request.input_tokens} input tokens"
            )
            
            # Run prefill
            # In vLLM, we simulate prefill by generating with max_tokens=1
            # The KV cache is computed during this step
            sampling_params = SamplingParams(
                max_tokens=1,
                temperature=0.0,
                prompt_logprobs=1,  # Forces prefill computation
            )
            
            outputs = self.llm.generate(
                [request.prompt],
                sampling_params,
                use_tqdm=False,
            )
            
            # Store KV cache reference (in real system, would transfer to decode GPU)
            # For simulation, we just mark that prefill is done
            request.kv_cache = outputs[0]  # Placeholder
            
            request.mark_prefill_end()
            
            # Update stats
            self.stats["total_requests"] += 1
            self.stats["total_input_tokens"] += request.input_tokens
            if request.prefill_latency:
                self.stats["total_prefill_time"] += request.prefill_latency
            
            logger.debug(
                f"Prefilled request {request.request_id} in "
                f"{request.prefill_latency:.3f}s "
                f"({request.input_tokens / request.prefill_latency:.0f} tokens/s)"
            )
            
            return request
            
        except Exception as e:
            logger.error(f"Prefill failed for request {request.request_id}: {e}")
            request.mark_failed(str(e))
            raise
    
    def get_stats(self) -> dict:
        """Get prefill cluster statistics"""
        stats = self.stats.copy()
        if stats["total_requests"] > 0:
            stats["avg_input_tokens"] = (
                stats["total_input_tokens"] / stats["total_requests"]
            )
            stats["avg_prefill_latency"] = (
                stats["total_prefill_time"] / stats["total_requests"]
            )
            stats["prefill_throughput_tokens_per_sec"] = (
                stats["total_input_tokens"] / stats["total_prefill_time"]
                if stats["total_prefill_time"] > 0 else 0
            )
        
        return stats
    
    def __repr__(self) -> str:
        return (
            f"PrefillCluster(gpu={self.gpu_id}, "
            f"requests={self.stats['total_requests']})"
        )
