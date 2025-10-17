"""
vLLM engine wrapper with clean interface and error handling.

Provides:
- Model loading with validation
- Batch inference with metrics
- Error recovery and suggestions
- Warmup and optimization
"""

import logging
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import torch

from vllm import LLM, SamplingParams
from vllm.outputs import RequestOutput


logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    """Single inference request."""
    prompt: str
    sampling_params: Optional[SamplingParams] = None
    request_id: Optional[str] = None


@dataclass
class InferenceResult:
    """Result from a single inference request."""
    request_id: Optional[str]
    prompt: str
    generated_text: str
    num_prompt_tokens: int
    num_generated_tokens: int
    latency_ms: float
    tokens_per_second: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "prompt": self.prompt,
            "generated_text": self.generated_text,
            "num_prompt_tokens": self.num_prompt_tokens,
            "num_generated_tokens": self.num_generated_tokens,
            "latency_ms": self.latency_ms,
            "tokens_per_second": self.tokens_per_second,
        }


@dataclass
class EngineStats:
    """Statistics from the vLLM engine."""
    model_name: str
    gpu_memory_utilization: float
    tensor_parallel_size: int
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_generated_tokens: int = 0
    total_latency_ms: float = 0.0
    
    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total_requests if self.total_requests > 0 else 0.0
    
    @property
    def avg_throughput_tps(self) -> float:
        """Average tokens per second across all requests."""
        total_time_s = self.total_latency_ms / 1000.0
        total_tokens = self.total_prompt_tokens + self.total_generated_tokens
        return total_tokens / total_time_s if total_time_s > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "tensor_parallel_size": self.tensor_parallel_size,
            "total_requests": self.total_requests,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_generated_tokens": self.total_generated_tokens,
            "total_latency_ms": self.total_latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
            "avg_throughput_tps": self.avg_throughput_tps,
        }


class VLLMEngine:
    """
    Wrapper around vLLM LLM for production inference.
    
    Features:
    - Safe model loading with validation
    - Batch inference with per-request metrics
    - Warmup for CUDA graph compilation
    - Error handling with recovery suggestions
    - Detailed statistics
    
    Usage:
        engine = VLLMEngine(model_name="gpt2", gpu_memory_utilization=0.8)
        engine.load_model()
        
        results = engine.generate(
            prompts=["Hello", "What is AI?"],
            temperature=0.7,
            max_tokens=100
        )
        
        stats = engine.get_stats()
    """

    def __init__(
        self,
        model_name: str,
        gpu_memory_utilization: float = 0.9,
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = True,
        dtype: str = "auto",
        enforce_eager: bool = False,
        max_model_len: Optional[int] = None,
    ):
        """
        Initialize vLLM engine configuration.
        
        Args:
            model_name: HuggingFace model ID or local path
            gpu_memory_utilization: Fraction of GPU memory to use (0.0-1.0)
            tensor_parallel_size: Number of GPUs for tensor parallelism
            trust_remote_code: Whether to trust remote code in model
            dtype: Data type (auto, float16, bfloat16, float32)
            enforce_eager: If True, disable CUDA graphs (useful for debugging)
            max_model_len: Maximum sequence length (None = model default)
        """
        self.model_name = model_name
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self.trust_remote_code = trust_remote_code
        self.dtype = dtype
        self.enforce_eager = enforce_eager
        self.max_model_len = max_model_len
        
        self.llm: Optional[LLM] = None
        self.stats = EngineStats(
            model_name=model_name,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
        )
        self._load_time_s: Optional[float] = None
        self._warmed_up = False

    def load_model(self, warmup: bool = True) -> float:
        """
        Load the model into GPU memory.
        
        Args:
            warmup: Whether to run warmup inference after loading
            
        Returns:
            Model load time in seconds
            
        Raises:
            RuntimeError: If model loading fails
        """
        if self.llm is not None:
            logger.warning("Model already loaded")
            return self._load_time_s
        
        logger.info(f"Loading model: {self.model_name}")
        logger.info(f"Config: gpu_mem={self.gpu_memory_utilization}, "
                   f"tp_size={self.tensor_parallel_size}, dtype={self.dtype}")
        
        # Clear GPU cache before loading
        torch.cuda.empty_cache()
        
        try:
            t0 = time.time()
            self.llm = LLM(
                model=self.model_name,
                tensor_parallel_size=self.tensor_parallel_size,
                gpu_memory_utilization=self.gpu_memory_utilization,
                trust_remote_code=self.trust_remote_code,
                dtype=self.dtype,
                enforce_eager=self.enforce_eager,
                max_model_len=self.max_model_len,
            )
            self._load_time_s = time.time() - t0
            
            logger.info(f"✅ Model loaded in {self._load_time_s:.2f}s")
            
            # Run warmup
            if warmup:
                self.warmup()
            
            return self._load_time_s
            
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"❌ GPU OOM during model loading: {e}")
            logger.error(f"💡 Suggestions:")
            logger.error(f"   - Reduce gpu_memory_utilization (current: {self.gpu_memory_utilization})")
            logger.error(f"   - Use smaller model or quantization")
            logger.error(f"   - Increase tensor_parallel_size to use more GPUs")
            raise RuntimeError("GPU out of memory") from e
        
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}") from e

    def warmup(self, num_tokens: int = 1):
        """
        Run warmup inference to trigger CUDA graph compilation.
        
        Args:
            num_tokens: Number of tokens to generate in warmup
        """
        if self.llm is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if self._warmed_up:
            logger.debug("Model already warmed up")
            return
        
        logger.info(f"Running warmup inference ({num_tokens} tokens)...")
        try:
            t0 = time.time()
            warmup_params = SamplingParams(temperature=0.0, max_tokens=num_tokens)
            _ = self.llm.generate(["warmup"], warmup_params)
            warmup_time = time.time() - t0
            self._warmed_up = True
            logger.info(f"✅ Warmup completed in {warmup_time:.2f}s")
        except Exception as e:
            logger.warning(f"Warmup failed (non-fatal): {e}")

    def generate(
        self,
        prompts: List[str],
        temperature: float = 0.7,
        max_tokens: int = 100,
        top_p: float = 0.9,
        top_k: int = -1,
        sampling_params: Optional[SamplingParams] = None,
    ) -> List[InferenceResult]:
        """
        Run batch inference on prompts.
        
        Args:
            prompts: List of input prompts
            temperature: Sampling temperature (0.0 = greedy)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling (-1 = disabled)
            sampling_params: Custom SamplingParams (overrides other args)
            
        Returns:
            List of InferenceResult, one per prompt
            
        Raises:
            RuntimeError: If model not loaded or generation fails
        """
        if self.llm is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if not prompts:
            logger.warning("Empty prompts list")
            return []
        
        # Use custom sampling params or create from args
        if sampling_params is None:
            sampling_params = SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                top_k=top_k,
            )
        
        logger.info(f"Generating {len(prompts)} prompts with max_tokens={max_tokens}")
        
        try:
            # Run batch inference
            t0 = time.time()
            outputs: List[RequestOutput] = self.llm.generate(prompts, sampling_params)
            batch_latency_ms = (time.time() - t0) * 1000.0
            
            # Process results
            results = []
            for output in outputs:
                prompt = output.prompt
                generated_text = output.outputs[0].text
                
                # Extract token counts
                num_prompt_tokens = len(output.prompt_token_ids)
                num_generated_tokens = len(output.outputs[0].token_ids)
                
                # Per-request latency (approximate as batch latency for now)
                latency_ms = batch_latency_ms / len(outputs)
                tokens_per_second = num_generated_tokens / (latency_ms / 1000.0) if latency_ms > 0 else 0.0
                
                result = InferenceResult(
                    request_id=output.request_id,
                    prompt=prompt,
                    generated_text=generated_text,
                    num_prompt_tokens=num_prompt_tokens,
                    num_generated_tokens=num_generated_tokens,
                    latency_ms=latency_ms,
                    tokens_per_second=tokens_per_second,
                )
                results.append(result)
                
                # Update stats
                self.stats.total_requests += 1
                self.stats.total_prompt_tokens += num_prompt_tokens
                self.stats.total_generated_tokens += num_generated_tokens
                self.stats.total_latency_ms += latency_ms
            
            logger.info(f"✅ Generated {len(results)} responses in {batch_latency_ms:.2f}ms")
            
            return results
            
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"❌ GPU OOM during generation: {e}")
            logger.error(f"💡 Suggestions:")
            logger.error(f"   - Reduce batch size (current: {len(prompts)})")
            logger.error(f"   - Reduce max_tokens (current: {max_tokens})")
            logger.error(f"   - Reduce gpu_memory_utilization")
            raise RuntimeError("GPU out of memory during generation") from e
        
        except Exception as e:
            logger.error(f"❌ Generation failed: {e}")
            raise RuntimeError(f"Generation failed: {e}") from e

    def get_stats(self) -> EngineStats:
        """Get current engine statistics."""
        return self.stats

    def print_stats(self):
        """Print statistics in human-readable format."""
        print("\n=== vLLM Engine Statistics ===")
        print(f"Model: {self.stats.model_name}")
        print(f"Config: GPU mem={self.stats.gpu_memory_utilization}, TP size={self.stats.tensor_parallel_size}")
        print(f"Total requests: {self.stats.total_requests}")
        print(f"Total tokens: {self.stats.total_prompt_tokens + self.stats.total_generated_tokens} "
              f"(prompt: {self.stats.total_prompt_tokens}, generated: {self.stats.total_generated_tokens})")
        print(f"Avg latency: {self.stats.avg_latency_ms:.2f}ms per request")
        print(f"Avg throughput: {self.stats.avg_throughput_tps:.1f} tokens/sec")
        if self._load_time_s:
            print(f"Model load time: {self._load_time_s:.2f}s")

    def __repr__(self) -> str:
        status = "loaded" if self.llm else "not loaded"
        return f"VLLMEngine(model={self.model_name}, status={status})"
