#!/usr/bin/env python3
"""
vLLM Client Module

Wrapper around vLLM's OpenAI-compatible API for:
- Async request submission
- Streaming response handling
- Per-token latency metrics collection
- Error handling and retries
"""

import asyncio
import time
import json
from typing import Dict, List, Any, Optional, AsyncIterator
from dataclasses import dataclass

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("WARNING: openai package not available. Install with: pip install openai")


@dataclass
class TokenMetrics:
    """Metrics for a single token generation"""
    token_index: int
    latency_ms: float  # Time since previous token (or prompt for first token)
    timestamp: float
    token_text: Optional[str] = None


@dataclass
class CompletionResult:
    """Result from a completion request"""
    request_id: str
    prompt: str
    completion: str
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    
    # Timing metrics
    first_token_latency_ms: float  # Prefill time
    total_latency_ms: float
    
    # Per-token metrics
    token_metrics: List[TokenMetrics]
    
    # Statistics
    mean_tbt_ms: float  # Mean time-between-tokens (decode only)
    p50_tbt_ms: float
    p95_tbt_ms: float
    
    # Metadata
    model: str
    timestamp: float
    success: bool = True
    error: Optional[str] = None


class VLLMClient:
    """
    Async client for vLLM OpenAI-compatible API
    
    Handles streaming, metrics collection, and error handling
    """
    
    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",  # vLLM doesn't require real key
        timeout: float = 120.0,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        """
        Initialize vLLM client
        
        Args:
            base_url: Base URL of vLLM server
            api_key: API key (not used by vLLM, but required by OpenAI client)
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts for failed requests
            retry_delay: Delay between retries in seconds
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package required. Install with: pip install openai")
        
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout
        )
        
        # Statistics
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        
    async def check_health(self) -> bool:
        """
        Check if vLLM server is healthy
        
        Returns:
            True if server is reachable, False otherwise
        """
        try:
            # List models as a health check
            models = await self.client.models.list()
            return len(models.data) > 0
        except Exception as e:
            print(f"Health check failed: {e}")
            return False
    
    async def get_models(self) -> List[str]:
        """
        Get list of available models
        
        Returns:
            List of model names
        """
        try:
            models = await self.client.models.list()
            return [model.id for model in models.data]
        except Exception as e:
            print(f"Failed to get models: {e}")
            return []
    
    async def complete(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 1.0,
        model: Optional[str] = None,
        stream: bool = True
    ) -> CompletionResult:
        """
        Generate completion for a prompt
        
        Args:
            request_id: Unique identifier for this request
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 = greedy)
            top_p: Nucleus sampling parameter
            model: Model name (None = use default)
            stream: Enable streaming (required for per-token metrics)
        
        Returns:
            CompletionResult with metrics
        """
        self.total_requests += 1
        
        for attempt in range(self.max_retries):
            try:
                if stream:
                    result = await self._complete_streaming(
                        request_id, prompt, max_tokens, temperature, top_p, model
                    )
                else:
                    result = await self._complete_non_streaming(
                        request_id, prompt, max_tokens, temperature, top_p, model
                    )
                
                self.successful_requests += 1
                return result
                
            except asyncio.TimeoutError:
                if attempt < self.max_retries - 1:
                    print(f"Request {request_id} timed out, retrying ({attempt + 1}/{self.max_retries})...")
                    await asyncio.sleep(self.retry_delay)
                else:
                    print(f"Request {request_id} failed after {self.max_retries} attempts")
                    self.failed_requests += 1
                    return self._create_error_result(
                        request_id, prompt, model or "unknown",
                        f"Timeout after {self.max_retries} attempts"
                    )
            
            except Exception as e:
                if attempt < self.max_retries - 1:
                    print(f"Request {request_id} error: {e}, retrying ({attempt + 1}/{self.max_retries})...")
                    await asyncio.sleep(self.retry_delay)
                else:
                    print(f"Request {request_id} failed: {e}")
                    self.failed_requests += 1
                    return self._create_error_result(
                        request_id, prompt, model or "unknown", str(e)
                    )
    
    async def _complete_streaming(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        model: Optional[str]
    ) -> CompletionResult:
        """
        Complete with streaming enabled (for per-token metrics)
        """
        start_time = time.time()
        first_token_time = None
        last_token_time = start_time
        
        completion_text = ""
        token_metrics = []
        token_index = 0
        
        # Create streaming request
        stream = await self.client.completions.create(
            model=model or "default",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=True
        )
        
        # Process streaming chunks
        async for chunk in stream:
            current_time = time.time()
            
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].text
                
                if delta:  # Non-empty token
                    if first_token_time is None:
                        first_token_time = current_time
                        latency = (current_time - start_time) * 1000  # Prefill time
                    else:
                        latency = (current_time - last_token_time) * 1000  # TBT
                    
                    token_metrics.append(TokenMetrics(
                        token_index=token_index,
                        latency_ms=latency,
                        timestamp=current_time,
                        token_text=delta
                    ))
                    
                    completion_text += delta
                    token_index += 1
                    last_token_time = current_time
        
        end_time = time.time()
        
        # Calculate statistics
        if first_token_time is None:
            first_token_latency = (end_time - start_time) * 1000
        else:
            first_token_latency = (first_token_time - start_time) * 1000
        
        total_latency = (end_time - start_time) * 1000
        
        # TBT statistics (excluding first token which is prefill)
        tbt_values = [m.latency_ms for m in token_metrics[1:]] if len(token_metrics) > 1 else []
        
        if tbt_values:
            tbt_sorted = sorted(tbt_values)
            mean_tbt = sum(tbt_values) / len(tbt_values)
            p50_tbt = tbt_sorted[len(tbt_sorted) // 2]
            p95_tbt = tbt_sorted[int(len(tbt_sorted) * 0.95)] if len(tbt_sorted) > 1 else tbt_sorted[0]
        else:
            mean_tbt = p50_tbt = p95_tbt = 0.0
        
        # Estimate prompt tokens (rough)
        # In real scenario, you'd get this from the tokenizer
        prompt_tokens = len(prompt.split())  # Very rough estimate
        
        return CompletionResult(
            request_id=request_id,
            prompt=prompt,
            completion=completion_text,
            total_tokens=prompt_tokens + len(token_metrics),
            prompt_tokens=prompt_tokens,
            completion_tokens=len(token_metrics),
            first_token_latency_ms=first_token_latency,
            total_latency_ms=total_latency,
            token_metrics=token_metrics,
            mean_tbt_ms=mean_tbt,
            p50_tbt_ms=p50_tbt,
            p95_tbt_ms=p95_tbt,
            model=model or "default",
            timestamp=start_time,
            success=True
        )
    
    async def _complete_non_streaming(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        model: Optional[str]
    ) -> CompletionResult:
        """
        Complete without streaming (less detailed metrics)
        """
        start_time = time.time()
        
        response = await self.client.completions.create(
            model=model or "default",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=False
        )
        
        end_time = time.time()
        total_latency = (end_time - start_time) * 1000
        
        completion_text = response.choices[0].text
        prompt_tokens = response.usage.prompt_tokens if response.usage else len(prompt.split())
        completion_tokens = response.usage.completion_tokens if response.usage else len(completion_text.split())
        
        # Estimate first token latency (rough - assume 20% of total for prefill)
        first_token_latency = total_latency * 0.2
        
        # Create synthetic per-token metrics (not accurate, but for compatibility)
        avg_tbt = (total_latency - first_token_latency) / max(completion_tokens, 1)
        token_metrics = []
        
        current_time = start_time + (first_token_latency / 1000)
        for i in range(completion_tokens):
            token_metrics.append(TokenMetrics(
                token_index=i,
                latency_ms=first_token_latency if i == 0 else avg_tbt,
                timestamp=current_time,
                token_text=None
            ))
            current_time += (avg_tbt / 1000)
        
        return CompletionResult(
            request_id=request_id,
            prompt=prompt,
            completion=completion_text,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            first_token_latency_ms=first_token_latency,
            total_latency_ms=total_latency,
            token_metrics=token_metrics,
            mean_tbt_ms=avg_tbt,
            p50_tbt_ms=avg_tbt,
            p95_tbt_ms=avg_tbt,
            model=model or "default",
            timestamp=start_time,
            success=True
        )
    
    def _create_error_result(
        self,
        request_id: str,
        prompt: str,
        model: str,
        error: str
    ) -> CompletionResult:
        """Create error result for failed request"""
        return CompletionResult(
            request_id=request_id,
            prompt=prompt,
            completion="",
            total_tokens=0,
            prompt_tokens=0,
            completion_tokens=0,
            first_token_latency_ms=0.0,
            total_latency_ms=0.0,
            token_metrics=[],
            mean_tbt_ms=0.0,
            p50_tbt_ms=0.0,
            p95_tbt_ms=0.0,
            model=model,
            timestamp=time.time(),
            success=False,
            error=error
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get client statistics"""
        return {
            'total_requests': self.total_requests,
            'successful_requests': self.successful_requests,
            'failed_requests': self.failed_requests,
            'success_rate': self.successful_requests / max(self.total_requests, 1)
        }


# Example usage
async def example_usage():
    """Example of using VLLMClient"""
    
    # Initialize client
    client = VLLMClient(base_url="http://localhost:8000/v1")
    
    # Check health
    if not await client.check_health():
        print("vLLM server is not reachable!")
        return
    
    # Get available models
    models = await client.get_models()
    print(f"Available models: {models}")
    
    # Single request
    result = await client.complete(
        request_id="test-1",
        prompt="Once upon a time",
        max_tokens=50,
        temperature=0.0
    )
    
    if result.success:
        print(f"\nRequest: {result.request_id}")
        print(f"Completion: {result.completion[:100]}...")
        print(f"Tokens: {result.completion_tokens}")
        print(f"First token latency: {result.first_token_latency_ms:.2f}ms")
        print(f"Total latency: {result.total_latency_ms:.2f}ms")
        print(f"Mean TBT: {result.mean_tbt_ms:.2f}ms")
        print(f"p50 TBT: {result.p50_tbt_ms:.2f}ms")
        print(f"p95 TBT: {result.p95_tbt_ms:.2f}ms")
    else:
        print(f"Request failed: {result.error}")
    
    # Print statistics
    stats = client.get_statistics()
    print(f"\nClient statistics: {stats}")


if __name__ == "__main__":
    asyncio.run(example_usage())
