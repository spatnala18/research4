"""Request dataclass for tracking inference lifecycle and metrics"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional
import time
import numpy as np


class RequestStatus(Enum):
    """Request lifecycle states"""
    PENDING = "pending"           # Just arrived, not yet processed
    PREFILLING = "prefilling"     # Being processed by prefill cluster
    ROUTING = "routing"           # Router selecting decode GPU
    QUEUED = "queued"            # Waiting in decode GPU queue
    DECODING = "decoding"        # Actively generating tokens
    COMPLETED = "completed"      # Finished generation
    FAILED = "failed"            # Error occurred


@dataclass
class Request:
    """
    Request with full lifecycle tracking for observability.
    
    Metrics tracked:
    - TTFT (Time To First Token): arrival_time -> first_token_time
    - TBT (Time Between Tokens): token_times[i] - token_times[i-1]
    - TPOT (Time Per Output Token): mean TBT
    - E2E Latency: arrival_time -> completion_time
    """
    
    request_id: str
    prompt: str
    
    # Ground truth (from dataset, for oracle routing)
    ground_truth_response: Optional[str] = None
    ground_truth_output_tokens: Optional[int] = None
    
    # Sampling configuration
    max_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    
    # Lifecycle state
    status: RequestStatus = RequestStatus.PENDING
    
    # Timing: prefill phase
    arrival_time: Optional[float] = None
    prefill_start_time: Optional[float] = None
    prefill_end_time: Optional[float] = None
    
    # Timing: routing phase
    routing_time: Optional[float] = None
    
    # Timing: decode phase
    decode_queue_time: Optional[float] = None  # When added to decode GPU queue
    decode_start_time: Optional[float] = None  # When decode actually starts
    first_token_time: Optional[float] = None   # When first token generated
    token_times: List[float] = field(default_factory=list)  # Per-token timestamps
    completion_time: Optional[float] = None
    
    # Routing decision
    assigned_decode_gpu_id: Optional[int] = None
    
    # Token counts
    input_tokens: Optional[int] = None
    generated_tokens: int = 0
    
    # Internal state (KV cache, etc.)
    kv_cache: Any = None  # Transferred from prefill to decode
    error_message: Optional[str] = None
    
    # ------------------------------------------------------------------
    # Derived metrics
    # ------------------------------------------------------------------
    
    @property
    def ttft(self) -> Optional[float]:
        """Time To First Token (seconds)"""
        if self.arrival_time and self.first_token_time:
            return self.first_token_time - self.arrival_time
        return None
    
    @property
    def prefill_latency(self) -> Optional[float]:
        """Time spent in prefill phase (seconds)"""
        if self.prefill_start_time and self.prefill_end_time:
            return self.prefill_end_time - self.prefill_start_time
        return None
    
    @property
    def decode_queue_latency(self) -> Optional[float]:
        """Time spent waiting in decode queue (seconds)"""
        if self.decode_queue_time and self.decode_start_time:
            return self.decode_start_time - self.decode_queue_time
        return None
    
    @property
    def decode_latency(self) -> Optional[float]:
        """Time spent actively generating tokens (seconds)"""
        if self.decode_start_time and self.completion_time:
            return self.completion_time - self.decode_start_time
        return None
    
    @property
    def e2e_latency(self) -> Optional[float]:
        """End-to-end latency (seconds)"""
        if self.arrival_time and self.completion_time:
            return self.completion_time - self.arrival_time
        return None
    
    @property
    def tbt_list(self) -> List[float]:
        """Time Between Tokens (list of per-token intervals in seconds)"""
        if len(self.token_times) < 2:
            return []
        return [
            self.token_times[i] - self.token_times[i-1]
            for i in range(1, len(self.token_times))
        ]
    
    @property
    def tbt_mean(self) -> Optional[float]:
        """Mean Time Between Tokens (TPOT)"""
        tbt = self.tbt_list
        return float(np.mean(tbt)) if tbt else None
    
    @property
    def tbt_std(self) -> Optional[float]:
        """Standard deviation of Time Between Tokens"""
        tbt = self.tbt_list
        return float(np.std(tbt)) if tbt else None
    
    @property
    def tbt_p50(self) -> Optional[float]:
        """P50 (median) Time Between Tokens"""
        tbt = self.tbt_list
        return float(np.percentile(tbt, 50)) if tbt else None
    
    @property
    def tbt_p95(self) -> Optional[float]:
        """P95 Time Between Tokens (tail latency)"""
        tbt = self.tbt_list
        return float(np.percentile(tbt, 95)) if tbt else None
    
    @property
    def tbt_p99(self) -> Optional[float]:
        """P99 Time Between Tokens (extreme tail)"""
        tbt = self.tbt_list
        return float(np.percentile(tbt, 99)) if tbt else None
    
    @property
    def remaining_tokens(self) -> int:
        """Estimated remaining tokens to generate"""
        if self.ground_truth_output_tokens:
            return max(0, self.ground_truth_output_tokens - self.generated_tokens)
        # Fallback: assume max_tokens if no ground truth
        return max(0, self.max_tokens - self.generated_tokens)
    
    # ------------------------------------------------------------------
    # Lifecycle management
    # ------------------------------------------------------------------
    
    def mark_arrived(self):
        """Mark request as arrived"""
        self.arrival_time = time.time()
        self.status = RequestStatus.PENDING
    
    def mark_prefill_start(self):
        """Mark start of prefill phase"""
        self.prefill_start_time = time.time()
        self.status = RequestStatus.PREFILLING
    
    def mark_prefill_end(self):
        """Mark end of prefill phase"""
        self.prefill_end_time = time.time()
        self.status = RequestStatus.ROUTING
    
    def mark_routed(self, gpu_id: int):
        """Mark routing decision made"""
        self.routing_time = time.time()
        self.assigned_decode_gpu_id = gpu_id
        self.status = RequestStatus.QUEUED
    
    def mark_decode_queued(self):
        """Mark request added to decode GPU queue"""
        self.decode_queue_time = time.time()
        self.status = RequestStatus.QUEUED
    
    def mark_decode_start(self):
        """Mark start of decode phase"""
        self.decode_start_time = time.time()
        self.status = RequestStatus.DECODING
    
    def mark_token_generated(self):
        """Record timestamp of generated token"""
        now = time.time()
        self.token_times.append(now)
        self.generated_tokens += 1
        
        # First token
        if self.first_token_time is None:
            self.first_token_time = now
    
    def mark_completed(self):
        """Mark request as completed"""
        self.completion_time = time.time()
        self.status = RequestStatus.COMPLETED
    
    def mark_failed(self, error_msg: str):
        """Mark request as failed"""
        self.error_message = error_msg
        self.status = RequestStatus.FAILED
        self.completion_time = time.time()
    
    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON export"""
        return {
            "request_id": self.request_id,
            "prompt": self.prompt[:100] + "..." if len(self.prompt) > 100 else self.prompt,
            "status": self.status.value,
            
            # Token counts
            "input_tokens": self.input_tokens,
            "generated_tokens": self.generated_tokens,
            "ground_truth_output_tokens": self.ground_truth_output_tokens,
            
            # Routing
            "assigned_decode_gpu_id": self.assigned_decode_gpu_id,
            
            # Latencies
            "ttft_ms": self.ttft * 1000 if self.ttft else None,
            "prefill_latency_ms": self.prefill_latency * 1000 if self.prefill_latency else None,
            "decode_queue_latency_ms": self.decode_queue_latency * 1000 if self.decode_queue_latency else None,
            "decode_latency_ms": self.decode_latency * 1000 if self.decode_latency else None,
            "e2e_latency_ms": self.e2e_latency * 1000 if self.e2e_latency else None,
            
            # TBT metrics
            "tbt_mean_ms": self.tbt_mean * 1000 if self.tbt_mean else None,
            "tbt_std_ms": self.tbt_std * 1000 if self.tbt_std else None,
            "tbt_p50_ms": self.tbt_p50 * 1000 if self.tbt_p50 else None,
            "tbt_p95_ms": self.tbt_p95 * 1000 if self.tbt_p95 else None,
            "tbt_p99_ms": self.tbt_p99 * 1000 if self.tbt_p99 else None,
            
            # Error
            "error_message": self.error_message,
        }
    
    def __repr__(self) -> str:
        return (
            f"Request(id={self.request_id}, "
            f"status={self.status.value}, "
            f"input_tokens={self.input_tokens}, "
            f"generated_tokens={self.generated_tokens}, "
            f"ttft={self.ttft:.3f}s" if self.ttft else "ttft=None)"
        )
