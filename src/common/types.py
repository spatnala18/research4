"""
Core data types for the shadow decode prototype.

These types are used across workload generation, orchestration, and analysis.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from datetime import datetime
import json


@dataclass
class Request:
    """Represents a single inference request.
    
    Attributes:
        request_id: Unique identifier for the request
        prompt: The actual text prompt to send to vLLM
        prompt_tokens: Approximate number of tokens in prompt (for workload characterization)
        max_tokens: Maximum number of tokens to generate
        arrival_time: Scheduled arrival time in seconds from experiment start
        is_straggler_trigger: Whether this request has "heavy" characteristics designed to cause stragglers
    """
    request_id: str
    prompt: str
    prompt_tokens: int
    max_tokens: int
    arrival_time: float
    is_straggler_trigger: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Request":
        """Create Request from dictionary."""
        return cls(**data)


@dataclass
class TokenEvent:
    """Represents a single token generation event.
    
    Used for detailed per-token timing analysis.
    
    Attributes:
        request_id: Which request this token belongs to
        token_index: Position of this token in the output (0-indexed)
        token: The actual generated token text
        timestamp: Absolute timestamp when this token was received (monotonic clock)
    """
    request_id: str
    token_index: int
    token: str
    timestamp: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class RequestMetrics:
    """Aggregated metrics for a completed request.
    
    Computed from TokenEvents after request completes.
    
    Attributes:
        request_id: Unique identifier
        ttft: Time to first token (seconds) - prefill + KV transfer + first decode
        e2e_latency: End-to-end latency (seconds) from send to last token
        num_tokens: Number of generated tokens
        itl_mean: Mean inter-token latency (seconds)
        itl_p50: Median inter-token latency (seconds)
        itl_p95: 95th percentile inter-token latency (seconds)
        itl_p99: 99th percentile inter-token latency (seconds)
        is_straggler_trigger: Whether this was a heavy request
        was_detected_straggler: Whether our detector flagged it (for analysis)
    """
    request_id: str
    ttft: float
    e2e_latency: float
    num_tokens: int
    itl_mean: float
    itl_p50: float
    itl_p95: float
    itl_p99: float
    is_straggler_trigger: bool
    was_detected_straggler: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class RunManifest:
    """Metadata for an experimental run.
    
    Documents configuration and environment for reproducibility.
    
    Attributes:
        run_id: Unique identifier for this run (e.g., "baseline_run1")
        run_type: Type of run ("baseline", "injected_medium", "injected_heavy")
        timestamp: ISO timestamp when run started
        workload_path: Path to the workload JSON file used
        model: Model name (e.g., "meta-llama/Meta-Llama-3.1-8B-Instruct")
        max_model_len: Context length used
        num_requests: Total requests in workload
        injector_config: Injector settings if applicable (None for baseline)
        vllm_config: vLLM instance settings (ports, GPU IDs, etc.)
        notes: Optional notes about the run
    """
    run_id: str
    run_type: str
    timestamp: str
    workload_path: str
    model: str
    max_model_len: int
    num_requests: int
    injector_config: Optional[Dict[str, Any]] = None
    vllm_config: Optional[Dict[str, Any]] = None
    notes: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def save(self, filepath: str):
        """Save manifest to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> "RunManifest":
        """Load manifest from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)


@dataclass
class WorkloadConfig:
    """Configuration for workload generation.
    
    Extracted from experiment config YAML for type safety.
    """
    num_requests: int
    straggler_ratio: float
    seed: int
    prompt_len_normal_min: int
    prompt_len_normal_max: int
    prompt_len_trigger_min: int
    prompt_len_trigger_max: int
    output_len_normal_min: int
    output_len_normal_max: int
    output_len_trigger_min: int
    output_len_trigger_max: int
    mean_qps: float
    burst_windows: List[float]
    burst_count: int
    burst_spacing_ms: float
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkloadConfig":
        """Create from nested config dictionary."""
        return cls(
            num_requests=data['num_requests'],
            straggler_ratio=data['straggler_ratio'],
            seed=data['seed'],
            prompt_len_normal_min=data['prompt_lengths']['normal_min'],
            prompt_len_normal_max=data['prompt_lengths']['normal_max'],
            prompt_len_trigger_min=data['prompt_lengths']['trigger_min'],
            prompt_len_trigger_max=data['prompt_lengths']['trigger_max'],
            output_len_normal_min=data['output_lengths']['normal_min'],
            output_len_normal_max=data['output_lengths']['normal_max'],
            output_len_trigger_min=data['output_lengths']['trigger_min'],
            output_len_trigger_max=data['output_lengths']['trigger_max'],
            mean_qps=data['arrival']['mean_qps'],
            burst_windows=data['arrival']['burst_windows'],
            burst_count=data['arrival']['burst_count'],
            burst_spacing_ms=data['arrival']['burst_spacing_ms'],
        )
