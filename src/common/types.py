"""Shared data types."""

from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class Request:
    """Request data structure."""
    id: str
    prompt: str
    parameters: Dict[str, Any]

@dataclass
class Response:
    """Response data structure."""
    request_id: str
    text: str
    latency: float