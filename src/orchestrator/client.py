"""
Orchestrator client for sending requests and collecting metrics.

Handles:
- Reading workload JSON
- Scheduling requests by arrival time
- Streaming tokens from vLLM
- Recording per-token timestamps
"""

import asyncio
import time
from typing import List, Optional
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from openai import AsyncOpenAI
from src.common.types import Request, TokenEvent
from src.common.utils import setup_logging

logger = setup_logging(__name__)


class OrchestratorClient:
    """Client for sending requests to vLLM and collecting timing data."""
    
    def __init__(
        self,
        prefill_url: str = "http://localhost:8100/v1",
        decode_url: str = "http://localhost:8200/v1",
        use_disaggregated: bool = True
    ):
        """Initialize orchestrator client.
        
        Args:
            prefill_url: URL for prefill instance
            decode_url: URL for decode instance (primary)
            use_disaggregated: If True, send to prefill then decode. If False, direct to decode.
        """
        self.prefill_client = AsyncOpenAI(base_url=prefill_url, api_key="EMPTY")
        self.decode_client = AsyncOpenAI(base_url=decode_url, api_key="EMPTY")
        self.use_disaggregated = use_disaggregated
        
        self.token_events: List[TokenEvent] = []
        self.start_time: Optional[float] = None
    
    async def run_workload(self, requests: List[Request]) -> List[TokenEvent]:
        """Execute workload according to scheduled arrival times.
        
        Args:
            requests: List of Request objects (should be sorted by arrival_time)
        
        Returns:
            List of all TokenEvent objects collected
        """
        self.token_events = []
        self.start_time = time.monotonic()
        
        logger.info(f"Starting workload with {len(requests)} requests")
        logger.info(f"Expected duration: ~{requests[-1].arrival_time:.1f}s")
        
        # Create tasks for all requests
        tasks = []
        for request in requests:
            task = asyncio.create_task(
                self._send_request_at_time(request)
            )
            tasks.append(task)
        
        # Wait for all requests to complete
        await asyncio.gather(*tasks, return_exceptions=True)
        
        logger.info(f"Workload complete. Collected {len(self.token_events)} token events")
        
        return self.token_events
    
    async def _send_request_at_time(self, request: Request):
        """Send a request at its scheduled arrival time.
        
        Args:
            request: Request object with arrival_time
        """
        # Calculate wait time
        elapsed = time.monotonic() - self.start_time
        wait_time = request.arrival_time - elapsed
        
        if wait_time > 0:
            await asyncio.sleep(wait_time)
        
        # Send request and collect tokens
        try:
            events = await self._send_request(request)
            self.token_events.extend(events)
        except Exception as e:
            logger.error(f"Request {request.request_id} failed: {e}")
    
    async def _send_request(self, request: Request) -> List[TokenEvent]:
        """Send a single request and collect token events.
        
        Args:
            request: Request object
        
        Returns:
            List of TokenEvent objects for this request
        """
        logger.debug(f"Sending {request.request_id} (trigger={request.is_straggler_trigger})")
        
        events = []
        token_index = 0
        
        try:
            # For disaggregated mode, we send directly to decode
            # (prefill happens automatically via KV transfer)
            # For simplicity in this phase, we just use decode directly
            stream = await self.decode_client.completions.create(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct",
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                stream=True,
                extra_body={"request_id": request.request_id}
            )
            
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].text:
                    timestamp = time.monotonic()
                    token_text = chunk.choices[0].text
                    
                    event = TokenEvent(
                        request_id=request.request_id,
                        token_index=token_index,
                        token=token_text,
                        timestamp=timestamp
                    )
                    events.append(event)
                    token_index += 1
            
            logger.debug(f"✓ {request.request_id} complete ({len(events)} tokens)")
        
        except Exception as e:
            logger.error(f"Error streaming {request.request_id}: {e}")
            raise
        
        return events
    
    def get_events_for_request(self, request_id: str) -> List[TokenEvent]:
        """Get all token events for a specific request.
        
        Args:
            request_id: Request identifier
        
        Returns:
            List of TokenEvent objects for that request
        """
        return [e for e in self.token_events if e.request_id == request_id]
