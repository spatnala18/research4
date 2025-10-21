"""
Disaggregated Router for vLLM Prefill/Decode Coordination.

This module implements request routing for vLLM's disaggregated inference mode,
which separates prefill (prompt processing) and decode (token generation) onto
different GPU instances with KV cache transfer via P2pNcclConnector.

Key responsibility: Decorate request_ids with endpoint metadata required by
P2pNcclConnector for KV routing.

Request ID Format:
    {base_id}___prefill_addr_{ip}:{port}______decode_addr_{ip}:{port}

Example:
    req-abc123___prefill_addr_172.27.150.81:8100______decode_addr_172.27.150.81:8200
"""

import asyncio
import logging
import uuid
from typing import AsyncGenerator, Optional
from urllib.parse import urlparse

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


class DisaggregatedRouter:
    """
    Routes requests through disaggregated prefill and decode instances.
    
    Workflow:
        1. Generate decorated request_id with endpoint metadata
        2. Send prefill-only request to prefill instance (compute KV cache)
        3. Send decode request to decode instance with same request_id (load KV, generate)
        4. Stream output tokens back to caller
    
    The request_id decoration is critical for P2pNcclConnector to route KV transfers:
        - Prefill parses decode address to know where to send KV
        - Decode parses prefill address to know where to receive KV from
    """
    
    def __init__(
        self,
        prefill_url: str,
        decode_url: str,
        prefill_timeout: float = 60.0,
        decode_timeout: float = 300.0,
    ):
        """
        Initialize router with prefill and decode endpoints.
        
        Args:
            prefill_url: URL of prefill instance (e.g., "http://172.27.150.81:8100/v1")
            decode_url: URL of decode instance (e.g., "http://172.27.150.81:8200/v1")
            prefill_timeout: Max seconds to wait for prefill completion (default 60s)
            decode_timeout: Max seconds to wait for decode completion (default 300s)
        """
        self.prefill_url = prefill_url
        self.decode_url = decode_url
        self.prefill_timeout = prefill_timeout
        self.decode_timeout = decode_timeout
        
        # Parse URLs to extract IP:port for request_id decoration
        self.prefill_endpoint = self._extract_endpoint(prefill_url)
        self.decode_endpoint = self._extract_endpoint(decode_url)
        
        # Create async OpenAI clients
        self.prefill_client = AsyncOpenAI(
            base_url=prefill_url,
            api_key="EMPTY",
            timeout=prefill_timeout,
        )
        self.decode_client = AsyncOpenAI(
            base_url=decode_url,
            api_key="EMPTY",
            timeout=decode_timeout,
        )
        
        logger.info(
            f"DisaggregatedRouter initialized: "
            f"prefill={self.prefill_endpoint}, decode={self.decode_endpoint}"
        )
    
    @staticmethod
    def _extract_endpoint(url: str) -> str:
        """
        Extract 'host:port' from URL.
        
        Args:
            url: Full URL (e.g., "http://172.27.150.81:8100/v1")
        
        Returns:
            Endpoint string (e.g., "172.27.150.81:8100")
        """
        parsed = urlparse(url)
        host = parsed.hostname or "localhost"
        port = parsed.port or 8000
        return f"{host}:{port}"
    
    def generate_request_id(self, base_id: Optional[str] = None) -> str:
        """
        Generate decorated request_id with P2P endpoint metadata.
        
        Format required by P2pNcclConnector:
            {base_id}___prefill_addr_{ip}:{port}______decode_addr_{ip}:{port}
        
        Args:
            base_id: Optional base identifier. If None, generates UUID.
        
        Returns:
            Decorated request_id string
        
        Example:
            >>> router = DisaggregatedRouter("http://10.0.0.1:8100/v1", "http://10.0.0.1:8200/v1")
            >>> router.generate_request_id("req-123")
            'req-123___prefill_addr_10.0.0.1:8100______decode_addr_10.0.0.1:8200'
        """
        if base_id is None:
            base_id = f"req-{uuid.uuid4().hex[:12]}"
        
        decorated_id = (
            f"{base_id}"
            f"___prefill_addr_{self.prefill_endpoint}___"
            f"___decode_addr_{self.decode_endpoint}"
        )
        return decorated_id
    
    async def send_prefill_request(
        self,
        request_id: str,
        prompt: str,
        model: str,
        **kwargs,
    ) -> None:
        """
        Send prefill-only request to compute and store KV cache.
        
        This is a non-streaming request that computes the KV cache for the prompt
        and stores it in the P2pNcclConnector for later retrieval by decode.
        
        Args:
            request_id: Decorated request_id (must contain endpoint metadata)
            prompt: Input prompt text
            model: Model identifier
            **kwargs: Additional OpenAI API parameters
        
        Raises:
            Exception: If prefill request fails or times out
        """
        logger.debug(f"Sending prefill request: {request_id}")
        
        try:
            # For prefill-only, we use max_tokens=1 and ignore_eos=True
            # This ensures prefill computes KV but doesn't generate tokens
            # Note: Some vLLM versions support prefill_only flag directly
            response = await self.prefill_client.completions.create(
                model=model,
                prompt=prompt,
                max_tokens=1,  # Minimal generation
                stream=False,  # Non-streaming
                extra_body={
                    "request_id": request_id,
                    "ignore_eos": True,  # Don't stop early
                },
                **kwargs,
            )
            logger.debug(f"Prefill completed: {request_id}, usage={response.usage}")
            
        except Exception as e:
            logger.error(f"Prefill request failed for {request_id}: {e}")
            raise
    
    async def send_decode_request(
        self,
        request_id: str,
        prompt: str,
        model: str,
        max_tokens: int,
        **kwargs,
    ) -> AsyncGenerator[dict, None]:
        """
        Send decode request to generate tokens using prefill's KV cache.
        
        This is a streaming request that loads KV from the prefill instance
        and generates output tokens incrementally.
        
        Args:
            request_id: Decorated request_id (same as used in prefill)
            prompt: Input prompt text (same as prefill)
            model: Model identifier
            max_tokens: Max tokens to generate
            **kwargs: Additional OpenAI API parameters
        
        Yields:
            Token chunks in OpenAI streaming format
        
        Raises:
            Exception: If decode request fails or times out
        """
        logger.debug(f"Sending decode request: {request_id}, max_tokens={max_tokens}")
        
        try:
            stream = await self.decode_client.completions.create(
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                stream=True,  # Streaming for token-by-token
                extra_body={
                    "request_id": request_id,
                },
                **kwargs,
            )
            
            async for chunk in stream:
                yield chunk
            
            logger.debug(f"Decode completed: {request_id}")
            
        except Exception as e:
            logger.error(f"Decode request failed for {request_id}: {e}")
            raise
    
    async def complete(
        self,
        prompt: str,
        max_tokens: int,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
        request_id: Optional[str] = None,
        **kwargs,
    ) -> AsyncGenerator[dict, None]:
        """
        End-to-end completion through disaggregated prefill/decode pipeline.
        
        This is the main entry point for disaggregated inference. It:
        1. Generates decorated request_id
        2. Sends prefill request (computes KV)
        3. Sends decode request (generates tokens)
        4. Streams results back to caller
        
        Args:
            prompt: Input prompt text
            max_tokens: Max tokens to generate
            model: Model identifier
            request_id: Optional base request_id (will be decorated)
            **kwargs: Additional OpenAI API parameters
        
        Yields:
            Token chunks in OpenAI streaming format
        
        Example:
            >>> async for chunk in router.complete("Hello", max_tokens=10):
            ...     print(chunk.choices[0].text, end="")
            world! How are you?
        """
        # Generate decorated request_id with endpoint metadata
        decorated_id = self.generate_request_id(request_id)
        logger.info(f"Starting disaggregated completion: {decorated_id}")
        
        try:
            # Step 1: Prefill (compute KV cache)
            await self.send_prefill_request(
                request_id=decorated_id,
                prompt=prompt,
                model=model,
                **kwargs,
            )
            
            # Step 2: Decode (generate tokens using KV)
            async for chunk in self.send_decode_request(
                request_id=decorated_id,
                prompt=prompt,
                model=model,
                max_tokens=max_tokens,
                **kwargs,
            ):
                yield chunk
        
        except Exception as e:
            logger.error(f"Disaggregated completion failed for {decorated_id}: {e}")
            raise


async def test_router():
    """Test the router with a simple request."""
    import sys
    
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    # Create router with localhost endpoints
    router = DisaggregatedRouter(
        prefill_url="http://localhost:8100/v1",
        decode_url="http://localhost:8200/v1",
    )
    
    # Test request_id generation
    test_id = router.generate_request_id("test-123")
    print(f"Generated request_id: {test_id}")
    assert "___prefill_addr_" in test_id
    assert "___decode_addr_" in test_id
    
    # Test full completion (requires running vLLM instances)
    if "--run" in sys.argv:
        prompt = "The capital of France is"
        print(f"\nSending request: '{prompt}'")
        
        try:
            async for chunk in router.complete(prompt, max_tokens=10):
                if chunk.choices and chunk.choices[0].text:
                    print(chunk.choices[0].text, end="", flush=True)
            print()  # Newline
        except Exception as e:
            print(f"\nError: {e}")
            return 1
    
    return 0


if __name__ == "__main__":
    exit(asyncio.run(test_router()))
