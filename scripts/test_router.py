#!/usr/bin/env python3
"""
Test disaggregated router with a simple request.
"""
import asyncio
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.orchestrator.disagg_router import DisaggregatedRouter
from src.common.utils import setup_logging

logger = setup_logging(__name__)


async def test_simple_request():
    """Test router with a simple completion."""
    
    # Create router
    router = DisaggregatedRouter(
        prefill_url="http://localhost:8100/v1",
        decode_url="http://localhost:8200/v1",
    )
    
    # Test request
    prompt = "The capital of France is"
    max_tokens = 10
    
    logger.info(f"Sending test request: '{prompt}' (max_tokens={max_tokens})")
    
    try:
        output_text = ""
        async for chunk in router.complete(prompt=prompt, max_tokens=max_tokens):
            if chunk.choices and chunk.choices[0].text:
                token = chunk.choices[0].text
                output_text += token
                print(token, end="", flush=True)
        
        print()  # Newline
        logger.info(f"✓ Request completed successfully")
        logger.info(f"Output: {output_text}")
        return 0
        
    except Exception as e:
        logger.error(f"✗ Request failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(asyncio.run(test_simple_request()))
