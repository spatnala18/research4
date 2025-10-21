"""Shared utilities."""

import time
import logging

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(level=logging.INFO)
    
def measure_time(func):
    """Decorator to measure function execution time."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        return result, end - start
    return wrapper