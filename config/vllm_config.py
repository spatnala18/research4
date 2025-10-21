"""vLLM instance configurations."""

# Default configuration for vLLM instances
DEFAULT_CONFIG = {
    "model": "facebook/opt-6.7b",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.8,
    "max_num_batched_tokens": 2048,
    "max_num_seqs": 256,
    "quantization": None,
}