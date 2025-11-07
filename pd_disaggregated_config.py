"""
Configuration file for PD-Disaggregated vLLM System
"""

# ============================================================================
# Model Configuration
# ============================================================================
MODEL_NAME = "facebook/opt-125m"  # Small model for testing KV transfer setup
# MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"  # Qwen 2.5 32B (switch after testing)
QUANTIZATION = None  # No quantization (use full precision)
DTYPE = "bfloat16"  # activation/compute dtype (bf16/fp16)
MAX_MODEL_LEN = 512  # Reduced context for faster testing

# ============================================================================
# GPU Assignment
# ============================================================================
GPU_PREFILL = 2  # GPU-C for Prefill
GPU_DECODE_A = 0  # GPU-A for normal Decode
GPU_DECODE_B = 1  # GPU-B for rescue Decode (reserved for migration)

# ============================================================================
# KV Cache Configuration
# ============================================================================
KV_CACHE_DTYPE = "auto"  # KV cache dtype (auto will use fp16/bf16 based on model)
# Large block size for faster DMA migration (vLLM uses block_size in tokens)
# For ~1-4 MB blocks with bf16: assuming ~2 bytes per token per layer
# For Llama-3 34B with ~60 layers, need ~120 bytes/token
# 1 MB / 120 bytes ≈ 8700 tokens, but vLLM typically uses power-of-2 or smaller
# Using 128 tokens per block (max allowed by vLLM)
BLOCK_SIZE = 128  # tokens per block (must be 1, 8, 16, 32, 64, or 128)
GPU_MEMORY_UTILIZATION = 0.85  # Leave room for large KV cache

# ============================================================================
# Decode-A Configuration (Normal Decode with Continuous Batching)
# ============================================================================
MAX_NUM_SEQS_DECODE_A = 64  # Max active sequences (32-64 range)
# Continuous batching is ON by default in vLLM

# ============================================================================
# Decode-B Configuration (Rescue Decode)
# ============================================================================
MAX_NUM_SEQS_DECODE_B = 16  # Reserved for migrated long decodes

# ============================================================================
# Disabled Features
# ============================================================================
ENABLE_SPEC_DECODE = False  # Speculative decoding OFF
ENABLE_SLIDING_WINDOW = False  # Sliding window OFF
ENABLE_CPU_OFFLOAD = False  # CPU offload OFF
ENABLE_KV_QUANTIZATION = False  # KV quantization OFF

# ============================================================================
# Network/Communication Configuration
# ============================================================================
# Ports for each service
PREFILL_PORT = 8000
DECODE_A_PORT = 8001
DECODE_B_PORT = 8002
PROXY_CLIENT_PORT = 10002  # Client-facing proxy port (routes requests) - using 10002 to avoid conflict

# ============================================================================
# KV Transfer Configuration (vLLM built-in disaggregation)
# ============================================================================
# Use P2pNcclConnector for single-node GPU-to-GPU KV transfer
KV_CONNECTOR = "P2pNcclConnector"
KV_IP = "0.0.0.0"  # Listen on all interfaces
PROXY_IP = "127.0.0.1"  # Proxy IP for service discovery (must be reachable address, not 0.0.0.0)
PROXY_PORT = "30001"  # Service discovery port (MUST be string)
KV_PORT_PREFILL = "21001"  # ZMQ port for Prefill (MUST be string)
KV_PORT_DECODE_A = "22001"  # ZMQ port for Decode-A (MUST be string)
KV_PORT_DECODE_B = "22002"  # ZMQ port for Decode-B (MUST be string)
KV_PARALLEL_SIZE = 2  # Number of instances (Prefill + Decode-A)
KV_BUFFER_SIZE = 1e1  # Small buffer for producer (1e1), large for consumer (8e9)
KV_BUFFER_DEVICE = "cuda"

# KV roles for each instance
KV_ROLE_PREFILL = "kv_producer"  # Prefill produces KV caches
KV_ROLE_DECODE_A = "kv_consumer"  # Decode-A consumes KV caches
KV_ROLE_DECODE_B = "kv_consumer"  # Decode-B also consumes (for migration)

# KV ranks (0 = prefill, 1 = decode-a, 2 = decode-b)
KV_RANK_PREFILL = 0
KV_RANK_DECODE_A = 1
KV_RANK_DECODE_B = 2

# Extra configuration for P2pNcclConnector
# CRITICAL: Includes proxy_ip, proxy_port, http_port, send_type, nccl_num_channels
KV_CONNECTOR_EXTRA_CONFIG = {
    "proxy_ip": PROXY_IP,  # Proxy for service discovery
    "proxy_port": PROXY_PORT,
    "http_port": 8000,  # MUST match PREFILL_PORT
    "send_type": "PUT_ASYNC",  # Async send
    "nccl_num_channels": "16",  # NCCL channels
}
KV_CONNECTOR_EXTRA_CONFIG_DECODE_A = {
    "proxy_ip": PROXY_IP,
    "proxy_port": PROXY_PORT,
    "http_port": 8001,  # MUST match DECODE_A_PORT
    "send_type": "PUT_ASYNC",
    "nccl_num_channels": "16",
}
KV_CONNECTOR_EXTRA_CONFIG_DECODE_B = {
    "proxy_ip": PROXY_IP,
    "proxy_port": PROXY_PORT,
    "http_port": 8002,  # MUST match DECODE_B_PORT
    "send_type": "PUT_ASYNC",
    "nccl_num_channels": "16",
}

# ============================================================================
# Logging and Monitoring
# ============================================================================
LOG_LEVEL = "INFO"
ENABLE_METRICS = True

# ============================================================================
# Trust Remote Code (required for some Llama models)
# ============================================================================
TRUST_REMOTE_CODE = True

# ============================================================================
# Baseline Configuration (for baseline experiments without disaggregation)
# ============================================================================
BASELINE_GPU = 0  # Single GPU for baseline (use GPU-0/Decode-A)
BASELINE_PORT = 8000
BASELINE_HOST = "0.0.0.0"
BASELINE_SERVER_URL = "http://localhost:8000/v1"  # OpenAI-compatible API endpoint

# ============================================================================
# vLLM Client Configuration
# ============================================================================
VLLM_CLIENT_TIMEOUT = 120.0  # Request timeout in seconds (long for stragglers)
VLLM_CLIENT_MAX_RETRIES = 3  # Maximum retry attempts
VLLM_CLIENT_RETRY_DELAY = 1.0  # Delay between retries in seconds

# Generation parameters
DEFAULT_TEMPERATURE = 0.0  # Greedy decoding for deterministic results
DEFAULT_TOP_P = 1.0  # Nucleus sampling (1.0 = disabled)
DEFAULT_MAX_TOKENS = 512  # Default max tokens to generate

# Testing configuration
TEST_MODEL_SMALL = "facebook/opt-125m"  # Small model for quick testing
TEST_MODEL_LARGE = MODEL_NAME  # Full model for experiments
