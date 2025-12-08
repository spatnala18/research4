# vLLM Disaggregated Serving Setup Summary - 1P1D Architecture

## Overview
Successfully implemented and tested a 1 Prefill + 1 Decode (1P1D) disaggregated serving setup using vLLM with P2P NCCL communication on H100 GPUs.

## Architecture Components

### 1. **Proxy Server**
- **Purpose**: Routes incoming requests to prefill and decode instances
- **Ports**: 
  - HTTP: 10005 (client requests)
  - ZMQ: 30005 (service discovery)
- **File**: `disagg_proxy_p2p_nccl_xpyd.py`
- **Key Functions**:
  - Maintains registry of active prefill and decode instances
  - Round-robin load balancing
  - Generates unique request IDs with prefill/decode address mapping
  - Forwards requests to prefill (with max_tokens=1) then decode (with original request)

### 2. **Prefill Server**
- **Purpose**: Processes input prompts and generates initial KV cache
- **GPU**: GPU 0
- **Ports**:
  - HTTP: 20011 (API requests)
  - KV: 21011 (NCCL communication)
- **Configuration**:
  - Model: facebook/opt-125m
  - Max model length: 2048 tokens
  - Max batched tokens: 2048
  - GPU memory utilization: 0.9
  - KV buffer size: 10 bytes (minimal, as it only sends KV cache)
  - Role: kv_producer

### 3. **Decode Server**
- **Purpose**: Receives KV cache and generates output tokens
- **GPU**: GPU 1
- **Ports**:
  - HTTP: 20012 (API requests)
  - KV: 22011 (NCCL communication)
- **Configuration**:
  - Model: facebook/opt-125m
  - Max model length: 2048 tokens
  - Max batched tokens: 2048
  - GPU memory utilization: 0.7
  - KV buffer size: 8GB (large buffer to receive KV caches)
  - Role: kv_consumer

## Environment Setup

### Conda Environment
```bash
Environment: /home/hice1/apandit63/scratch/envs/sysml_research4
Python: 3.10
```

### Key Dependencies
```
vllm>=0.11.0
pandas
datasets
quart
aiohttp
msgpack-python
pyzmq
torch==2.8.0
transformers>=4.55.2
```

## Files Created/Modified

1. **disagg_example_p2p_nccl_1p1d.sh**
   - Main launch script for 1P1D setup
   - Configures and starts all three components
   - Health checks and automatic cleanup

2. **disagg_proxy_p2p_nccl_xpyd.py**
   - Modified to use environment variables for port configuration
   - Supports dynamic proxy port and HTTP port settings

3. **requirements.txt**
   - Contains all Python dependencies

## Request Execution Flow

### High-Level Flow
```
Client → Proxy → Prefill → (KV Cache Transfer) → Decode → Proxy → Client
```

### Detailed Step-by-Step Flow

#### Step 1: Client Sends Request
```bash
POST http://localhost:10005/v1/completions
{
  "model": "facebook/opt-125m",
  "prompt": "Hello, my name is",
  "max_tokens": 20,
  "temperature": 0
}
```

#### Step 2: Proxy Processing
1. **Request Reception**: Proxy receives request on port 10005
2. **Instance Selection**: 
   - Round-robin selection of prefill instance (172.27.150.86:20011)
   - Round-robin selection of decode instance (172.27.150.86:20012)
3. **Request ID Generation**:
   ```
   ___prefill_addr_172.27.150.86:21011___decode_addr_172.27.150.86:22011_[UUID]
   ```
   This encodes both the prefill and decode ZMQ addresses in the request ID

#### Step 3: Prefill Request
1. **Request Modification**: Proxy modifies original request
   ```json
   {
     "model": "facebook/opt-125m",
     "prompt": "Hello, my name is",
     "max_tokens": 1,  // Changed from 20 to 1
     "temperature": 0
   }
   ```
2. **Forward to Prefill**: `POST http://172.27.150.86:20011/v1/completions`
3. **Prefill Processing**:
   - Tokenizes input prompt (6 tokens for "Hello, my name is")
   - Runs forward pass through model layers
   - Generates KV cache for all layers
   - Generates exactly 1 output token (due to max_tokens=1)
   - Extracts decode address from request ID
   - **Async KV Cache Transfer**: Uses PUT_ASYNC mode via NCCL
     - Sends KV cache to decode server at 172.27.150.86:22011
     - Transfer happens over NCCL channel (GPU-to-GPU communication)
     - Transfer uses 16 NCCL channels for high bandwidth
   - Returns minimal response to proxy

#### Step 4: KV Cache Transfer (P2P NCCL)
1. **NCCL Connection**: 
   - Prefill GPU 0 ↔ Decode GPU 1
   - Direct GPU-to-GPU communication
   - World size = 2, symmetric TP
2. **Transfer Details**:
   - Method: PUT_ASYNC (non-blocking)
   - Data: KV cache tensors for all model layers
   - Protocol: NCCL over PCIe/NVLink
   - Channels: 16 parallel channels
3. **Buffer Management**:
   - Decode server receives KV cache into GPU buffer (8GB)
   - If buffer full, overflow to CPU tensor memory pool
   - KV cache stored with unique request ID for retrieval

#### Step 5: Decode Request
1. **Forward Original Request**: Proxy sends original request to decode
   ```json
   {
     "model": "facebook/opt-125m",
     "prompt": "Hello, my name is",
     "max_tokens": 20,  // Original value
     "temperature": 0
   }
   ```
2. **Decode Processing**:
   - Receives request with embedded request ID
   - Extracts request ID to locate KV cache
   - **Retrieves KV cache** from GPU buffer or memory pool
   - **Skips prefill computation** (reuses received KV cache)
   - Continues generation from where prefill left off
   - Generates 20 output tokens autoregressively
   - Each token generation:
     - Updates KV cache with new token's key/value
     - Runs attention over all previous tokens (using cached KVs)
     - Samples next token

#### Step 6: Response Assembly
1. **Decode Response**:
   ```json
   {
     "id": "cmpl-___prefill_addr_172.27.150.86:21011___decode_addr_172.27.150.86:22011_...",
     "object": "text_completion",
     "model": "facebook/opt-125m",
     "choices": [{
       "text": " J.C. and I am a student at the University of California, Berkeley. I am a",
       "finish_reason": "length"
     }],
     "usage": {
       "prompt_tokens": 6,
       "completion_tokens": 20,
       "total_tokens": 26
     }
   }
   ```

#### Step 7: Response Return
1. Decode server streams response to proxy
2. Proxy forwards response stream to client
3. Client receives complete response

## Performance Characteristics

### Token Breakdown
- **Prompt tokens**: 6 ("Hello, my name is")
- **Completion tokens**: 20 (generated output)
- **Total tokens**: 26

### Computational Distribution
- **Prefill server**: 
  - Processes 6 input tokens
  - Generates 1 output token
  - Computes and transfers KV cache
  
- **Decode server**:
  - Skips prefill (uses received KV cache)
  - Generates 19 additional tokens
  - Each token: O(n) attention over previous tokens

### Advantages of Disaggregation
1. **Resource Specialization**:
   - Prefill: High memory bandwidth, parallel processing
   - Decode: Sequential generation, lower memory needs

2. **Independent Scaling**:
   - Can scale prefill and decode independently
   - 1P3D for decode-heavy workloads
   - 3P1D for prefill-heavy workloads

3. **KV Cache Reuse**:
   - Prefill computation done once
   - Multiple decode servers can handle different continuation scenarios
   - Reduced latency for decode-only operations

## Key Configuration Parameters

### Model Constraints
- **facebook/opt-125m**: Max sequence length = 2048 tokens
- Must set `max_model_len` and `max_num_batched_tokens` ≤ 2048
- Using larger values causes validation errors

### Port Assignments
```
Proxy HTTP:     10005
Proxy ZMQ:      30005
Prefill HTTP:   20011
Prefill KV:     21011
Decode HTTP:    20012
Decode KV:      22011
```

### GPU Memory Utilization
- Prefill: 0.9 (can use more since no decode cache needed)
- Decode: 0.7 (needs space for received KV caches)

### NCCL Configuration
```json
{
  "send_type": "PUT_ASYNC",
  "nccl_num_channels": "16"
}
```

## Running the Setup

### 1. Activate Environment
```bash
conda activate /home/hice1/apandit63/scratch/envs/sysml_research4
```

### 2. Clean Up Previous Instances
```bash
pkill -9 -f "disagg_proxy" 2>/dev/null
pkill -9 -f "vllm" 2>/dev/null
sleep 2
```

### 3. Launch Services
```bash
./disagg_example_p2p_nccl_1p1d.sh
```

### 4. Wait for Startup
- Proxy starts in ~2 seconds
- Prefill server takes ~30-40 seconds (model download + load)
- Decode server takes ~30-40 seconds (model download + load)
- Service discovery registration: ~5 seconds

### 5. Test Request
```bash
curl -X POST http://localhost:10005/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "facebook/opt-125m",
    "prompt": "Hello, my name is",
    "max_tokens": 20,
    "temperature": 0
  }'
```

## Troubleshooting

### Common Issues

1. **Port Already in Use**
   - Clean up with: `pkill -9 -f "vllm"`
   - Check ports: `netstat -tuln | grep -E ":(10005|20011|20012)"`

2. **Model Access Denied** (for gated models)
   - Set HF_TOKEN: `export HF_TOKEN=hf_your_token_here`
   - Use open models like facebook/opt-125m

3. **Max Model Length Error**
   - Ensure max_model_len ≤ model's max_position_embeddings
   - For opt-125m: use 2048 or less

4. **Division by Zero in Proxy**
   - Wait for servers to register with proxy (~5 seconds)
   - Check proxy.log for registration messages

## Log Files

Monitor progress and debug issues:
```bash
tail -f prefill.log   # Prefill server logs
tail -f decode.log    # Decode server logs
tail -f proxy.log     # Proxy server logs
```

## Future Enhancements

1. **Multi-Instance Support**: Scale to 3P3D, 1P3D, etc.
2. **Smart Load Balancing**: Use trie-based routing for prefix matching
3. **Health Monitoring**: Automatic instance removal on timeout
4. **Metrics Collection**: Track latency, throughput, KV cache hit rates
5. **Larger Models**: Test with Llama-3.1-8B-Instruct (requires HF authentication)

## Success Criteria

✅ All three components start successfully
✅ Service discovery registers prefill and decode instances
✅ Proxy routes requests correctly
✅ KV cache transfers via NCCL
✅ Decode server reuses KV cache (skips prefill)
✅ Client receives complete, coherent responses

## Test Results

**Successful Test Request**:
- Input: "Hello, my name is"
- Output: " J.C. and I am a student at the University of California, Berkeley. I am a"
- Latency: ~2-3 seconds (including model inference)
- Status: ✅ Working

---

**Setup Date**: November 6-7, 2025  
**Environment**: H100 GPUs, PACE Cluster  
**vLLM Version**: 0.11.0
