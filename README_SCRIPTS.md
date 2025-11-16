# vLLM Disaggregated Serving Scripts

This directory contains scripts to easily manage the vLLM disaggregated serving system with 1 Prefill + 1 Decode (1P1D) configuration.

## Quick Start

### Starting the System

```bash
./startup.sh
```

This will:
- Launch the proxy server on ports 10005 (HTTP) and 30005 (ZMQ)
- Launch the prefill server on GPU 0 (port 20011, KV port 21011)
- Launch the decode server on GPU 1 (port 20012, KV port 22011)
- Wait for all servers to initialize
- Report when the system is ready

Expected startup time: ~60-90 seconds

### Stopping the System

```bash
./cleanup.sh
```

This will:
- Stop all vLLM server processes
- Stop the proxy server
- Free all network ports used by the system
- Verify cleanup completed successfully

### Testing the System

After startup completes, test with:

```bash
curl -X POST http://localhost:10005/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "facebook/opt-125m",
    "prompt": "Hello, my name is",
    "max_tokens": 20,
    "temperature": 0.0
  }'
```

## Configuration

### Default Settings

- **Model**: `facebook/opt-125m`
- **Prefill GPU**: 0 (memory: 0.85)
- **Decode GPU**: 1 (memory: 0.7)
- **Proxy HTTP Port**: 10005
- **Prefill Port**: 20011
- **Decode Port**: 20012

### Optimizations Status

All optimizations are **DISABLED** for baseline performance testing:
- ✗ Speculative decoding
- ✗ Chunked prefill
- ✗ Sliding window (--disable-sliding-window)
- ✗ CPU offload
- ✗ KV quantization (--kv-cache-dtype auto)

### Customizing Configuration

You can override settings by setting environment variables before running `startup.sh`:

```bash
# Use a different model
export MODEL=meta-llama/Llama-3.1-8B-Instruct
./startup.sh

# Use different GPUs
export PREFILL_GPU=2
export DECODE_GPU=3
./startup.sh

# Use different ports
export PROXY_HTTP_PORT=8080
export PREFILL_PORT=8081
export DECODE_PORT=8082
./startup.sh
```

## Log Files

The scripts generate log files for debugging:
- `prefill.log` - Prefill server output
- `decode.log` - Decode server output  
- `proxy.log` - Proxy server output

To monitor in real-time:
```bash
tail -f prefill.log decode.log proxy.log
```

## Troubleshooting

### Servers Won't Start

1. Check if ports are already in use:
   ```bash
   netstat -tuln | grep -E ":(10005|20011|20012|21011|22011|30005)"
   ```

2. Run cleanup and try again:
   ```bash
   ./cleanup.sh
   ./startup.sh
   ```

3. Check log files for errors:
   ```bash
   tail -50 prefill.log
   tail -50 decode.log
   tail -50 proxy.log
   ```

### GPU Memory Issues

If you see "Free memory on device is less than desired GPU memory utilization" errors:

1. Lower GPU memory utilization in `startup.sh`:
   - Change `--gpu-memory-utilization 0.85` to `0.7` or lower for prefill
   - Change `--gpu-memory-utilization 0.7` to `0.6` or lower for decode

2. Check GPU memory usage:
   ```bash
   nvidia-smi
   ```

### Connection Refused

If `curl` returns connection refused:

1. Verify servers are running:
   ```bash
   ps aux | grep -E "(vllm|disagg_proxy)" | grep -v grep
   ```

2. Check if ports are listening:
   ```bash
   netstat -tuln | grep 10005
   ```

3. Wait longer - servers may still be initializing (check logs)

## Architecture

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │ HTTP
       ▼
┌─────────────┐
│    Proxy    │ (Port 10005 HTTP, 30005 ZMQ)
└──────┬──────┘
       │ P2P NCCL
       ▼
┌─────────────┐      KV Transfer      ┌─────────────┐
│   Prefill   │ ◄────────────────────► │   Decode    │
│   (GPU 0)   │   (Port 21011-22011)   │   (GPU 1)   │
│ Port 20011  │                        │ Port 20012  │
└─────────────┘                        └─────────────┘
```

## Files

- `startup.sh` - Launch all servers and wait until ready
- `cleanup.sh` - Stop all servers and clean up ports
- `disagg_example_p2p_nccl_1p1d.sh` - Original launch script (alternative)
- `disagg_proxy_p2p_nccl_xpyd.py` - Proxy server implementation


 http://localhost:10005