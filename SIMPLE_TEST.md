# Simple PD Disaggregation Test Setup

This directory contains minimal scripts to test the basic PD disaggregation setup.

## Quick Start

### 1. Start vLLM Instances

```bash
# Start all 3 instances (prefill + 2 decode workers)
bash scripts/start_vllm_simple.sh
```

This will start:
- **Prefill** on GPU 0 (port 8000)
- **Decode-A** on GPU 1 (port 8001) - short outputs (max 512 tokens)
- **Decode-B** on GPU 2 (port 8002) - long outputs (max 2048 tokens)

### 2. Test the Setup

In a new terminal:

```bash
# Run the test script
python test_simple.py
```

This will:
- Check health of all instances
- Test completions on each instance
- Compare latency between short and long outputs
- Verify the setup is working

### 3. Stop Instances

```bash
# Kill all vLLM processes
pkill -f 'vllm.entrypoints'
```

## Logs

Monitor instance logs:

```bash
# Prefill logs
tail -f logs/prefill.log

# Decode-A logs
tail -f logs/decode_a.log

# Decode-B logs
tail -f logs/decode_b.log
```

## Expected Output

When running `test_simple.py`, you should see:

```
✓ Prefill (GPU 0) is healthy
✓ Decode-A (GPU 1) is healthy
✓ Decode-B (GPU 2) is healthy

✓ All instances are running and responding
✓ Completions are working on all instances
✓ Decode-B is ~10x slower (as expected for longer outputs)

✓ Setup is working correctly!
```

## Troubleshooting

### Instance not starting

Check logs for errors:
```bash
tail -n 50 logs/prefill.log
```

Common issues:
- GPU not available: Check `nvidia-smi`
- Port already in use: Kill existing processes
- Out of memory: Reduce `--gpu-memory-utilization`

### Health check failing

Wait longer for instances to start (may take 30-60s for large models).

### Connection refused

Ensure instances are running:
```bash
ps aux | grep vllm
```

## Next Steps

Once this basic setup works:
1. Implement alternating request routing
2. Add metrics collection
3. Implement risk-score based straggler detection
4. Add KV cache migration logic
