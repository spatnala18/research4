# Using vLLM serve + bench for mixed request loads

This guide shows how to hammer a running vLLM OpenAI-compatible server with:
- A continuous stream of small requests (homogeneous output length)
- A few long-output requests interleaved at low rate ("stragglers")

It covers both the newer CLI (vLLM ≥ 0.6, `vllm serve` / `vllm bench`) and the legacy benchmark script (`benchmark_serving.py`).

> Assumptions
> - You already have vLLM installed and a server you can reach (OpenAI-compatible endpoints).
> - Replace model/URL/ports as needed for your setup.

---

## Option A: New CLI (preferred if available)

1) Start the server (OpenAI-compatible):

```bash
vllm serve --model ${VLLM_MODEL:-facebook/opt-125m} --host 0.0.0.0 --port ${VLLM_PORT:-8000}
```

2) Run a continuous stream of small requests in one terminal:

```bash
# Small, homogeneous outputs: e.g., ~96 tokens, 40 RPS for 60s
vllm bench serve \
  --host ${VLLM_HOST:-localhost} \
  --port ${VLLM_PORT:-8000} \
  --model ${VLLM_MODEL:-facebook/opt-125m} \
  --rps 40 \
  --duration 60 \
  --input-tokens 64 \
  --output-tokens 96 \
  --tokenizer ${VLLM_MODEL:-facebook/opt-125m}
```

3) In a second terminal, inject rare long-output requests at low rate:

```bash
# Stragglers: very long outputs (e.g., 8000 tokens) at 0.05 RPS for 60s (~3 req)
# --ignore-eos helps push long generations when prompts don't contain EOS.
vllm bench serve \
  --host ${VLLM_HOST:-localhost} \
  --port ${VLLM_PORT:-8000} \
  --model ${VLLM_MODEL:-facebook/opt-125m} \
  --rps 0.05 \
  --duration 60 \
  --input-tokens 32 \
  --output-tokens 8000 \
  --ignore-eos \
  --tokenizer ${VLLM_MODEL:-facebook/opt-125m}
```

Notes
- You can run both benches in parallel; vLLM will co-batch and schedule them.
- Tune `--rps`, `--duration`, and token lengths to match your experiment.
- If `vllm bench serve` is not available in your version, use Option B.

---

## Option B: Legacy benchmark script (works across many versions)

If you don't have the `vllm` CLI subcommands, use the long-standing benchmark script.

1) Start the server (OpenAI-compatible):

```bash
python -m vllm.entrypoints.openai.api_server \
  --model ${VLLM_MODEL:-facebook/opt-125m} \
  --host 0.0.0.0 \
  --port ${VLLM_PORT:-8000}
```

2) Small continuous load in one terminal:

```bash
# Random synthetic prompts at 40 RPS, 60s: num-prompts = RPS * duration
python -m vllm.benchmarks.benchmark_serving \
  --url ${VLLM_URL:-http://localhost:${VLLM_PORT:-8000}} \
  --tokenizer ${VLLM_MODEL:-facebook/opt-125m} \
  --dataset random \
  --num-prompts 2400 \
  --request-rate 40 \
  --prompt-length 64 \
  --response-length 96 \
  --random-seed 0
```

3) Rare long-output requests in a second terminal:

```bash
# Very low RPS and huge response length (simulate stragglers)
python -m vllm.benchmarks.benchmark_serving \
  --url ${VLLM_URL:-http://localhost:${VLLM_PORT:-8000}} \
  --tokenizer ${VLLM_MODEL:-facebook/opt-125m} \
  --dataset random \
  --num-prompts 3 \
  --request-rate 0.05 \
  --prompt-length 32 \
  --response-length 8000 \
  --ignore-eos \
  --random-seed 1
```

Notes
- `--dataset random` generates synthetic prompts; you can also point to a JSONL dataset.
- `--group-by-length` can improve throughput with homogeneous lengths; add it to the small-load command if desired.
- `--ignore-eos` encourages long generations until `--response-length`.

---

## Tips for shaping the mix

- Control the ratio by adjusting the two RPS values and durations. For a duration T seconds:
  - Number of small requests ≈ RPS_small × T
  - Number of long requests ≈ RPS_long × T
- Keep input lengths modest for long-output requests to maximize decoding load.
- If your model has a context window limit, set `--output-tokens` accordingly.

## Verifying and collecting stats

- The benchmark tool prints latency stats (p50/p90/p99) and token usage.
- To log results to a file, look for `--save-stats` or similar options in your vLLM version.
- You can run both benches with different `--random-seed` values to vary prompts.

## Mapping to this repo

- This approach mirrors `workload_generator.py` and `workload_runner.py`, but offloads scheduling and micro-batching to vLLM's built-in tools.
- If you need per-request control beyond what the bench exposes, continue using `workload_runner.py` or extend it; otherwise, bench is simpler and scales easily.

---

## One-command runner script

For convenience, a script is provided to run both loads concurrently with easy flags and auto-detection of the available bench mode:

File: `scripts/mixed_vllm_load.sh`

Make it executable once:

```bash
chmod +x scripts/mixed_vllm_load.sh
```

Example run (auto-detects CLI vs legacy):

```bash
scripts/mixed_vllm_load.sh \
  --host localhost \
  --port 8000 \
  --model ${VLLM_MODEL:-facebook/opt-125m} \
  --tokenizer ${VLLM_MODEL:-facebook/opt-125m} \
  --duration 60 \
  --rps-small 40 --in-small 64 --out-small 96 \
  --rps-long 0.05 --in-long 32 --out-long 8000 --ignore-eos
```

Logs will be written to `logs/` with timestamps. Press Ctrl-C to stop both loads; the script will cleanly terminate both clients.

Force a specific mode:

```bash
# Force modern CLI
scripts/mixed_vllm_load.sh --mode cli --host localhost --port 8000 --duration 60

# Force legacy benchmark
scripts/mixed_vllm_load.sh --mode legacy --url http://localhost:8000 --duration 60
```

Additional flags can be appended per stream via `--extra-small "..."` and `--extra-long "..."`.

---

## Troubleshooting

- If `vllm bench serve` is not found, you're likely on an older vLLM. Use Option B.
- If you see rate limiting from the client side, check for parameters like connector limits or concurrency in your version of the tool.
- For very large `--output-tokens` values, ensure your model supports the combined input+output token budget.
