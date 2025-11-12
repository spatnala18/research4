#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

DEFAULT_URL = os.environ.get("VLLM_PROXY_URL", "http://localhost:10005")
DEFAULT_MODEL = os.environ.get("VLLM_MODEL", "facebook/opt-125m")

# Map workload fields -> OpenAI completions
# - max_new_tokens -> max_tokens
# - min_new_tokens not directly supported by OpenAI API; ignored
# - temperature -> temperature

"""Client-side concurrency limiting removed to allow pure vLLM scheduling.

Previously a RateLimiter enforced a max number of in-flight requests. This has
been removed per request so all tasks are fired immediately and vLLM handles
queuing/micro-batching.
"""

async def post_completion(session: aiohttp.ClientSession, url: str, payload: Dict[str, Any], request_id: str, timeout: Optional[int]) -> Tuple[str, float, Optional[Dict[str, Any]], Optional[str]]:
    """Send one completion request and measure latency.

    Returns: (request_id, latency_seconds, json_response, error_str)
    """
    start = time.perf_counter()
    try:
        headers = {"Content-Type": "application/json"}
        if timeout is not None:
            to = aiohttp.ClientTimeout(total=timeout)
        else:
            to = aiohttp.ClientTimeout(total=None)
        async with session.post(f"{url}/v1/completions", headers=headers, json=payload, timeout=to) as resp:
            text = await resp.text()
            latency = time.perf_counter() - start
            if resp.status != 200:
                return request_id, latency, None, f"HTTP {resp.status}: {text[:500]}"
            try:
                data = json.loads(text)
            except Exception as e:
                return request_id, latency, None, f"JSON parse error: {e}: {text[:200]}"
            return request_id, latency, data, None
    except Exception as e:
        latency = time.perf_counter() - start
        return request_id, latency, None, f"Exception: {e}"


def load_workload(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def normalize_schedule(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize timestamps to start at 0 seconds offset.
    Keeps original order and adds a 'delay' field relative to the earliest timestamp.
    """
    if not items:
        return []
    t0 = min(x.get("timestamp", 0) for x in items)
    out = []
    for x in items:
        y = dict(x)
        y["delay"] = max(0.0, float(y.get("timestamp", t0)) - float(t0))
        out.append(y)
    # Keep input order; do not sort to respect original sequence unless needed
    return out


def build_payload(item: Dict[str, Any], model: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": item["prompt"],
        "max_tokens": int(item.get("max_new_tokens", 128)),
        "temperature": float(item.get("temperature", 0.0)),
    }
    # You could optionally pass top_p, top_k if present in workload
    for k in ("top_p", "top_k", "stop"):
        if k in item:
            payload[k] = item[k]
    return payload

def _extract_text(data: Optional[Dict[str, Any]]) -> Optional[str]:
    try:
        if not data:
            return None
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            # /v1/completions format
            if isinstance(choices[0], dict) and "text" in choices[0]:
                return choices[0].get("text")
            # /v1/chat/completions (not used here, but just in case)
            if isinstance(choices[0], dict) and "message" in choices[0]:
                msg = choices[0]["message"]
                if isinstance(msg, dict):
                    return msg.get("content")
        return None
    except Exception:
        return None


def _maybe_truncate(s: Optional[str], limit: int) -> Optional[str]:
    if s is None or limit is None or limit <= 0:
        return s
    return s if len(s) <= limit else s[: limit] + "…"


async def run_initial_batch(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    items: List[Dict[str, Any]],
    per_request_timeout: Optional[int],
    print_each: bool = False,
    print_truncate: int = 400,
    jsonl_fp=None,
    start_ref: Optional[float] = None,
) -> List[Tuple[str, float, Optional[Dict[str, Any]], Optional[str]]]:
    """Fire the initial batch immediately. Records submit/completion timestamps relative to start_ref."""
    if start_ref is None:
        start_ref = time.perf_counter()
    async def send_one(it: Dict[str, Any]):
        rid = it.get("request_id", f"req_{int(time.time()*1000)}")
        payload = build_payload(it, model)
        req_prompt = payload.get("prompt")
        planned_ts = float(it.get("timestamp", 0.0))  # original absolute timestamp from workload
        submit_ts = time.perf_counter() - start_ref
        res = await post_completion(session, url, payload, rid, per_request_timeout)
        # res: (rid, latency, data, err)
        if print_each:
            _, latency, data, err = res
            text = _extract_text(data)
            completion_ts = submit_ts + latency
            o = {
                "request_id": rid,
                "latency_s": round(latency, 3),
                "prompt": req_prompt,
                "response_text": text,
                "error": err,
                "request_type": it.get("request_type"),
                "max_new_tokens": it.get("max_new_tokens"),
                "planned_timestamp": planned_ts,
                "submit_offset_s": round(submit_ts, 6),
                "completion_offset_s": round(completion_ts, 6),
            }
            # Log to stdout (truncated for readability)
            tp = _maybe_truncate(req_prompt, print_truncate)
            tt = _maybe_truncate(text, print_truncate)
            print(f"[initial] id={rid} lat={o['latency_s']}s\n  prompt: {tp}\n  response: {tt}\n  error: {err}\n")
            # Optional JSONL sink
            if jsonl_fp is not None:
                try:
                    jsonl_fp.write(json.dumps(o) + "\n")
                except Exception:
                    pass
        return res

    tasks = [asyncio.create_task(send_one(it)) for it in items]
    # Stream as they complete to avoid buffering huge results
    results: List[Tuple[str, float, Optional[Dict[str, Any]], Optional[str]]] = []
    for fut in asyncio.as_completed(tasks):
        results.append(await fut)
    return results

async def run_continuous(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    items: List[Dict[str, Any]],
    start_time: float,
    per_request_timeout: Optional[int],
    print_each: bool = False,
    print_truncate: int = 400,
    jsonl_fp=None,
) -> List[Tuple[str, float, Optional[Dict[str, Any]], Optional[str]]]:
    results: List[Tuple[str, float, Optional[Dict[str, Any]], Optional[str]]] = []

    async def schedule_one(it: Dict[str, Any]):
        delay = float(it.get("delay", 0.0))
        planned_ts = float(it.get("timestamp", 0.0))
        # Sleep until relative scheduled time since start
        await asyncio.sleep(max(0.0, start_time + delay - time.perf_counter()))
        rid = it.get("request_id", f"req_{int(time.time()*1000)}")
        payload = build_payload(it, model)
        req_prompt = payload.get("prompt")
        submit_ts = time.perf_counter() - start_time
        res = await post_completion(session, url, payload, rid, per_request_timeout)
        results.append(res)
        if print_each:
            _, latency, data, err = res
            text = _extract_text(data)
            completion_ts = submit_ts + latency
            o = {
                "request_id": rid,
                "latency_s": round(latency, 3),
                "prompt": req_prompt,
                "response_text": text,
                "error": err,
                "request_type": it.get("request_type"),
                "max_new_tokens": it.get("max_new_tokens"),
                "planned_timestamp": planned_ts,
                "planned_delay_s": round(delay, 6),
                "submit_offset_s": round(submit_ts, 6),
                "completion_offset_s": round(completion_ts, 6),
            }
            tp = _maybe_truncate(req_prompt, print_truncate)
            tt = _maybe_truncate(text, print_truncate)
            print(f"[cont] id={rid} lat={o['latency_s']}s\n  prompt: {tp}\n  response: {tt}\n  error: {err}\n")
            if jsonl_fp is not None:
                try:
                    jsonl_fp.write(json.dumps(o) + "\n")
                except Exception:
                    pass

    tasks = [asyncio.create_task(schedule_one(it)) for it in items]
    await asyncio.gather(*tasks)
    return results


def summarize(results: List[Tuple[str, float, Optional[Dict[str, Any]], Optional[str]]]) -> Dict[str, Any]:
    total = len(results)
    success = sum(1 for r in results if r[2] is not None and r[3] is None)
    failures = total - success
    latencies = [r[1] for r in results]
    p50 = sorted(latencies)[int(0.5 * (len(latencies)-1))] if latencies else 0.0
    p90 = sorted(latencies)[int(0.9 * (len(latencies)-1))] if latencies else 0.0
    p99 = sorted(latencies)[int(0.99 * (len(latencies)-1))] if latencies else 0.0

    # Token usage (if available)
    used_prompt = 0
    used_completion = 0
    used_total = 0
    for _, _, data, _ in results:
        if data and isinstance(data, dict):
            usage = data.get("usage") or {}
            used_prompt += int(usage.get("prompt_tokens", 0) or 0)
            used_completion += int(usage.get("completion_tokens", 0) or 0)
            used_total += int(usage.get("total_tokens", 0) or 0)

    return {
        "total": total,
        "success": success,
        "failures": failures,
        "p50_latency_s": round(p50, 3),
        "p90_latency_s": round(p90, 3),
        "p99_latency_s": round(p99, 3),
        "tokens_prompt": used_prompt,
        "tokens_completion": used_completion,
        "tokens_total": used_total,
    }

async def main_async(args):
    workload = load_workload(args.file)
    initial: List[Dict[str, Any]] = workload.get("initial_batch", [])
    continuous: List[Dict[str, Any]] = workload.get("continuous_requests", [])

    # Normalize schedule for continuous (relative delays)
    initial_norm = normalize_schedule(initial)
    cont_norm = normalize_schedule(continuous)

    # Optional limiting
    if args.max_requests is not None:
        initial_norm = initial_norm[: max(0, min(len(initial_norm), args.max_requests))]
        cont_norm = []

    connector = aiohttp.TCPConnector(limit=args.http_conn_limit)
    async with aiohttp.ClientSession(connector=connector) as session:

        results_all = []
        jsonl_fp = None
        if args.output_jsonl:
            jsonl_fp = open(args.output_jsonl, "a", encoding="utf-8")
        if initial_norm and not args.continuous_only:
            print(f"Submitting initial_batch: {len(initial_norm)} requests (unbounded client concurrency)")
            res_init = await run_initial_batch(
                session, args.url, args.model, initial_norm,
                args.per_request_timeout, print_each=args.print_each, print_truncate=args.print_truncate, jsonl_fp=jsonl_fp
            )
            results_all.extend(res_init)
            summary_init = summarize(res_init)
            print("Initial batch summary:", json.dumps(summary_init, indent=2))

        if cont_norm and not args.initial_only:
            print(f"Submitting continuous_requests: {len(cont_norm)} requests (unbounded client concurrency)")
            start = time.perf_counter()
            res_cont = await run_continuous(
                session, args.url, args.model, cont_norm, start,
                args.per_request_timeout, print_each=args.print_each, print_truncate=args.print_truncate, jsonl_fp=jsonl_fp
            )
            results_all.extend(res_cont)
            summary_cont = summarize(res_cont)
            print("Continuous summary:", json.dumps(summary_cont, indent=2))

        print("\nOverall summary:")
        print(json.dumps(summarize(results_all), indent=2))
        if jsonl_fp is not None:
            try:
                jsonl_fp.flush()
                jsonl_fp.close()
            except Exception:
                pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Submit workload JSON to vLLM proxy /v1/completions")
    p.add_argument("--file", default="experiment_workload.json", help="Path to workload JSON")
    p.add_argument("--url", default=DEFAULT_URL, help="Proxy base URL, e.g., http://localhost:10005")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model name to use")
    # --concurrency retained for backward compatibility but ignored.
    p.add_argument("--concurrency", type=int, default=16, help="(IGNORED) Previously max in-flight requests; now unbounded submission")
    p.add_argument("--http-conn-limit", type=int, default=64, help="aiohttp TCP connector limit")
    p.add_argument("--initial-only", action="store_true", help="Only submit initial_batch")
    p.add_argument("--continuous-only", action="store_true", help="Only submit continuous_requests")
    p.add_argument("--max-requests", type=int, help="Limit number of initial requests (disables continuous)")
    p.add_argument("--per-request-timeout", type=int, default=600, help="Timeout per request (seconds)")
    p.add_argument("--print-each", action="store_true", help="Print prompt and response for each request")
    p.add_argument("--print-truncate", type=int, default=400, help="Max characters to show for prompt/response (<=0 to disable)")
    p.add_argument("--output-jsonl", help="Optional path to write per-request results as JSONL")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130
    return 0

if __name__ == "__main__":
    sys.exit(main())
