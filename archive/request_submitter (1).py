#!/usr/bin/env python3
"""
Request Submitter for PD-Disaggregated Experiment

Submits requests to the system:
1. Prefill: Process prompt, generate KV cache
2. Decode-A: Generate tokens (normal)
3. Decode-B: Generate tokens (rescue, if migrated)

Modes:
- simulation: Mock inference with asyncio.sleep() for timing estimates
- baseline: Real vLLM inference on single GPU (no disaggregation)
- disaggregated: Real vLLM with prefill/decode separation (future)
"""

import time
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from workload_generator import Request, WorkloadGenerator, print_workload_summary
import pd_disaggregated_config as config

# Try to import vLLM client (only needed for baseline/disaggregated modes)
try:
    from vllm_client import VLLMClient, CompletionResult
    VLLM_CLIENT_AVAILABLE = True
except ImportError:
    VLLM_CLIENT_AVAILABLE = False
    print("WARNING: vllm_client not available. Only simulation mode will work.")


@dataclass
class RequestResult:
    """Results from a completed request"""
    request_id: str
    request_type: str
    submitted_time: float
    prefill_start: float
    prefill_end: float
    decode_start: float
    decode_end: float
    completion_time: float
    tokens_generated: int
    prefill_latency: float
    decode_latency: float
    total_latency: float
    decoded_on: str  # "decode_a" or "decode_b"
    migrated: bool = False
    migration_time: float = 0.0
    # Per-token metrics for TBT analysis
    per_token_latencies: List[float] = field(default_factory=list)  # Time per token (ms)
    max_past_lengths: List[int] = field(default_factory=list)  # KV cache size at each step
    # Migration metrics
    kv_cache_bytes_migrated: int = 0  # Bytes transferred during migration
    migration_wall_time: float = 0.0  # Wall time for migration (ms)


class RequestSubmitter:
    """Submits and tracks requests through the PD-disaggregated system"""
    
    def __init__(
        self,
        mode: str = "simulation",
        server_url: Optional[str] = None,
        model: Optional[str] = None
    ):
        """
        Initialize request submitter
        
        Args:
            mode: Execution mode
                - "simulation": Mock inference with asyncio.sleep()
                - "baseline": Real vLLM on single GPU (no disaggregation)
                - "disaggregated": Real vLLM with prefill/decode separation (future)
            server_url: vLLM server URL (for baseline/disaggregated modes)
            model: Model name (for baseline/disaggregated modes)
        """
        self.mode = mode
        self.results: List[RequestResult] = []
        self.active_requests: Dict[str, Request] = {}
        
        # vLLM client (for baseline/disaggregated modes)
        self.vllm_client: Optional[VLLMClient] = None
        self.model = model
        
        if mode == "simulation":
            # Simulation mode - no real vLLM
            self.dry_run = True
        elif mode == "baseline":
            # Baseline mode - single vLLM server
            if not VLLM_CLIENT_AVAILABLE:
                raise ImportError("vllm_client required for baseline mode. Check imports.")
            
            self.dry_run = False
            server_url = server_url or config.BASELINE_SERVER_URL
            
            print(f"Initializing vLLM client for baseline mode...")
            print(f"  Server: {server_url}")
            print(f"  Model: {model or 'default'}")
            
            self.vllm_client = VLLMClient(
                base_url=server_url,
                timeout=config.VLLM_CLIENT_TIMEOUT,
                max_retries=config.VLLM_CLIENT_MAX_RETRIES,
                retry_delay=config.VLLM_CLIENT_RETRY_DELAY
            )
        elif mode == "disaggregated":
            raise NotImplementedError("Disaggregated mode not yet implemented")
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'simulation', 'baseline', or 'disaggregated'")
        
        # Performance estimates (for simulation)
        self.prefill_time_per_token = 0.001  # ~1ms per prompt token
        self.decode_time_per_token = 0.010   # ~10ms per output token (HBM-bound)
        self.avg_prompt_length = 20          # tokens
        
        # Track system state for metrics
        self.straggler_migration_time = None  # When straggler was migrated
        self.decode_a_requests_before_migration: List[RequestResult] = []
        self.decode_a_requests_after_migration: List[RequestResult] = []
        
        # KV cache size estimation (for migration bytes)
        # Llama-3 34B: ~60 layers, hidden_dim ~8192, num_heads ~64
        # KV cache per token ≈ 2 * layers * hidden_dim * 2 bytes (bf16)
        # ≈ 2 * 60 * 8192 * 2 = ~2 MB per token (rough estimate)
        self.kv_bytes_per_token = 2_000_000  # 2 MB per token
        
    def estimate_timing(self, request: Request) -> Dict[str, float]:
        """Estimate timing for simulation"""
        prompt_tokens = self.avg_prompt_length
        output_tokens = request.max_new_tokens
        
        prefill_time = prompt_tokens * self.prefill_time_per_token
        decode_time = output_tokens * self.decode_time_per_token
        
        return {
            'prefill_time': prefill_time,
            'decode_time': decode_time,
            'total_time': prefill_time + decode_time
        }
    
    async def submit_to_prefill(self, request: Request) -> Dict[str, Any]:
        """
        Submit request to Prefill process
        
        In real implementation:
        - Send prompt to Prefill process (GPU-C)
        - Prefill generates KV cache
        - Returns KV cache reference
        """
        print(f"  [Prefill] Processing {request.request_id} ({request.request_type})")
        
        prefill_start = time.time()
        
        if self.dry_run:
            # Simulate prefill
            timing = self.estimate_timing(request)
            await asyncio.sleep(timing['prefill_time'])
        else:
            # TODO: Actual call to Prefill process
            # - Send prompt via IPC
            # - Receive KV cache reference
            pass
        
        prefill_end = time.time()
        prefill_latency = prefill_end - prefill_start
        
        print(f"    ✓ Prefill complete: {prefill_latency*1000:.2f}ms")
        
        return {
            'kv_cache_ref': f"kv_{request.request_id}",
            'prefill_start': prefill_start,
            'prefill_end': prefill_end,
            'prefill_latency': prefill_latency
        }
    
    async def submit_to_decode_a(self, request: Request, kv_cache_ref: str) -> Dict[str, Any]:
        """
        Submit request to Decode-A process (normal decode)
        
        In real implementation:
        - Send KV cache reference to Decode-A (GPU-A)
        - Decode-A generates tokens using continuous batching
        - May detect straggler and trigger migration
        """
        print(f"  [Decode-A] Generating tokens for {request.request_id}")
        
        decode_start = time.time()
        migrated = False
        migration_time = 0.0
        kv_bytes_migrated = 0
        per_token_latencies = []
        max_past_lengths = []
        
        if self.dry_run:
            # Simulate decode
            timing = self.estimate_timing(request)
            
            # Simulate potential migration for stragglers
            if request.request_type == "straggler":
                # Simulate token-by-token generation with per-step metrics
                tokens_before_migration = int(request.max_new_tokens * 0.2)  # 20% through
                
                # Generate tokens before migration
                for token_idx in range(tokens_before_migration):
                    token_start = time.time()
                    
                    # Simulate decode step (gets slower with more past tokens)
                    past_length = self.avg_prompt_length + token_idx
                    max_past_lengths.append(past_length)
                    
                    # Time increases with past length (HBM-bound)
                    step_time = self.decode_time_per_token * (1.0 + token_idx * 0.001)
                    await asyncio.sleep(step_time)
                    
                    token_latency = (time.time() - token_start) * 1000  # ms
                    per_token_latencies.append(token_latency)
                
                print(f"    ⚠️  Straggler detected! Migrating to Decode-B...")
                migration_start = time.time()
                
                # Calculate KV cache size for migration
                tokens_generated = tokens_before_migration
                kv_cache_size_tokens = self.avg_prompt_length + tokens_generated
                kv_bytes_migrated = kv_cache_size_tokens * self.kv_bytes_per_token
                
                # Simulate migration (KV transfer) - depends on size
                # Assume ~10 GB/s transfer rate (PCIe or slower)
                migration_overhead_base = 0.005  # 5ms base overhead
                migration_transfer_time = (kv_bytes_migrated / 1e9) / 10  # seconds
                await asyncio.sleep(migration_overhead_base + migration_transfer_time)
                
                migration_time = time.time() - migration_start
                migrated = True
                
                # Record migration time
                if self.straggler_migration_time is None:
                    self.straggler_migration_time = time.time()
                
                # Continue on Decode-B
                result = await self.submit_to_decode_b(
                    request, kv_cache_ref, 
                    tokens_already_generated=tokens_before_migration,
                    per_token_latencies=per_token_latencies,
                    max_past_lengths=max_past_lengths
                )
                result['migrated'] = True
                result['migration_time'] = migration_time
                result['kv_bytes_migrated'] = kv_bytes_migrated
                result['migration_wall_time'] = migration_time * 1000  # ms
                return result
            else:
                # Normal small request - complete on Decode-A
                # Simulate token-by-token generation
                for token_idx in range(request.max_new_tokens):
                    token_start = time.time()
                    
                    past_length = self.avg_prompt_length + token_idx
                    max_past_lengths.append(past_length)
                    
                    # If straggler is still on Decode-A, requests are slower (HOL blocking)
                    if self.straggler_migration_time is None:
                        # Straggler still blocking - higher latency
                        step_time = self.decode_time_per_token * 1.5  # 50% slower
                    else:
                        # Straggler migrated - normal speed
                        step_time = self.decode_time_per_token
                    
                    await asyncio.sleep(step_time)
                    
                    token_latency = (time.time() - token_start) * 1000  # ms
                    per_token_latencies.append(token_latency)
        else:
            # ============================================================================
            # BASELINE MODE: Real vLLM inference
            # ============================================================================
            # For baseline, we use a single vLLM server (no migration)
            # All requests complete on Decode-A (actually just "the vLLM server")
            
            # Create a simple prompt for the request
            # In a real scenario, you'd use the actual input data
            prompt = f"Generate a response for request {request.request_id}: "
            
            # Call vLLM client
            completion_result = await self.vllm_client.complete(
                request_id=request.request_id,
                prompt=prompt,
                max_tokens=request.max_new_tokens,
                temperature=config.DEFAULT_TEMPERATURE,
                top_p=config.DEFAULT_TOP_P,
                model=self.model,
                stream=True  # Enable streaming for per-token metrics
            )
            
            if not completion_result.success:
                print(f"    ✗ Decode failed: {completion_result.error}")
                # Return error result
                decode_end = time.time()
                return {
                    'decode_start': decode_start,
                    'decode_end': decode_end,
                    'decode_latency': decode_end - decode_start,
                    'tokens_generated': 0,
                    'decoded_on': 'decode_a',
                    'migrated': False,
                    'migration_time': 0.0,
                    'kv_bytes_migrated': 0,
                    'migration_wall_time': 0.0,
                    'per_token_latencies': [],
                    'max_past_lengths': []
                }
            
            # Extract metrics from completion result
            per_token_latencies = [m.latency_ms for m in completion_result.token_metrics]
            
            # Estimate max_past_lengths (prompt + tokens generated so far)
            prompt_tokens = completion_result.prompt_tokens
            max_past_lengths = [prompt_tokens + i for i in range(len(per_token_latencies))]
        
        decode_end = time.time()
        decode_latency = decode_end - decode_start
        
        print(f"    ✓ Decode complete: {decode_latency*1000:.2f}ms ({request.max_new_tokens} tokens)")
        
        return {
            'decode_start': decode_start,
            'decode_end': decode_end,
            'decode_latency': decode_latency,
            'tokens_generated': request.max_new_tokens,
            'decoded_on': 'decode_a',
            'migrated': migrated,
            'migration_time': migration_time,
            'kv_bytes_migrated': kv_bytes_migrated,
            'migration_wall_time': migration_time * 1000,  # ms
            'per_token_latencies': per_token_latencies,
            'max_past_lengths': max_past_lengths
        }
    
    async def submit_to_decode_b(self, request: Request, kv_cache_ref: str, 
                                  tokens_already_generated: int = 0,
                                  per_token_latencies: List[float] = None,
                                  max_past_lengths: List[int] = None) -> Dict[str, Any]:
        """
        Submit request to Decode-B process (rescue decode)
        
        Used for migrated stragglers
        """
        if per_token_latencies is None:
            per_token_latencies = []
        if max_past_lengths is None:
            max_past_lengths = []
            
        remaining_tokens = request.max_new_tokens - tokens_already_generated
        print(f"  [Decode-B] Continuing generation for {request.request_id}")
        print(f"    Remaining tokens: {remaining_tokens}")
        
        decode_start = time.time()
        
        if self.dry_run:
            # Simulate remaining decode on Decode-B with per-token metrics
            for token_idx in range(remaining_tokens):
                token_start = time.time()
                
                past_length = self.avg_prompt_length + tokens_already_generated + token_idx
                max_past_lengths.append(past_length)
                
                # On Decode-B, speed should be more consistent (no contention)
                step_time = self.decode_time_per_token
                await asyncio.sleep(step_time)
                
                token_latency = (time.time() - token_start) * 1000  # ms
                per_token_latencies.append(token_latency)
        else:
            # TODO: Actual call to Decode-B process
            pass
        
        decode_end = time.time()
        decode_latency = decode_end - decode_start
        
        print(f"    ✓ Decode-B complete: {decode_latency*1000:.2f}ms")
        
        return {
            'decode_start': decode_start,
            'decode_end': decode_end,
            'decode_latency': decode_latency,
            'tokens_generated': request.max_new_tokens,
            'decoded_on': 'decode_b',
            'migrated': False,  # Already migrated
            'migration_time': 0.0,
            'kv_bytes_migrated': 0,
            'migration_wall_time': 0.0,
            'per_token_latencies': per_token_latencies,
            'max_past_lengths': max_past_lengths
        }
    
    async def submit_request(self, request: Request) -> RequestResult:
        """
        Submit a single request through the full pipeline:
        Prefill -> Decode-A (-> possibly Decode-B)
        """
        submitted_time = time.time()
        
        print(f"\n📤 Submitting {request.request_id} ({request.request_type}, {request.max_new_tokens} tokens)")
        
        # Step 1: Prefill
        prefill_result = await self.submit_to_prefill(request)
        
        # Step 2: Decode (A or B)
        decode_result = await self.submit_to_decode_a(request, prefill_result['kv_cache_ref'])
        
        completion_time = time.time()
        total_latency = completion_time - submitted_time
        
        result = RequestResult(
            request_id=request.request_id,
            request_type=request.request_type,
            submitted_time=submitted_time,
            prefill_start=prefill_result['prefill_start'],
            prefill_end=prefill_result['prefill_end'],
            decode_start=decode_result['decode_start'],
            decode_end=decode_result['decode_end'],
            completion_time=completion_time,
            tokens_generated=decode_result['tokens_generated'],
            prefill_latency=prefill_result['prefill_latency'],
            decode_latency=decode_result['decode_latency'],
            total_latency=total_latency,
            decoded_on=decode_result['decoded_on'],
            migrated=decode_result['migrated'],
            migration_time=decode_result['migration_time'],
            per_token_latencies=decode_result.get('per_token_latencies', []),
            max_past_lengths=decode_result.get('max_past_lengths', []),
            kv_cache_bytes_migrated=decode_result.get('kv_bytes_migrated', 0),
            migration_wall_time=decode_result.get('migration_wall_time', 0.0)
        )
        
        self.results.append(result)
        
        # Track requests before/after migration for comparison
        if request.request_type == "small" and result.decoded_on == "decode_a":
            if self.straggler_migration_time is None:
                self.decode_a_requests_before_migration.append(result)
            else:
                self.decode_a_requests_after_migration.append(result)
        
        print(f"  ✅ Complete: {total_latency*1000:.2f}ms total")
        return result
    
    async def submit_batch(self, requests: List[Request], delay_between: float = 0.0):
        """
        Submit a batch of requests
        
        Args:
            requests: List of requests to submit
            delay_between: Delay between submissions (for continuous arrival)
        """
        tasks = []
        
        for i, request in enumerate(requests):
            if delay_between > 0 and i > 0:
                await asyncio.sleep(delay_between)
            
            # Submit request (non-blocking)
            task = asyncio.create_task(self.submit_request(request))
            tasks.append(task)
        
        # Wait for all to complete
        await asyncio.gather(*tasks)
    
    async def run_workload(self, workload: Dict[str, Any]):
        """
        Run the full experiment workload
        
        1. Submit initial batch (N smalls + 1 straggler) together
        2. Submit continuous smalls with steady arrival
        """
        print("\n" + "=" * 80)
        print("Starting Experiment Workload Execution")
        print("=" * 80)
        
        initial_batch = workload['initial_batch']
        continuous_requests = workload['continuous_requests']
        meta = workload['metadata']
        
        # Phase 1: Initial batch (co-batched)
        print("\n🚀 Phase 1: Submitting initial batch (co-batched)")
        print(f"   {len(initial_batch)} requests (including 1 straggler)")
        
        start_time = time.time()
        
        # Submit all initial requests together (no delay)
        await self.submit_batch(initial_batch, delay_between=0.0)
        
        phase1_time = time.time() - start_time
        print(f"\n✓ Phase 1 complete: {phase1_time:.2f}s")
        
        # Phase 2: Continuous smalls
        print("\n🔄 Phase 2: Continuous small requests")
        print(f"   {len(continuous_requests)} requests over {meta['continuous_duration']}s")
        
        # Calculate delay to maintain arrival rate
        if len(continuous_requests) > 1:
            delay = meta['continuous_duration'] / len(continuous_requests)
        else:
            delay = 0.0
        
        await self.submit_batch(continuous_requests, delay_between=delay)
        
        total_time = time.time() - start_time
        print(f"\n✓ All requests complete: {total_time:.2f}s total")
    
    def print_results_summary(self):
        """Print summary of results"""
        if not self.results:
            print("No results to summarize")
            return
        
        print("\n" + "=" * 80)
        print("Experiment Results Summary")
        print("=" * 80)
        
        # Separate by type
        small_results = [r for r in self.results if r.request_type == "small"]
        straggler_results = [r for r in self.results if r.request_type == "straggler"]
        
        # ========================================================================
        # PRIMARY METRIC: TBT (Time Between Tokens) for small requests
        # p50/p95 on Decode-A, before vs after migration
        # ========================================================================
        print("\n" + "=" * 80)
        print("PRIMARY METRIC: Time-Between-Tokens (TBT) Analysis")
        print("=" * 80)
        
        # Before migration
        if self.decode_a_requests_before_migration:
            all_tbt_before = []
            for r in self.decode_a_requests_before_migration:
                all_tbt_before.extend(r.per_token_latencies)
            
            if all_tbt_before:
                all_tbt_before_sorted = sorted(all_tbt_before)
                tbt_before_p50 = all_tbt_before_sorted[len(all_tbt_before_sorted) // 2]
                tbt_before_p95 = all_tbt_before_sorted[int(len(all_tbt_before_sorted) * 0.95)]
                tbt_before_mean = sum(all_tbt_before) / len(all_tbt_before)
                
                print(f"\n📊 Small Requests on Decode-A BEFORE Migration:")
                print(f"  Requests: {len(self.decode_a_requests_before_migration)}")
                print(f"  Total tokens: {len(all_tbt_before)}")
                print(f"  TBT (Time Between Tokens):")
                print(f"    Mean: {tbt_before_mean:.2f}ms")
                print(f"    p50:  {tbt_before_p50:.2f}ms")
                print(f"    p95:  {tbt_before_p95:.2f}ms ⚠️  (HIGH - straggler impact)")
        
        # After migration
        if self.decode_a_requests_after_migration:
            all_tbt_after = []
            for r in self.decode_a_requests_after_migration:
                all_tbt_after.extend(r.per_token_latencies)
            
            if all_tbt_after:
                all_tbt_after_sorted = sorted(all_tbt_after)
                tbt_after_p50 = all_tbt_after_sorted[len(all_tbt_after_sorted) // 2]
                tbt_after_p95 = all_tbt_after_sorted[int(len(all_tbt_after_sorted) * 0.95)]
                tbt_after_mean = sum(all_tbt_after) / len(all_tbt_after)
                
                print(f"\n📊 Small Requests on Decode-A AFTER Migration:")
                print(f"  Requests: {len(self.decode_a_requests_after_migration)}")
                print(f"  Total tokens: {len(all_tbt_after)}")
                print(f"  TBT (Time Between Tokens):")
                print(f"    Mean: {tbt_after_mean:.2f}ms")
                print(f"    p50:  {tbt_after_p50:.2f}ms")
                print(f"    p95:  {tbt_after_p95:.2f}ms ✓ (IMPROVED - straggler migrated)")
                
                # Show improvement
                if self.decode_a_requests_before_migration and all_tbt_before:
                    improvement_p50 = ((tbt_before_p50 - tbt_after_p50) / tbt_before_p50) * 100
                    improvement_p95 = ((tbt_before_p95 - tbt_after_p95) / tbt_before_p95) * 100
                    
                    print(f"\n  📈 IMPROVEMENT:")
                    print(f"    p50: {improvement_p50:+.1f}% ({tbt_before_p50:.2f}ms → {tbt_after_p50:.2f}ms)")
                    print(f"    p95: {improvement_p95:+.1f}% ({tbt_before_p95:.2f}ms → {tbt_after_p95:.2f}ms)")
        
        # ========================================================================
        # SECONDARY METRIC: Per-step wall time vs max past length
        # Should ramp pre-migration, flatten post-migration
        # ========================================================================
        print("\n" + "=" * 80)
        print("SECONDARY METRIC: Per-Step Latency vs KV Cache Size")
        print("=" * 80)
        
        # Analyze straggler per-step performance
        for r in straggler_results:
            if r.per_token_latencies and r.max_past_lengths:
                print(f"\n🐢 Straggler {r.request_id}:")
                print(f"  Total tokens generated: {len(r.per_token_latencies)}")
                
                # Show samples at different stages
                num_samples = min(5, len(r.per_token_latencies))
                indices = [int(i * len(r.per_token_latencies) / num_samples) 
                          for i in range(num_samples)]
                
                print(f"  Per-step latency vs KV cache size:")
                print(f"    {'Step':<8} {'Past Length':<15} {'Latency (ms)':<15} {'Location'}")
                print(f"    {'-'*8} {'-'*15} {'-'*15} {'-'*15}")
                
                for idx in indices:
                    if idx < len(r.per_token_latencies):
                        past_len = r.max_past_lengths[idx] if idx < len(r.max_past_lengths) else 'N/A'
                        latency = r.per_token_latencies[idx]
                        location = "Decode-A" if idx < len(r.per_token_latencies) * 0.2 else "Decode-B"
                        print(f"    {idx:<8} {past_len:<15} {latency:<15.2f} {location}")
                
                # Show trend
                if len(r.per_token_latencies) > 10:
                    first_10_avg = sum(r.per_token_latencies[:10]) / 10
                    last_10_avg = sum(r.per_token_latencies[-10:]) / 10
                    print(f"\n  Trend analysis:")
                    print(f"    First 10 tokens avg: {first_10_avg:.2f}ms (on Decode-A)")
                    print(f"    Last 10 tokens avg:  {last_10_avg:.2f}ms (on Decode-B)")
                    print(f"    → Should be similar (flatten after migration)")
        
        # ========================================================================
        # MIGRATION OVERHEAD
        # ========================================================================
        print("\n" + "=" * 80)
        print("MIGRATION OVERHEAD")
        print("=" * 80)
        
        migrated_requests = [r for r in self.results if r.migrated]
        if migrated_requests:
            print(f"\n🔄 Migrated Requests: {len(migrated_requests)}")
            
            for r in migrated_requests:
                print(f"\n  {r.request_id}:")
                print(f"    KV cache bytes: {r.kv_cache_bytes_migrated:,} bytes ({r.kv_cache_bytes_migrated/1e9:.2f} GB)")
                print(f"    Migration wall time: {r.migration_wall_time:.2f}ms")
                
                # Calculate transfer rate
                if r.migration_wall_time > 0:
                    transfer_rate_gbps = (r.kv_cache_bytes_migrated / 1e9) / (r.migration_wall_time / 1000)
                    print(f"    Effective transfer rate: {transfer_rate_gbps:.2f} GB/s")
                
                print(f"    Assessment: ", end="")
                if r.migration_wall_time < 100:
                    print(f"✓ Excellent (<100ms)")
                elif r.migration_wall_time < 500:
                    print(f"✓ Good (<500ms)")
                else:
                    print(f"⚠️  High (>{500}ms)")
        else:
            print("\n  No migrations occurred in this run")
        
        # ========================================================================
        # Overall Statistics
        # ========================================================================
        print("\n" + "=" * 80)
        print("Overall Request Statistics")
        print("=" * 80)
        
        # Small requests stats
        if small_results:
            small_latencies = [r.total_latency * 1000 for r in small_results]  # ms
            small_decode_latencies = [r.decode_latency * 1000 for r in small_results]
            
            print("\n📊 Small Requests (All):")
            print(f"  Count: {len(small_results)}")
            print(f"  Total latency:")
            print(f"    Mean: {sum(small_latencies) / len(small_latencies):.2f}ms")
            print(f"    Min:  {min(small_latencies):.2f}ms")
            print(f"    Max:  {max(small_latencies):.2f}ms")
            print(f"    p50:  {sorted(small_latencies)[len(small_latencies)//2]:.2f}ms")
            print(f"    p99:  {sorted(small_latencies)[int(len(small_latencies)*0.99)]:.2f}ms")
            print(f"  Decode latency:")
            print(f"    Mean: {sum(small_decode_latencies) / len(small_decode_latencies):.2f}ms")
        
        # Straggler stats
        if straggler_results:
            print("\n🐢 Straggler Requests:")
            for r in straggler_results:
                print(f"  {r.request_id}:")
                print(f"    Total latency: {r.total_latency*1000:.2f}ms ({r.total_latency:.2f}s)")
                print(f"    Tokens: {r.tokens_generated}")
                print(f"    Decoded on: {r.decoded_on}")
                print(f"    Migrated: {r.migrated}")
                if r.migrated:
                    print(f"    Migration time: {r.migration_time*1000:.2f}ms")
        
        # Migration stats
        migrated_count = len([r for r in self.results if r.migrated])
        print(f"\n🔄 Summary:")
        print(f"  Total migrated: {migrated_count}")
        print(f"  Decode-A: {len([r for r in self.results if r.decoded_on == 'decode_a'])}")
        print(f"  Decode-B: {len([r for r in self.results if r.decoded_on == 'decode_b'])}")
    
    def save_results(self, filename: str = "experiment_results.json"):
        """Save results to JSON file"""
        import json
        
        results_data = []
        for r in self.results:
            results_data.append({
                'request_id': r.request_id,
                'request_type': r.request_type,
                'submitted_time': r.submitted_time,
                'prefill_latency': r.prefill_latency,
                'decode_latency': r.decode_latency,
                'total_latency': r.total_latency,
                'tokens_generated': r.tokens_generated,
                'decoded_on': r.decoded_on,
                'migrated': r.migrated,
                'migration_time': r.migration_time,
                'kv_cache_bytes_migrated': r.kv_cache_bytes_migrated,
                'migration_wall_time_ms': r.migration_wall_time,
                'per_token_latencies_ms': r.per_token_latencies,
                'max_past_lengths': r.max_past_lengths,
            })
        
        # Add summary statistics
        small_results = [r for r in self.results if r.request_type == "small"]
        
        # Calculate TBT metrics
        tbt_before = []
        tbt_after = []
        
        for r in self.decode_a_requests_before_migration:
            tbt_before.extend(r.per_token_latencies)
        
        for r in self.decode_a_requests_after_migration:
            tbt_after.extend(r.per_token_latencies)
        
        summary = {
            'total_requests': len(self.results),
            'small_requests': len(small_results),
            'straggler_requests': len([r for r in self.results if r.request_type == 'straggler']),
            'migrated_requests': len([r for r in self.results if r.migrated]),
            'tbt_small_before_migration': {
                'count': len(tbt_before),
                'mean': sum(tbt_before) / len(tbt_before) if tbt_before else 0,
                'p50': sorted(tbt_before)[len(tbt_before)//2] if tbt_before else 0,
                'p95': sorted(tbt_before)[int(len(tbt_before)*0.95)] if tbt_before else 0,
            } if tbt_before else None,
            'tbt_small_after_migration': {
                'count': len(tbt_after),
                'mean': sum(tbt_after) / len(tbt_after) if tbt_after else 0,
                'p50': sorted(tbt_after)[len(tbt_after)//2] if tbt_after else 0,
                'p95': sorted(tbt_after)[int(len(tbt_after)*0.95)] if tbt_after else 0,
            } if tbt_after else None,
        }
        
        output = {
            'results': results_data,
            'summary': summary
        }
        
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"\n💾 Results saved to: {filename}")


async def main():
    """Run experiment"""
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(
        description="PD-Disaggregated Request Submitter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simulation mode (no real vLLM)
  python3 request_submitter.py --mode simulation --workload workload.json
  
  # Baseline mode (real vLLM on single GPU)
  python3 request_submitter.py --mode baseline \\
    --workload workload.json \\
    --server-url http://localhost:8000/v1 \\
    --model facebook/opt-125m
"""
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        default="simulation",
        choices=["simulation", "baseline", "disaggregated"],
        help="Execution mode (default: simulation)"
    )
    parser.add_argument(
        "--workload",
        type=str,
        default=None,
        help="Path to workload JSON file (if not provided, generate new workload)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="experiment_results.json",
        help="Output file for results (default: experiment_results.json)"
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help=f"vLLM server URL for baseline mode (default: {config.BASELINE_SERVER_URL})"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name for baseline mode (optional)"
    )
    parser.add_argument(
        "--num-smalls",
        type=int,
        default=None,
        help="Number of small requests (for workload generation)"
    )
    parser.add_argument(
        "--continuous-duration",
        type=float,
        default=30.0,
        help="Duration for continuous requests in seconds (default: 30.0)"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("PD-Disaggregated Experiment Runner")
    print("=" * 80)
    print(f"Mode: {args.mode}")
    
    # Load or generate workload
    if args.workload:
        print(f"\n📋 Loading workload from: {args.workload}")
        import json
        with open(args.workload, 'r') as f:
            workload = json.load(f)
        print_workload_summary(workload)
    else:
        print("\n📋 Generating workload...")
        generator = WorkloadGenerator()
        
        if args.num_smalls:
            # Custom workload size
            workload = generator.generate_full_workload(
                num_smalls_initial=args.num_smalls,
                continuous_duration=args.continuous_duration
            )
        else:
            # Default workload
            workload = generator.generate_full_workload(
                continuous_duration=args.continuous_duration
            )
        
        print_workload_summary(workload)
        
        # Save generated workload
        workload_file = args.output.replace('.json', '_workload.json')
        generator.save_workload(workload, workload_file)
    
    # Create submitter
    if args.mode == "simulation":
        print("\n" + "=" * 80)
        print("Running Experiment (Simulation Mode)")
        print("=" * 80)
        print("Note: This is a simulation using asyncio.sleep()")
        print("Real vLLM inference requires 'baseline' or 'disaggregated' mode\n")
        
        submitter = RequestSubmitter(mode="simulation")
    
    elif args.mode == "baseline":
        print("\n" + "=" * 80)
        print("Running Experiment (Baseline Mode - Real vLLM)")
        print("=" * 80)
        
        # Check if vLLM client is available
        if not VLLM_CLIENT_AVAILABLE:
            print("ERROR: vLLM client not available.")
            print("Make sure openai package is installed: pip install openai")
            sys.exit(1)
        
        submitter = RequestSubmitter(
            mode="baseline",
            server_url=args.server_url,
            model=args.model
        )
        
        # Test server connectivity
        print("\n🔍 Testing vLLM server connectivity...")
        if not await submitter.vllm_client.check_health():
            print("❌ ERROR: Cannot connect to vLLM server!")
            print(f"   Server URL: {args.server_url or config.BASELINE_SERVER_URL}")
            print("\n   Make sure vLLM server is running:")
            print(f"   python3 launch_baseline_server.py --model {args.model or 'MODEL_NAME'} --gpu 0")
            sys.exit(1)
        
        print("✓ vLLM server is healthy")
        
        # Get available models
        models = await submitter.vllm_client.get_models()
        print(f"✓ Available models: {models}")
        print()
    
    elif args.mode == "disaggregated":
        print("ERROR: Disaggregated mode not yet implemented")
        sys.exit(1)
    
    # Run experiment
    await submitter.run_workload(workload)
    
    # Print results
    submitter.print_results_summary()
    submitter.save_results(args.output)
    
    # Print vLLM client statistics (if baseline mode)
    if args.mode == "baseline" and submitter.vllm_client:
        print("\n" + "=" * 80)
        print("vLLM Client Statistics")
        print("=" * 80)
        stats = submitter.vllm_client.get_statistics()
        for key, value in stats.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    asyncio.run(main())
