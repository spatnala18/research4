# Disaggregated Prefill/Decode Inference System - Design Doc

**Goal**: Build a production-grade disaggregated inference system that separates prefill and decode on different GPUs, implement smart routing strategies, and demonstrate the impact of decode-aware routing on tail latencies.

**Hardware**: 4× H100 80GB GPUs
- GPU 0: Prefill cluster (processes prompts, generates KV cache)
- GPUs 1-3: Decode cluster (generates tokens autoregressively)

**Dataset**: ShareGPT conversations (realistic input/output length distributions)

---

## 1. Architecture Overview

### Why Disaggregated Prefill/Decode?

**Problem with unified serving**:
- Prefill is **compute-bound** (parallel over sequence length, high FLOPs)
- Decode is **memory-bound** (sequential, limited by GPU memory bandwidth)
- Mixing them on same GPU leads to suboptimal utilization

**Disaggregated benefits**:
- Prefill GPU: High compute utilization, batch large prompts
- Decode GPUs: High memory bandwidth utilization, many concurrent generations
- Independent scaling: Add more decode GPUs as load grows
- **Better tail latency**: Prefill won't block ongoing generations

### System Flow

```
Request → Router → Prefill GPU → [KV Transfer] → Decode GPU → Response
                      ↓                              ↓
                   TTFT metric                   TBT metrics
```

1. **Request arrives** with prompt and sampling params
2. **Router selects decode GPU** based on strategy (input-only vs load-aware)
3. **Prefill GPU processes prompt** → generates KV cache
4. **KV cache transferred** to selected decode GPU
5. **Decode GPU generates tokens** → streams back to user
6. **Metrics collected** throughout lifecycle

---

## 2. Key Metrics (Observability)

### Per-Request Metrics

| Metric | Definition | Importance |
|--------|-----------|------------|
| **TTFT** | Time To First Token (prefill latency) | User-perceived startup delay |
| **TPOT** | Time Per Output Token (avg decode time) | Sustained generation speed |
| **TBT** | Time Between Tokens (per-token decode) | Detect decode stalls/contention |
| **E2E Latency** | Request arrival → last token | Overall user experience |

### System Metrics

| Metric | Definition | Importance |
|--------|-----------|------------|
| **Queue Depth** | Pending requests per GPU | Detect overload |
| **Active Generations** | Ongoing decodes per GPU | Track contention |
| **GPU Utilization** | Compute % per GPU | Detect underutilization |
| **KV Transfer Time** | Time to move cache prefill→decode | Overhead of disaggregation |

### Why TBT Matters for Routing

**Scenario**: Input-only router
- Routes new 10-token request to GPU 1 (shortest queue: 2 requests)
- But GPU 1 is generating 2000 tokens for those 2 requests!
- New request waits → **high TBT** (tail latency spikes)

**Better**: Load-aware router
- Considers remaining output tokens per GPU
- Routes to GPU 2 (queue: 5 requests, but all short outputs)
- New request gets served quickly → **low TBT**

---

## 3. Routing Strategies

### Strategy 1: Input-Length-Only Router (Baseline)

**Logic**:
```python
def route(request):
    # Only considers current queue depth (or input length)
    gpu_loads = [len(decode_gpu.queue) for decode_gpu in decode_cluster]
    return argmin(gpu_loads)  # Pick GPU with shortest queue
```

**Pros**:
- Simple
- Low overhead (no tracking of ongoing generations)

**Cons**:
- Ignores decode load (ongoing long generations)
- High tail TBT when routed to busy GPU
- Unfair: short requests wait behind long ones

### Strategy 2: Load-Aware Router (Decode-Aware)

**Logic**:
```python
def route(request):
    gpu_loads = []
    for gpu in decode_cluster:
        # Estimate remaining work on this GPU
        queue_load = len(gpu.queue) * AVG_INPUT_TOKENS
        decode_load = sum(req.remaining_tokens for req in gpu.active_generations)
        total_load = queue_load + decode_load
        gpu_loads.append(total_load)
    
    return argmin(gpu_loads)  # Pick GPU with least total work
```

**Pros**:
- Considers ongoing long generations
- Better tail latency (avoids overloaded GPUs)
- Fairer: short requests don't wait behind long ones

**Cons**:
- Requires tracking per-request progress
- Slightly higher overhead

### Strategy 3: Output-Length-Aware Router (Oracle)

**Logic**:
```python
def route(request):
    # Assume we know output length (from dataset metadata)
    # In production, this would be a learned model
    predicted_output = predict_output_length(request.prompt)
    
    gpu_loads = []
    for gpu in decode_cluster:
        total_load = sum(req.remaining_tokens for req in gpu.queue + gpu.active)
        gpu_loads.append(total_load)
    
    return argmin(gpu_loads)
```

**Pros**:
- Optimal (if prediction is accurate)
- Handles both prefill and decode load

**Cons**:
- Requires output length prediction (hard in practice)
- We'll use ground truth from ShareGPT for comparison

---

## 4. Implementation Plan

### Phase 1: Core Infrastructure

**Files to create**:
```
src/disaggregated/
├── __init__.py
├── prefill_cluster.py       # PrefillCluster (GPU 0)
├── decode_cluster.py         # DecodeCluster (GPUs 1-3), DecodeGPU class
├── router.py                 # Router base + strategies
├── kv_cache.py               # KV cache transfer logic
└── request.py                # Request dataclass with lifecycle tracking

src/observability/
├── __init__.py
├── metrics_collector.py      # Track TTFT, TBT, TPOT per request
└── system_monitor.py         # Track queue depths, GPU util over time

experiments/disaggregated/
├── run_experiment.py         # Main experiment runner
├── analyze_results.py        # Post-hoc analysis and plotting
└── configs/
    ├── input_only_router.yaml
    ├── load_aware_router.yaml
    └── oracle_router.yaml
```

### Phase 2: Dataset Integration

**ShareGPT Dataset**:
- HuggingFace: `anon8231489123/ShareGPT_Vicuna_unfiltered`
- Contains multi-turn conversations with realistic lengths
- We'll extract (prompt, response) pairs

**Preprocessing**:
```python
# Load dataset
dataset = load_dataset("anon8231489123/ShareGPT_Vicuna_unfiltered")

# Extract conversations
conversations = []
for item in dataset['train']:
    for i in range(0, len(item['conversations']), 2):
        if i+1 < len(item['conversations']):
            prompt = item['conversations'][i]['value']
            response = item['conversations'][i+1]['value']
            conversations.append({
                'prompt': prompt,
                'response': response,
                'input_tokens': len(tokenizer.encode(prompt)),
                'output_tokens': len(tokenizer.encode(response)),
            })

# Analyze distributions
print(f"Input length: P50={np.percentile(input_lens, 50)}, P95={...}")
print(f"Output length: P50={np.percentile(output_lens, 50)}, P95={...}")
```

### Phase 3: Experiment Workloads

**Workload 1: Uniform Load**
- Sample 1000 requests uniformly from ShareGPT
- Arrival rate: Poisson (λ=10 req/s)
- Tests baseline performance

**Workload 2: Bimodal Load** (Stress test for routing)
- 80% short requests (input<100, output<50)
- 20% long requests (input>500, output>500)
- Arrival: long requests arrive in bursts
- **This will expose bad routing**: input-only router will queue shorts behind longs

**Workload 3: Output-Heavy Load**
- Short inputs (<50 tokens)
- Long outputs (500-2000 tokens)
- Stresses decode cluster, exposes importance of decode-aware routing

---

## 5. Detailed Component Design

### Request Lifecycle

```python
@dataclass
class Request:
    request_id: str
    prompt: str
    response: str  # Ground truth from ShareGPT (for oracle routing)
    sampling_params: SamplingParams
    
    # Timestamps for metrics
    arrival_time: float = None
    prefill_start: float = None
    prefill_end: float = None
    decode_start: float = None
    first_token_time: float = None
    token_times: List[float] = field(default_factory=list)
    completion_time: float = None
    
    # Routing decision
    assigned_decode_gpu: int = None
    
    # State
    input_tokens: int = None
    output_tokens: int = None  # Ground truth
    generated_tokens: int = 0
    kv_cache: Any = None  # Transferred from prefill
    
    @property
    def ttft(self) -> float:
        """Time to first token"""
        return self.first_token_time - self.arrival_time
    
    @property
    def tbt_list(self) -> List[float]:
        """Time between tokens (list)"""
        return [self.token_times[i] - self.token_times[i-1] 
                for i in range(1, len(self.token_times))]
    
    @property
    def tbt_mean(self) -> float:
        return np.mean(self.tbt_list) if self.tbt_list else 0
    
    @property
    def tbt_p95(self) -> float:
        return np.percentile(self.tbt_list, 95) if self.tbt_list else 0
```

### Prefill Cluster

```python
class PrefillCluster:
    """Single GPU dedicated to prefill"""
    
    def __init__(self, gpu_id: int = 0, model_name: str = "..."):
        self.gpu_id = gpu_id
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.9,  # High util (compute-bound)
            enforce_eager=False,  # Use CUDA graphs
        )
        self.queue = asyncio.Queue()
        self.stats = {"total_requests": 0, "total_tokens_prefilled": 0}
    
    async def process_request(self, request: Request) -> Request:
        """Run prefill, generate KV cache"""
        request.prefill_start = time.time()
        
        # Tokenize
        input_ids = self.tokenizer.encode(request.prompt)
        request.input_tokens = len(input_ids)
        
        # Run prefill (single forward pass)
        # In vLLM, this is done by calling generate with max_tokens=0
        # and extracting KV cache (we'll simulate for now)
        with torch.no_grad():
            outputs = self.llm.generate(
                [request.prompt],
                SamplingParams(max_tokens=0, prompt_logprobs=1)  # Prefill only
            )
            # Extract KV cache (vLLM internal, we'll approximate)
            request.kv_cache = outputs[0].outputs[0].cumulative_logprob  # Placeholder
        
        request.prefill_end = time.time()
        self.stats["total_requests"] += 1
        self.stats["total_tokens_prefilled"] += request.input_tokens
        
        return request
```

### Decode Cluster

```python
class DecodeGPU:
    """Single GPU in decode cluster"""
    
    def __init__(self, gpu_id: int, model_name: str):
        self.gpu_id = gpu_id
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.95,  # Very high (memory-bound)
        )
        self.active_generations: List[Request] = []
        self.queue: asyncio.Queue = asyncio.Queue()
        self.stats = {"total_tokens_generated": 0}
    
    def get_load(self) -> int:
        """Estimate remaining work on this GPU"""
        queue_load = self.queue.qsize() * 100  # Assume avg 100 tokens/prompt
        
        decode_load = sum(
            req.output_tokens - req.generated_tokens 
            for req in self.active_generations
        )
        
        return queue_load + decode_load
    
    async def generate_tokens(self, request: Request):
        """Generate tokens one at a time, record TBT"""
        request.decode_start = time.time()
        
        # Simulate token-by-token generation
        # In production, use vLLM streaming API
        sampling_params = SamplingParams(
            max_tokens=request.output_tokens,  # Ground truth
            temperature=0.7,
        )
        
        # Add to active generations
        self.active_generations.append(request)
        
        # Generate (vLLM does this in batch with continuous batching)
        outputs = self.llm.generate([request.prompt], sampling_params)
        
        # Record token times (simulate with uniform spacing for now)
        # In production, vLLM streaming API gives per-token timestamps
        output = outputs[0]
        num_tokens = len(output.outputs[0].token_ids)
        decode_time = time.time() - request.decode_start
        
        request.first_token_time = request.decode_start + (decode_time / num_tokens)
        request.token_times = [
            request.decode_start + (i * decode_time / num_tokens)
            for i in range(1, num_tokens + 1)
        ]
        request.generated_tokens = num_tokens
        request.completion_time = time.time()
        
        # Remove from active
        self.active_generations.remove(request)
        self.stats["total_tokens_generated"] += num_tokens


class DecodeCluster:
    """Manages multiple decode GPUs"""
    
    def __init__(self, gpu_ids: List[int], model_name: str):
        self.gpus = [DecodeGPU(gpu_id, model_name) for gpu_id in gpu_ids]
    
    def get_gpu_loads(self) -> List[int]:
        return [gpu.get_load() for gpu in self.gpus]
```

### Router

```python
class Router(ABC):
    """Base class for routing strategies"""
    
    @abstractmethod
    def route(self, request: Request, decode_cluster: DecodeCluster) -> int:
        """Return GPU index to route request to"""
        pass


class InputLengthRouter(Router):
    """Route based on queue depth (ignores decode load)"""
    
    def route(self, request: Request, decode_cluster: DecodeCluster) -> int:
        queue_depths = [gpu.queue.qsize() for gpu in decode_cluster.gpus]
        return int(np.argmin(queue_depths))


class LoadAwareRouter(Router):
    """Route based on total load (queue + active decode)"""
    
    def route(self, request: Request, decode_cluster: DecodeCluster) -> int:
        loads = decode_cluster.get_gpu_loads()
        return int(np.argmin(loads))


class OracleRouter(Router):
    """Route with perfect knowledge of output lengths"""
    
    def route(self, request: Request, decode_cluster: DecodeCluster) -> int:
        # We have ground truth output length from ShareGPT
        loads = []
        for gpu in decode_cluster.gpus:
            queue_load = sum(
                req.output_tokens for req in gpu.queue._queue  # Access internal queue
            )
            decode_load = sum(
                req.output_tokens - req.generated_tokens
                for req in gpu.active_generations
            )
            loads.append(queue_load + decode_load)
        
        return int(np.argmin(loads))
```

---

## 6. Experiment Runner

```python
class DisaggregatedExperiment:
    """Run experiment with specific router and workload"""
    
    def __init__(self, config: dict):
        self.config = config
        self.prefill = PrefillCluster(gpu_id=0, model_name=config['model'])
        self.decode = DecodeCluster(gpu_ids=[1, 2, 3], model_name=config['model'])
        self.router = self._create_router(config['router'])
        self.metrics = MetricsCollector()
    
    def _create_router(self, router_type: str) -> Router:
        if router_type == "input_only":
            return InputLengthRouter()
        elif router_type == "load_aware":
            return LoadAwareRouter()
        elif router_type == "oracle":
            return OracleRouter()
    
    async def process_request(self, request: Request):
        """Full request lifecycle"""
        request.arrival_time = time.time()
        
        # 1. Prefill
        request = await self.prefill.process_request(request)
        
        # 2. Route
        gpu_idx = self.router.route(request, self.decode)
        request.assigned_decode_gpu = gpu_idx
        
        # 3. Decode
        await self.decode.gpus[gpu_idx].generate_tokens(request)
        
        # 4. Record metrics
        self.metrics.record_request(request)
    
    async def run_workload(self, requests: List[Request]):
        """Run all requests with Poisson arrivals"""
        tasks = []
        for request in requests:
            # Poisson arrival: exponential inter-arrival time
            arrival_delay = random.expovariate(self.config['arrival_rate'])
            await asyncio.sleep(arrival_delay)
            
            task = asyncio.create_task(self.process_request(request))
            tasks.append(task)
        
        # Wait for all to complete
        await asyncio.gather(*tasks)
        
        return self.metrics.get_summary()
```

---

## 7. Metrics and Visualization

### Metrics to Collect

```python
class MetricsCollector:
    def __init__(self):
        self.requests: List[Request] = []
    
    def record_request(self, request: Request):
        self.requests.append(request)
    
    def get_summary(self) -> dict:
        ttfts = [r.ttft for r in self.requests]
        tpots = [r.tbt_mean for r in self.requests]
        tbt_p95s = [r.tbt_p95 for r in self.requests]
        
        return {
            "num_requests": len(self.requests),
            "ttft": {
                "mean": np.mean(ttfts),
                "p50": np.percentile(ttfts, 50),
                "p95": np.percentile(ttfts, 95),
                "p99": np.percentile(ttfts, 99),
            },
            "tbt_mean": {
                "mean": np.mean(tpots),
                "p50": np.percentile(tpots, 50),
                "p95": np.percentile(tpots, 95),
                "p99": np.percentile(tpots, 99),
            },
            "tbt_p95": {
                "mean": np.mean(tbt_p95s),
                "p50": np.percentile(tbt_p95s, 50),
                "p95": np.percentile(tbt_p95s, 95),
                "p99": np.percentile(tbt_p95s, 99),
            },
        }
```

### Plots to Generate

1. **TTFT Distribution**: CDF comparing routers
2. **TBT P95 Distribution**: Show tail latency improvements
3. **Per-GPU Load Over Time**: Visualize load balancing
4. **Request Timeline**: Gantt chart showing prefill→decode for each request

---

## 8. Expected Results

### Hypothesis

**Input-only router**:
- Simple, low overhead
- **But**: High tail TBT when long generations block new requests
- P95/P99 TBT will be poor

**Load-aware router**:
- Slightly higher overhead (tracking active generations)
- **Better**: Tail TBT improves (avoids overloaded GPUs)
- P95/P99 TBT should be 2-5× better

**Oracle router**:
- Best possible (with perfect output knowledge)
- Shows upper bound of improvement
- In practice, would need learned output predictor

### Key Insights to Demonstrate

1. **Tail latency matters more than average**
   - Users notice P95/P99, not mean
   - Bad routing causes outliers (seconds of delay)

2. **Decode load is often underestimated**
   - Short prompts can have long outputs (e.g., "Write a story")
   - Input-only routing is blind to this

3. **Load balancing is non-trivial**
   - Naive "shortest queue" doesn't work
   - Need to consider ongoing work, not just queued

---

## 9. Implementation Timeline

### Day 1: Core Infrastructure (6-8 hours)
- [ ] Request dataclass with lifecycle tracking
- [ ] PrefillCluster (single GPU, vLLM)
- [ ] DecodeCluster (3 GPUs, vLLM)
- [ ] Basic router implementations
- [ ] MetricsCollector

### Day 2: Dataset & Workloads (4-6 hours)
- [ ] Download and preprocess ShareGPT
- [ ] Analyze input/output distributions
- [ ] Create 3 workloads (uniform, bimodal, output-heavy)
- [ ] Implement Poisson arrival generator

### Day 3: Experiments & Analysis (6-8 hours)
- [ ] Run experiments with 3 routers × 3 workloads
- [ ] Collect metrics (TTFT, TBT, GPU utilization)
- [ ] Generate comparison plots
- [ ] Write analysis document with insights

### Day 4: Optimization & Polish (4-6 hours)
- [ ] Add real-time monitoring dashboard (optional)
- [ ] Optimize KV cache transfer (if needed)
- [ ] Add more router strategies (e.g., learned predictor)
- [ ] Document findings in blog post format

---

## 10. Next Steps

**Immediate**:
1. Install additional dependencies (`datasets`, `asyncio`, `matplotlib`)
2. Start with Phase 1: Core infrastructure
3. Build incrementally, test each component

**Future Enhancements**:
1. **Learned output predictor**: Train model to predict output length from prompt
2. **Multi-query attention**: Share KV cache across similar prefixes
3. **Priority queues**: Give short requests priority over long
4. **Dynamic prefill batching**: Batch multiple prefills together
5. **Cross-GPU KV transfer optimization**: Use NVLink for faster transfer

---

Ready to start implementation? I suggest we begin with the core Request dataclass and basic PrefillCluster, then build up from there.
