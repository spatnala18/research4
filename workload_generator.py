#!/usr/bin/env python3
"""
Workload Generator for PD-Disaggregated Experiment

Generates:
1. Small requests: max_new_tokens = 64-128, low temperature
2. One straggler: min_new_tokens = 8000 (or close to context limit)

Requests go through: Prefill -> Decode-A (-> potentially Decode-B for rescue)
"""

import random
import time
from typing import List, Dict, Any
from dataclasses import dataclass
import pd_disaggregated_config as config


@dataclass
class Request:
    """Represents a generation request"""
    request_id: str
    prompt: str
    max_new_tokens: int
    min_new_tokens: int
    temperature: float
    request_type: str  # "small" or "straggler"
    timestamp: float


class WorkloadGenerator:
    """Generates workload according to experiment requirements"""
    
    def __init__(self):
        # Small request configuration
        self.small_min_tokens = 64
        self.small_max_tokens = 128
        self.small_temperature = 0.3  # Low temperature for stable latency
        
        # Straggler configuration
        # Use 8000 or close to context limit (8192)
        self.straggler_tokens = min(8000, config.MAX_MODEL_LEN - 512)  # Leave room for prompt
        
        # Workload parameters
        self.target_active_smalls = 48  # Target: 32-64, use middle value
        self.num_initial_smalls = 48  # N smalls to start with
        
        # Prompt templates
        self.small_prompts = [
            "Write a short summary about",
            "Explain the concept of",
            "Describe in a few sentences",
            "Briefly discuss",
            "Provide a concise overview of",
            "In a paragraph, explain",
            "Summarize the key points about",
            "Give a brief explanation of",
        ]
        
        self.straggler_prompt = (
            "Write a comprehensive, detailed, and thorough analysis covering all aspects. "
            "Include extensive background information, multiple perspectives, detailed examples, "
            "and in-depth explanations. Elaborate on every point with supporting details and "
            "comprehensive coverage of the topic. Continue writing extensively: "
        )
        
        self.topics = [
            "artificial intelligence",
            "quantum computing",
            "climate change",
            "renewable energy",
            "space exploration",
            "biotechnology",
            "machine learning",
            "neural networks",
            "distributed systems",
            "cryptography",
        ]
        
        self.request_counter = 0
    
    def generate_small_request(self) -> Request:
        """Generate a small request (64-128 tokens)"""
        self.request_counter += 1
        
        prompt_template = random.choice(self.small_prompts)
        topic = random.choice(self.topics)
        prompt = f"{prompt_template} {topic}."
        
        max_tokens = random.randint(self.small_min_tokens, self.small_max_tokens)
        
        return Request(
            request_id=f"small_{self.request_counter}",
            prompt=prompt,
            max_new_tokens=max_tokens,
            min_new_tokens=max_tokens // 2,  # Allow early stopping but prefer full length
            temperature=self.small_temperature,
            request_type="small",
            timestamp=time.time()
        )
    
    def generate_straggler_request(self) -> Request:
        """Generate a straggler request (8000 tokens)"""
        self.request_counter += 1
        
        topic = random.choice(self.topics)
        prompt = self.straggler_prompt + topic
        
        return Request(
            request_id=f"straggler_{self.request_counter}",
            prompt=prompt,
            max_new_tokens=self.straggler_tokens,
            min_new_tokens=self.straggler_tokens,  # Force it to generate many tokens
            temperature=0.7,  # Slightly higher for more diverse long output
            request_type="straggler",
            timestamp=time.time()
        )
    
    def generate_initial_batch(self) -> List[Request]:
        """
        Generate initial batch: N smalls + 1 straggler
        This ensures co-batching on Decode-A
        """
        requests = []
        
        # Generate N small requests
        print(f"Generating {self.num_initial_smalls} small requests...")
        for i in range(self.num_initial_smalls):
            requests.append(self.generate_small_request())
        
        # Generate 1 straggler
        print("Generating 1 straggler request...")
        requests.append(self.generate_straggler_request())
        
        print(f"\nInitial batch: {len(requests)} total requests")
        print(f"  - {self.num_initial_smalls} small requests (64-128 tokens)")
        print(f"  - 1 straggler request ({self.straggler_tokens} tokens)")
        
        return requests
    
    def generate_continuous_smalls(self, duration_seconds: int = 60) -> List[Request]:
        """
        Generate continuous stream of small requests to maintain 32-64 active
        
        Args:
            duration_seconds: How long to generate requests for
        """
        requests = []
        
        # Estimate: small requests take ~1-2 seconds each
        # To maintain 32-64 active, we need steady arrival rate
        # If each takes ~1.5s, we need ~32/1.5 = ~21 requests/second to maintain 32 active
        # Use conservative rate: 10 requests/second
        arrival_rate = 10  # requests per second
        interval = 1.0 / arrival_rate
        
        start_time = time.time()
        next_arrival = start_time
        
        print(f"\nGenerating continuous small requests for {duration_seconds}s...")
        print(f"Arrival rate: {arrival_rate} req/s (interval: {interval:.3f}s)")
        
        while time.time() - start_time < duration_seconds:
            if time.time() >= next_arrival:
                request = self.generate_small_request()
                request.timestamp = next_arrival  # Use scheduled time
                requests.append(request)
                next_arrival += interval
        
        print(f"Generated {len(requests)} continuous small requests")
        return requests
    
    def generate_full_workload(self, continuous_duration: int = 60) -> Dict[str, Any]:
        """
        Generate complete experiment workload:
        1. Initial batch (N smalls + 1 straggler) - all submitted together
        2. Continuous smalls to maintain load
        
        Args:
            continuous_duration: How long to continue generating smalls after initial batch
        
        Returns:
            Dictionary with 'initial_batch' and 'continuous_requests'
        """
        print("=" * 80)
        print("Generating Full Experiment Workload")
        print("=" * 80)
        
        # Generate initial batch (co-batched)
        initial_batch = self.generate_initial_batch()
        
        # Generate continuous small requests
        continuous_requests = self.generate_continuous_smalls(continuous_duration)
        
        print("\n" + "=" * 80)
        print("Workload Generation Complete")
        print("=" * 80)
        print(f"Total requests: {len(initial_batch) + len(continuous_requests)}")
        print(f"  - Initial batch: {len(initial_batch)} (co-batched)")
        print(f"  - Continuous: {len(continuous_requests)} (steady arrival)")
        
        return {
            'initial_batch': initial_batch,
            'continuous_requests': continuous_requests,
            'metadata': {
                'num_initial_smalls': self.num_initial_smalls,
                'target_active_smalls': self.target_active_smalls,
                'straggler_tokens': self.straggler_tokens,
                'small_tokens_range': (self.small_min_tokens, self.small_max_tokens),
                'small_temperature': self.small_temperature,
                'continuous_duration': continuous_duration,
            }
        }
    
    def save_workload(self, workload: Dict[str, Any], filename: str = "workload.json"):
        """Save workload to JSON file for reproducibility"""
        import json
        
        # Convert Request objects to dicts
        def request_to_dict(req: Request) -> dict:
            return {
                'request_id': req.request_id,
                'prompt': req.prompt,
                'max_new_tokens': req.max_new_tokens,
                'min_new_tokens': req.min_new_tokens,
                'temperature': req.temperature,
                'request_type': req.request_type,
                'timestamp': req.timestamp,
            }
        
        serializable = {
            'initial_batch': [request_to_dict(r) for r in workload['initial_batch']],
            'continuous_requests': [request_to_dict(r) for r in workload['continuous_requests']],
            'metadata': workload['metadata']
        }
        
        with open(filename, 'w') as f:
            json.dump(serializable, f, indent=2)
        
        print(f"\nWorkload saved to: {filename}")
    
    def load_workload(self, filename: str = "workload.json") -> Dict[str, Any]:
        """Load workload from JSON file"""
        import json
        
        with open(filename, 'r') as f:
            data = json.load(f)
        
        # Convert dicts back to Request objects
        def dict_to_request(d: dict) -> Request:
            return Request(**d)
        
        workload = {
            'initial_batch': [dict_to_request(r) for r in data['initial_batch']],
            'continuous_requests': [dict_to_request(r) for r in data['continuous_requests']],
            'metadata': data['metadata']
        }
        
        print(f"Workload loaded from: {filename}")
        return workload


def print_workload_summary(workload: Dict[str, Any]):
    """Print detailed summary of generated workload"""
    print("\n" + "=" * 80)
    print("Workload Summary")
    print("=" * 80)
    
    initial = workload['initial_batch']
    continuous = workload['continuous_requests']
    meta = workload['metadata']
    
    print("\n📊 Configuration:")
    print(f"  Small tokens range: {meta['small_tokens_range'][0]}-{meta['small_tokens_range'][1]}")
    print(f"  Small temperature: {meta['small_temperature']}")
    print(f"  Straggler tokens: {meta['straggler_tokens']}")
    print(f"  Target active smalls: {meta['target_active_smalls']}")
    
    print("\n📦 Initial Batch (Co-batched):")
    smalls_in_batch = [r for r in initial if r.request_type == "small"]
    stragglers_in_batch = [r for r in initial if r.request_type == "straggler"]
    print(f"  Small requests: {len(smalls_in_batch)}")
    print(f"  Straggler requests: {len(stragglers_in_batch)}")
    
    print("\n🔄 Continuous Requests:")
    print(f"  Duration: {meta['continuous_duration']}s")
    print(f"  Total requests: {len(continuous)}")
    if meta['continuous_duration'] > 0:
        print(f"  Average rate: {len(continuous) / meta['continuous_duration']:.2f} req/s")
    
    print("\n📈 Total Workload:")
    total_smalls = len([r for r in initial + continuous if r.request_type == "small"])
    total_stragglers = len([r for r in initial + continuous if r.request_type == "straggler"])
    print(f"  Total requests: {len(initial) + len(continuous)}")
    print(f"  Total smalls: {total_smalls}")
    print(f"  Total stragglers: {total_stragglers}")
    
    # Calculate expected tokens
    avg_small_tokens = sum(meta['small_tokens_range']) / 2
    total_small_tokens = total_smalls * avg_small_tokens
    total_straggler_tokens = total_stragglers * meta['straggler_tokens']
    print(f"\n🔢 Expected Output Tokens:")
    print(f"  Small requests: ~{total_small_tokens:,.0f} tokens")
    print(f"  Straggler requests: ~{total_straggler_tokens:,.0f} tokens")
    print(f"  Total: ~{total_small_tokens + total_straggler_tokens:,.0f} tokens")


def main():
    """Example usage"""
    print("Workload Generator for PD-Disaggregated Experiment\n")
    
    # Create generator
    generator = WorkloadGenerator()
    
    # Generate full workload
    workload = generator.generate_full_workload(continuous_duration=60)
    
    # Print summary
    print_workload_summary(workload)
    
    # Save workload
    generator.save_workload(workload, "experiment_workload.json")
    
    print("\n" + "=" * 80)
    print("Next Steps:")
    print("=" * 80)
    print("1. Use this workload with the request submitter")
    print("2. The submitter will send requests through: Prefill -> Decode-A")
    print("3. Monitor for straggler impact on small requests")
    print("4. Observe when/if migration to Decode-B is needed")


if __name__ == "__main__":
    main()
