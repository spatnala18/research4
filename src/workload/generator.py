"""
Synthetic workload generator for straggler experiments.

Generates:
- Mixed prompt lengths (normal + straggler triggers)
- Poisson arrivals with burst windows
- Reproducible via seed
"""

import random
import numpy as np
import json
from pathlib import Path
from typing import List
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.common.types import Request, WorkloadConfig
from src.workload.prompts import get_prompt_by_length


class WorkloadGenerator:
    """Generate synthetic workloads with controlled straggler characteristics."""
    
    def __init__(self, config: WorkloadConfig):
        """Initialize generator with configuration.
        
        Args:
            config: WorkloadConfig with prompt lengths, arrival pattern, etc.
        """
        self.config = config
        random.seed(config.seed)
        np.random.seed(config.seed)
    
    def generate(self) -> List[Request]:
        """Generate complete workload with prompts and arrival schedule.
        
        Returns:
            List of Request objects sorted by arrival_time
        """
        # Determine which requests are straggler triggers
        num_triggers = int(self.config.num_requests * self.config.straggler_ratio)
        num_normal = self.config.num_requests - num_triggers
        
        # Create trigger flags and shuffle
        is_trigger_list = [True] * num_triggers + [False] * num_normal
        random.shuffle(is_trigger_list)
        
        # Generate arrival times
        arrival_times = self._generate_arrival_times()
        
        # Generate requests
        requests = []
        for i, (is_trigger, arrival_time) in enumerate(zip(is_trigger_list, arrival_times)):
            request = self._create_request(
                request_id=f"req_{i:04d}",
                is_trigger=is_trigger,
                arrival_time=arrival_time
            )
            requests.append(request)
        
        # Sort by arrival time
        requests.sort(key=lambda r: r.arrival_time)
        
        return requests
    
    def _create_request(self, request_id: str, is_trigger: bool, arrival_time: float) -> Request:
        """Create a single request with appropriate characteristics.
        
        Args:
            request_id: Unique identifier
            is_trigger: Whether this is a straggler trigger
            arrival_time: Scheduled arrival time in seconds
        
        Returns:
            Request object
        """
        # Select prompt length based on type
        if is_trigger:
            prompt_tokens = random.randint(
                self.config.prompt_len_trigger_min,
                self.config.prompt_len_trigger_max
            )
            max_tokens = random.randint(
                self.config.output_len_trigger_min,
                self.config.output_len_trigger_max
            )
        else:
            prompt_tokens = random.randint(
                self.config.prompt_len_normal_min,
                self.config.prompt_len_normal_max
            )
            max_tokens = random.randint(
                self.config.output_len_normal_min,
                self.config.output_len_normal_max
            )
        
        # Get prompt text that approximately matches target tokens
        prompt = get_prompt_by_length(prompt_tokens, is_trigger)
        
        return Request(
            request_id=request_id,
            prompt=prompt,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            arrival_time=arrival_time,
            is_straggler_trigger=is_trigger
        )
    
    def _generate_arrival_times(self) -> List[float]:
        """Generate arrival times with Poisson baseline + burst windows.
        
        Returns:
            List of arrival times in seconds (sorted)
        """
        arrival_times = []
        current_time = 0.0
        requests_generated = 0
        
        # Sort burst windows for easier logic
        burst_windows = sorted(self.config.burst_windows)
        next_burst_idx = 0
        
        while requests_generated < self.config.num_requests:
            # Check if we're at a burst window
            if (next_burst_idx < len(burst_windows) and 
                current_time >= burst_windows[next_burst_idx]):
                
                # Generate burst
                burst_spacing_sec = self.config.burst_spacing_ms / 1000.0
                for _ in range(self.config.burst_count):
                    if requests_generated >= self.config.num_requests:
                        break
                    arrival_times.append(current_time)
                    current_time += burst_spacing_sec
                    requests_generated += 1
                
                next_burst_idx += 1
            
            else:
                # Poisson arrival (exponential inter-arrival time)
                if requests_generated < self.config.num_requests:
                    inter_arrival = np.random.exponential(1.0 / self.config.mean_qps)
                    current_time += inter_arrival
                    arrival_times.append(current_time)
                    requests_generated += 1
        
        return sorted(arrival_times[:self.config.num_requests])
    
    def save_workload(self, requests: List[Request], output_path: str):
        """Save workload to JSON file.
        
        Args:
            requests: List of Request objects
            output_path: Path to output JSON file
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dictionaries
        data = [req.to_dict() for req in requests]
        
        # Save with nice formatting
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        # Print summary
        num_triggers = sum(1 for req in requests if req.is_straggler_trigger)
        print(f"Saved workload to {output_path}")
        print(f"  Total requests: {len(requests)}")
        print(f"  Straggler triggers: {num_triggers} ({100*num_triggers/len(requests):.1f}%)")
        print(f"  Duration: ~{requests[-1].arrival_time:.1f}s")
    
    @staticmethod
    def load_workload(input_path: str) -> List[Request]:
        """Load workload from JSON file.
        
        Args:
            input_path: Path to workload JSON file
        
        Returns:
            List of Request objects
        """
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        return [Request.from_dict(req_dict) for req_dict in data]
