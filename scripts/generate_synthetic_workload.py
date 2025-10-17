"""
Generate synthetic workload based on ShareGPT-like distributions.

Since we can't download the actual ShareGPT dataset due to disk quota,
we'll create synthetic conversations that match realistic distributions:
- Input lengths: 20-200 tokens (log-normal distribution)
- Output lengths: 30-300 tokens (log-normal distribution)
- Weak correlation between input/output (realistic scenario)
"""

import json
import logging
import random
from pathlib import Path
from typing import List, Dict
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def generate_text(num_tokens: int) -> str:
    """Generate dummy text with approximately num_tokens tokens."""
    words = [
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "up", "about", "into", "through", "during",
        "system", "model", "data", "process", "algorithm", "function", "method",
        "parameter", "value", "result", "analysis", "performance", "optimization",
        "learning", "training", "inference", "prediction", "classification",
        "neural", "network", "deep", "machine", "artificial", "intelligence",
        "computer", "software", "hardware", "application", "implementation"
    ]
    
    return " ".join(random.choices(words, k=num_tokens))


def generate_synthetic_workload(
    num_samples: int = 500,
    workload_type: str = "balanced",
    save_path: str = "data/synthetic_workload.json"
):
    """Generate synthetic workload matching ShareGPT-like distributions.
    
    Args:
        num_samples: Number of samples to generate
        workload_type: Type of workload
            - "balanced": Natural distribution (input: 20-150, output: 30-250)
            - "bimodal": 80% short outputs, 20% long outputs (tests routing under imbalance)
            - "output_heavy": More long outputs (tests decode cluster saturation)
        save_path: Path to save generated workload
    """
    
    logger.info("=" * 70)
    logger.info(f"Synthetic Workload Generation: {workload_type}")
    logger.info("=" * 70)
    
    random.seed(42)
    np.random.seed(42)
    
    samples = []
    input_lengths = []
    output_lengths = []
    
    logger.info(f"\n1. Generating {num_samples} samples...")
    logger.info("-" * 70)
    
    for i in range(num_samples):
        # Generate input length (log-normal: median ~60, tail to ~200)
        if workload_type == "balanced":
            input_len = int(np.random.lognormal(mean=4.0, sigma=0.5))
            input_len = np.clip(input_len, 20, 200)
        elif workload_type == "bimodal":
            input_len = int(np.random.lognormal(mean=3.8, sigma=0.4))
            input_len = np.clip(input_len, 15, 150)
        else:  # output_heavy
            # Shorter inputs with output-heavy workload
            input_len = int(np.random.lognormal(mean=3.5, sigma=0.4))
            input_len = np.clip(input_len, 15, 100)
        
        # Generate output length based on workload type
        if workload_type == "balanced":
            # Natural distribution: median ~80, tail to ~300
            output_len = int(np.random.lognormal(mean=4.3, sigma=0.6))
            output_len = np.clip(output_len, 30, 300)
            
        elif workload_type == "bimodal":
            # Bimodal: 80% short (20-50 tokens), 20% long (150-300 tokens)
            if random.random() < 0.8:
                output_len = random.randint(20, 50)
            else:
                output_len = random.randint(150, 300)
                
        else:  # output_heavy
            # More long outputs: median ~120, tail to ~350
            output_len = int(np.random.lognormal(mean=4.6, sigma=0.6))
            output_len = np.clip(output_len, 50, 350)
        
        # Generate dummy text
        input_text = generate_text(input_len)
        output_text = generate_text(output_len)
        
        samples.append({
            'id': f"synthetic_{workload_type}_{i:04d}",
            'input': input_text,
            'output': output_text,
            'input_length': int(input_len),
            'output_length': int(output_len),
            'workload_type': workload_type
        })
        
        input_lengths.append(input_len)
        output_lengths.append(output_len)
    
    logger.info(f"✓ Generated {len(samples)} samples")
    
    # Analyze distributions
    logger.info("\n2. Distribution Analysis")
    logger.info("=" * 70)
    
    input_arr = np.array(input_lengths)
    output_arr = np.array(output_lengths)
    
    logger.info("\nInput Length Distribution:")
    logger.info("-" * 70)
    logger.info(f"  Count:    {len(input_arr)}")
    logger.info(f"  Min:      {input_arr.min()}")
    logger.info(f"  Max:      {input_arr.max()}")
    logger.info(f"  Mean:     {input_arr.mean():.1f}")
    logger.info(f"  Median:   {np.median(input_arr):.1f}")
    logger.info(f"  Std:      {input_arr.std():.1f}")
    logger.info(f"  P50:      {np.percentile(input_arr, 50):.1f}")
    logger.info(f"  P95:      {np.percentile(input_arr, 95):.1f}")
    logger.info(f"  P99:      {np.percentile(input_arr, 99):.1f}")
    
    logger.info("\nOutput Length Distribution:")
    logger.info("-" * 70)
    logger.info(f"  Count:    {len(output_arr)}")
    logger.info(f"  Min:      {output_arr.min()}")
    logger.info(f"  Max:      {output_arr.max()}")
    logger.info(f"  Mean:     {output_arr.mean():.1f}")
    logger.info(f"  Median:   {np.median(output_arr):.1f}")
    logger.info(f"  Std:      {output_arr.std():.1f}")
    logger.info(f"  P50:      {np.percentile(output_arr, 50):.1f}")
    logger.info(f"  P95:      {np.percentile(output_arr, 95):.1f}")
    logger.info(f"  P99:      {np.percentile(output_arr, 99):.1f}")
    
    # Correlation analysis
    correlation = np.corrcoef(input_arr, output_arr)[0, 1]
    logger.info("\nCorrelation Analysis:")
    logger.info("-" * 70)
    logger.info(f"  Input-Output correlation: {correlation:.3f}")
    if abs(correlation) < 0.3:
        logger.info(f"  ✓ Weak correlation - ideal for testing routing!")
        logger.info("    (Input length doesn't predict output length well,")
        logger.info("     so input-only routing will perform poorly)")
    else:
        logger.info(f"  ⚠ Strong correlation - may not stress test routing")
    
    # Categorize samples
    logger.info("\n3. Workload Categorization")
    logger.info("=" * 70)
    
    input_threshold = np.median(input_arr)
    output_threshold = np.median(output_arr)
    
    short_input_short_output = sum((i < input_threshold and o < output_threshold) 
                                   for i, o in zip(input_lengths, output_lengths))
    short_input_long_output = sum((i < input_threshold and o >= output_threshold) 
                                  for i, o in zip(input_lengths, output_lengths))
    long_input_short_output = sum((i >= input_threshold and o < output_threshold) 
                                  for i, o in zip(input_lengths, output_lengths))
    long_input_long_output = sum((i >= input_threshold and o >= output_threshold) 
                                 for i, o in zip(input_lengths, output_lengths))
    
    total = len(input_lengths)
    logger.info(f"  Short input + Short output:  {short_input_short_output:4d} ({100*short_input_short_output/total:.1f}%)")
    logger.info(f"  Short input + Long output:   {short_input_long_output:4d} ({100*short_input_long_output/total:.1f}%)")
    logger.info(f"  Long input + Short output:   {long_input_short_output:4d} ({100*long_input_short_output/total:.1f}%)")
    logger.info(f"  Long input + Long output:    {long_input_long_output:4d} ({100*long_input_long_output/total:.1f}%)")
    
    if short_input_long_output > 0:
        logger.info("\n  ✓ Short input + Long output cases present!")
        logger.info("    These will expose the weakness of input-only routing:")
        logger.info("    - Input-only router sees 'short' and picks busy GPU")
        logger.info("    - Load-aware router sees 'long output' and avoids busy GPU")
        logger.info("    - Result: Load-aware has lower tail latency (P95/P99 TBT)")
    
    # Save workload
    logger.info("\n4. Saving workload...")
    logger.info("-" * 70)
    
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        'metadata': {
            'workload_type': workload_type,
            'total_samples': len(samples),
            'input_stats': {
                'min': int(input_arr.min()),
                'max': int(input_arr.max()),
                'mean': float(input_arr.mean()),
                'median': float(np.median(input_arr)),
                'std': float(input_arr.std()),
                'p50': float(np.percentile(input_arr, 50)),
                'p95': float(np.percentile(input_arr, 95)),
                'p99': float(np.percentile(input_arr, 99))
            },
            'output_stats': {
                'min': int(output_arr.min()),
                'max': int(output_arr.max()),
                'mean': float(output_arr.mean()),
                'median': float(np.median(output_arr)),
                'std': float(output_arr.std()),
                'p50': float(np.percentile(output_arr, 50)),
                'p95': float(np.percentile(output_arr, 95)),
                'p99': float(np.percentile(output_arr, 99))
            },
            'correlation': float(correlation)
        },
        'samples': samples
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    logger.info(f"✓ Saved {len(samples)} samples to {output_path}")
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ WORKLOAD GENERATION COMPLETE")
    logger.info("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic workload")
    parser.add_argument(
        '--num-samples',
        type=int,
        default=500,
        help='Number of samples to generate (default: 500)'
    )
    parser.add_argument(
        '--workload-type',
        type=str,
        choices=['balanced', 'bimodal', 'output_heavy'],
        default='balanced',
        help='Type of workload distribution'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/synthetic_workload.json',
        help='Output path for workload'
    )
    
    args = parser.parse_args()
    
    generate_synthetic_workload(
        num_samples=args.num_samples,
        workload_type=args.workload_type,
        save_path=args.output
    )
