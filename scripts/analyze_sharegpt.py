"""
Download and analyze ShareGPT dataset to understand input/output distributions.

This script:
1. Downloads ShareGPT dataset
2. Analyzes input/output length distributions
3. Exports filtered dataset for experiments
"""

import json
import logging
from pathlib import Path
from typing import List, Dict
import numpy as np
from datasets import load_dataset

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def count_tokens(text: str) -> int:
    """Approximate token count using whitespace splitting.
    
    This is a rough approximation. For more accurate counts, we'd use
    a proper tokenizer, but this is sufficient for distribution analysis.
    """
    return len(text.split())


def analyze_sharegpt(max_samples: int = 10000, save_path: str = "data/sharegpt_analyzed.json"):
    """Download and analyze ShareGPT dataset."""
    
    logger.info("=" * 70)
    logger.info("ShareGPT Dataset Analysis")
    logger.info("=" * 70)
    
    # Download dataset
    logger.info("\n1. Downloading ShareGPT dataset...")
    logger.info("-" * 70)
    
    try:
        # Try multiple ShareGPT sources
        dataset = None
        sources = [
            "RyokoAI/ShareGPT52K",  # Popular alternative
            "shibing624/sharegpt_gpt4",  # Another option
        ]
        
        for source in sources:
            try:
                logger.info(f"  Trying source: {source}")
                dataset = load_dataset(source, split="train")
                logger.info(f"✓ Dataset downloaded from {source}: {len(dataset)} conversations")
                break
            except Exception as e:
                logger.warning(f"  Failed to load from {source}: {e}")
                continue
        
        if dataset is None:
            raise ValueError("All dataset sources failed")
            
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        return
    
    # Process conversations
    logger.info("\n2. Processing conversations...")
    logger.info("-" * 70)
    
    processed_samples = []
    input_lengths = []
    output_lengths = []
    
    for i, item in enumerate(dataset):
        if i >= max_samples:
            break
            
        try:
            conversations = item.get('conversations', [])
            
            # Extract first user message (input) and first assistant response (output)
            user_msg = None
            assistant_msg = None
            
            for conv in conversations:
                if conv.get('from') == 'human' and user_msg is None:
                    user_msg = conv.get('value', '')
                elif conv.get('from') == 'gpt' and assistant_msg is None:
                    assistant_msg = conv.get('value', '')
                
                if user_msg and assistant_msg:
                    break
            
            # Skip if we don't have both input and output
            if not user_msg or not assistant_msg:
                continue
            
            input_len = count_tokens(user_msg)
            output_len = count_tokens(assistant_msg)
            
            # Filter out extremely short or long samples
            if input_len < 5 or input_len > 500 or output_len < 10 or output_len > 500:
                continue
            
            processed_samples.append({
                'id': f"sharegpt_{i}",
                'input': user_msg,
                'output': assistant_msg,
                'input_length': input_len,
                'output_length': output_len
            })
            
            input_lengths.append(input_len)
            output_lengths.append(output_len)
            
        except Exception as e:
            logger.warning(f"Error processing sample {i}: {e}")
            continue
    
    logger.info(f"✓ Processed {len(processed_samples)} valid conversations")
    
    # Analyze distributions
    logger.info("\n3. Distribution Analysis")
    logger.info("=" * 70)
    
    if len(input_lengths) == 0:
        logger.error("No valid samples found!")
        return
    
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
    logger.info(f"  P25:      {np.percentile(input_arr, 25):.1f}")
    logger.info(f"  P50:      {np.percentile(input_arr, 50):.1f}")
    logger.info(f"  P75:      {np.percentile(input_arr, 75):.1f}")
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
    logger.info(f"  P25:      {np.percentile(output_arr, 25):.1f}")
    logger.info(f"  P50:      {np.percentile(output_arr, 50):.1f}")
    logger.info(f"  P75:      {np.percentile(output_arr, 75):.1f}")
    logger.info(f"  P95:      {np.percentile(output_arr, 95):.1f}")
    logger.info(f"  P99:      {np.percentile(output_arr, 99):.1f}")
    
    # Correlation analysis
    correlation = np.corrcoef(input_arr, output_arr)[0, 1]
    logger.info("\nCorrelation Analysis:")
    logger.info("-" * 70)
    logger.info(f"  Input-Output correlation: {correlation:.3f}")
    logger.info(f"  {'✓ Weak correlation' if abs(correlation) < 0.3 else '✗ Strong correlation'}")
    logger.info("  (Weak correlation is ideal for testing routing - shows input length")
    logger.info("   doesn't predict output length well, making input-only routing fail)")
    
    # Categorize by workload type
    logger.info("\n4. Workload Categorization")
    logger.info("=" * 70)
    
    short_input_short_output = sum((i < 50 and o < 50) for i, o in zip(input_lengths, output_lengths))
    short_input_long_output = sum((i < 50 and o >= 50) for i, o in zip(input_lengths, output_lengths))
    long_input_short_output = sum((i >= 50 and o < 50) for i, o in zip(input_lengths, output_lengths))
    long_input_long_output = sum((i >= 50 and o >= 50) for i, o in zip(input_lengths, output_lengths))
    
    total = len(input_lengths)
    logger.info(f"  Short input + Short output:  {short_input_short_output:4d} ({100*short_input_short_output/total:.1f}%)")
    logger.info(f"  Short input + Long output:   {short_input_long_output:4d} ({100*short_input_long_output/total:.1f}%)")
    logger.info(f"  Long input + Short output:   {long_input_short_output:4d} ({100*long_input_short_output/total:.1f}%)")
    logger.info(f"  Long input + Long output:    {long_input_long_output:4d} ({100*long_input_long_output/total:.1f}%)")
    
    # Save processed dataset
    logger.info("\n5. Saving processed dataset...")
    logger.info("-" * 70)
    
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        'metadata': {
            'total_samples': len(processed_samples),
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
        'samples': processed_samples
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    logger.info(f"✓ Saved {len(processed_samples)} samples to {output_path}")
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ ANALYSIS COMPLETE")
    logger.info("=" * 70)
    logger.info("\nNext steps:")
    logger.info("  1. Use this dataset for experiments")
    logger.info("  2. Compare input-only vs load-aware routing")
    logger.info("  3. Measure tail latency improvements (P95/P99 TBT)")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze ShareGPT dataset")
    parser.add_argument(
        '--max-samples',
        type=int,
        default=10000,
        help='Maximum number of samples to process (default: 10000)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/sharegpt_analyzed.json',
        help='Output path for processed dataset'
    )
    
    args = parser.parse_args()
    
    analyze_sharegpt(max_samples=args.max_samples, save_path=args.output)
