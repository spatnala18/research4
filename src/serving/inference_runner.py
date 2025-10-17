"""
Main inference runner - production-grade batch inference with monitoring.

Usage:
    python -m src.serving.inference_runner --config configs/inference_config.yaml
    python -m src.serving.inference_runner --model gpt2 --prompts "Hello" "World"
"""

import argparse
import logging
import sys
import time
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import yaml

from src.serving.vllm_engine import VLLMEngine, InferenceResult
from src.monitoring.gpu_monitor import GPUMonitor


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class InferenceRunner:
    """
    Production inference runner with monitoring and metrics export.
    
    Workflow:
    1. Load config and validate
    2. Initialize GPU monitor
    3. Load vLLM model
    4. Run inference with monitoring
    5. Export results and metrics
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize runner with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = None
        
        # Initialize components
        self.gpu_monitor = None
        self.engine = None

    def setup_output_dir(self):
        """Create output directory for this run."""
        base_dir = Path(self.config.get("output_dir", "experiments/runs"))
        self.output_dir = base_dir / self.run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {self.output_dir}")

    def load_prompts(self) -> List[str]:
        """Load prompts from config (file or inline)."""
        prompts_config = self.config.get("prompts", {})
        
        # Check for prompts file
        if "file" in prompts_config:
            prompts_file = Path(prompts_config["file"])
            if prompts_file.exists():
                logger.info(f"Loading prompts from {prompts_file}")
                with open(prompts_file) as f:
                    prompts = [line.strip() for line in f if line.strip()]
                logger.info(f"Loaded {len(prompts)} prompts")
                return prompts
            else:
                logger.warning(f"Prompts file not found: {prompts_file}")
        
        # Check for inline prompts
        if "inline" in prompts_config:
            prompts = prompts_config["inline"]
            logger.info(f"Using {len(prompts)} inline prompts")
            return prompts
        
        # Default test prompts
        logger.warning("No prompts specified, using defaults")
        return ["Hello!", "What is 2+2?", "Tell me a joke."]

    def run(self):
        """Execute the full inference pipeline."""
        logger.info("=" * 80)
        logger.info(f"Starting inference run: {self.run_id}")
        logger.info("=" * 80)
        
        # Setup
        self.setup_output_dir()
        
        # Save config
        config_file = self.output_dir / "config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(self.config, f, indent=2)
        logger.info(f"Saved config to {config_file}")
        
        # Initialize GPU monitor
        logger.info("\n--- GPU Initialization ---")
        gpu_config = self.config.get("monitoring", {}).get("gpu", {})
        gpu_ids = gpu_config.get("gpu_ids", None)
        self.gpu_monitor = GPUMonitor(gpu_ids=gpu_ids)
        
        # Baseline GPU snapshot
        logger.info("Baseline GPU state:")
        baseline_metrics = self.gpu_monitor.snapshot("baseline")
        self.gpu_monitor.print_metrics(baseline_metrics)
        
        # Initialize vLLM engine
        logger.info("\n--- Model Loading ---")
        model_config = self.config["model"]
        self.engine = VLLMEngine(
            model_name=model_config["name"],
            gpu_memory_utilization=model_config.get("gpu_memory_utilization", 0.9),
            tensor_parallel_size=model_config.get("tensor_parallel_size", 1),
            trust_remote_code=model_config.get("trust_remote_code", True),
            dtype=model_config.get("dtype", "auto"),
            enforce_eager=model_config.get("enforce_eager", False),
            max_model_len=model_config.get("max_model_len", None),
        )
        
        # Load model
        load_time = self.engine.load_model(warmup=model_config.get("warmup", True))
        
        # Post-load GPU snapshot
        logger.info("\nGPU state after model load:")
        postload_metrics = self.gpu_monitor.snapshot("post_load")
        self.gpu_monitor.print_metrics(postload_metrics)
        
        # Load prompts
        logger.info("\n--- Prompts ---")
        prompts = self.load_prompts()
        logger.info(f"Prompts to process: {len(prompts)}")
        for i, prompt in enumerate(prompts[:5], 1):  # Show first 5
            logger.info(f"  {i}. {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
        if len(prompts) > 5:
            logger.info(f"  ... and {len(prompts) - 5} more")
        
        # Run inference with monitoring
        logger.info("\n--- Inference ---")
        sampling_config = self.config.get("sampling", {})
        
        # Start background GPU monitoring
        monitor_interval = gpu_config.get("monitor_interval", 0.5)
        self.gpu_monitor.start_background(interval=monitor_interval)
        
        try:
            inference_start = time.time()
            
            results = self.engine.generate(
                prompts=prompts,
                temperature=sampling_config.get("temperature", 0.7),
                max_tokens=sampling_config.get("max_tokens", 100),
                top_p=sampling_config.get("top_p", 0.9),
                top_k=sampling_config.get("top_k", -1),
            )
            
            inference_time = time.time() - inference_start
            
        finally:
            # Stop monitoring
            gpu_history = self.gpu_monitor.stop_background()
        
        # Post-inference GPU snapshot
        logger.info("\nGPU state after inference:")
        postinf_metrics = self.gpu_monitor.snapshot("post_inference")
        self.gpu_monitor.print_metrics(postinf_metrics)
        
        # Print results
        logger.info("\n--- Results ---")
        for i, result in enumerate(results, 1):
            logger.info(f"\nResult {i}:")
            logger.info(f"  Prompt: {result.prompt[:80]}{'...' if len(result.prompt) > 80 else ''}")
            logger.info(f"  Generated: {result.generated_text[:200]}{'...' if len(result.generated_text) > 200 else ''}")
            logger.info(f"  Tokens: {result.num_prompt_tokens} prompt + {result.num_generated_tokens} generated")
            logger.info(f"  Latency: {result.latency_ms:.2f}ms | Throughput: {result.tokens_per_second:.1f} tok/s")
        
        # Print statistics
        logger.info("\n--- Statistics ---")
        self.engine.print_stats()
        logger.info(f"\nTotal inference time: {inference_time:.2f}s")
        logger.info(f"GPU monitoring samples: {len(gpu_history)}")
        
        # Export results
        logger.info("\n--- Exporting Results ---")
        self.export_results(results, gpu_history)
        
        logger.info("\n" + "=" * 80)
        logger.info(f"✅ Run completed: {self.run_id}")
        logger.info(f"📁 Results saved to: {self.output_dir}")
        logger.info("=" * 80)

    def export_results(self, results: List[InferenceResult], gpu_history: List):
        """Export all results and metrics to files."""
        
        # 1. Inference results (JSON)
        results_file = self.output_dir / "results.json"
        results_data = [r.to_dict() for r in results]
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        logger.info(f"Saved results to {results_file}")
        
        # 2. Engine statistics (JSON)
        stats_file = self.output_dir / "stats.json"
        stats_data = self.engine.get_stats().to_dict()
        with open(stats_file, 'w') as f:
            json.dump(stats_data, f, indent=2)
        logger.info(f"Saved stats to {stats_file}")
        
        # 3. GPU snapshots (JSON)
        snapshots_file = self.output_dir / "gpu_snapshots.json"
        snapshots_data = {}
        for label, metrics in self.gpu_monitor.get_snapshots().items():
            snapshots_data[label] = [m.to_dict() for m in metrics]
        with open(snapshots_file, 'w') as f:
            json.dump(snapshots_data, f, indent=2)
        logger.info(f"Saved GPU snapshots to {snapshots_file}")
        
        # 4. GPU monitoring history (JSON)
        if gpu_history:
            history_file = self.output_dir / "gpu_history.json"
            history_data = []
            for sample in gpu_history:
                history_data.append([m.to_dict() for m in sample])
            with open(history_file, 'w') as f:
                json.dump(history_data, f, indent=2)
            logger.info(f"Saved GPU history to {history_file} ({len(gpu_history)} samples)")
        
        # 5. Human-readable summary (TXT)
        summary_file = self.output_dir / "summary.txt"
        with open(summary_file, 'w') as f:
            f.write(f"Inference Run Summary\n")
            f.write(f"{'=' * 80}\n\n")
            f.write(f"Run ID: {self.run_id}\n")
            f.write(f"Model: {self.config['model']['name']}\n")
            f.write(f"Prompts: {len(results)}\n\n")
            
            f.write(f"Results:\n")
            for i, result in enumerate(results, 1):
                f.write(f"\n{i}. Prompt: {result.prompt}\n")
                f.write(f"   Generated: {result.generated_text}\n")
                f.write(f"   Latency: {result.latency_ms:.2f}ms | {result.tokens_per_second:.1f} tok/s\n")
            
            f.write(f"\n\nStatistics:\n")
            stats = self.engine.get_stats()
            f.write(f"  Total requests: {stats.total_requests}\n")
            f.write(f"  Avg latency: {stats.avg_latency_ms:.2f}ms\n")
            f.write(f"  Avg throughput: {stats.avg_throughput_tps:.1f} tok/s\n")
        
        logger.info(f"Saved summary to {summary_file}")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded config from {config_path}")
    return config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run vLLM inference with monitoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use config file
  python -m src.serving.inference_runner --config configs/inference_config.yaml
  
  # Quick test with CLI args
  python -m src.serving.inference_runner --model gpt2 --prompts "Hello" "World"
        """
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML config file"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model name (overrides config)"
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        help="Inline prompts (overrides config)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Max tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--gpu-mem",
        type=float,
        help="GPU memory utilization (0.0-1.0)"
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Load or build config
    if args.config:
        config = load_config(args.config)
    else:
        # Build minimal config from args
        if not args.model:
            logger.error("Either --config or --model must be specified")
            sys.exit(1)
        
        config = {
            "model": {
                "name": args.model,
                "gpu_memory_utilization": args.gpu_mem or 0.9,
                "tensor_parallel_size": 1,
                "trust_remote_code": True,
                "warmup": True,
            },
            "sampling": {
                "temperature": args.temperature or 0.7,
                "max_tokens": args.max_tokens or 100,
                "top_p": 0.9,
            },
            "prompts": {
                "inline": args.prompts or ["Hello!", "What is AI?"]
            },
            "monitoring": {
                "gpu": {
                    "monitor_interval": 0.5
                }
            },
            "output_dir": "experiments/runs"
        }
    
    # Override config with CLI args
    if args.model:
        config["model"]["name"] = args.model
    if args.prompts:
        config["prompts"] = {"inline": args.prompts}
    if args.max_tokens:
        config.setdefault("sampling", {})["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        config.setdefault("sampling", {})["temperature"] = args.temperature
    if args.gpu_mem:
        config["model"]["gpu_memory_utilization"] = args.gpu_mem
    
    # Run inference
    try:
        runner = InferenceRunner(config)
        runner.run()
    except KeyboardInterrupt:
        logger.info("\n\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"❌ Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
