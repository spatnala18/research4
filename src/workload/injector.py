"""
Load injector to create GPU contention on primary decode instance.

Starts a small vLLM instance (opt-125m) on the same GPU as primary decode
and sends continuous traffic to create resource competition.
"""

import subprocess
import time
import asyncio
import requests
from typing import Optional
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.common.utils import setup_logging

logger = setup_logging(__name__)


class LoadInjector:
    """Manages load injector vLLM instance and traffic generation."""
    
    def __init__(self, gpu_id: int = 1, port: int = 9999):
        """Initialize injector controller.
        
        Args:
            gpu_id: GPU to run injector on (should match primary decode)
            port: Port for injector vLLM instance
        """
        self.gpu_id = gpu_id
        self.port = port
        self.vllm_process: Optional[subprocess.Popen] = None
        self.traffic_task: Optional[asyncio.Task] = None
        self.is_running = False
    
    def start(self, preset: str = "medium", log_dir: str = "logs/injector"):
        """Start injector vLLM instance.
        
        Args:
            preset: Intensity preset ("medium" or "heavy")
            log_dir: Directory for logs
        """
        if self.is_running:
            logger.warning("Injector already running")
            return
        
        # Load preset configuration
        presets = {
            "medium": {
                "model": "facebook/opt-125m",
                "gpu_memory_utilization": 0.25,
                "max_num_seqs": 64,
                "qps": 8,
                "prompt_tokens": 50,
                "max_tokens": 15
            },
            "heavy": {
                "model": "facebook/opt-125m",
                "gpu_memory_utilization": 0.30,
                "max_num_seqs": 128,
                "qps": 15,
                "prompt_tokens": 100,
                "max_tokens": 25
            }
        }
        
        if preset not in presets:
            raise ValueError(f"Unknown preset: {preset}. Use 'medium' or 'heavy'")
        
        config = presets[preset]
        self.traffic_config = config  # Save for traffic generation
        
        # Create log directory
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_file = Path(log_dir) / "injector.log"
        
        # Build vLLM command
        import os
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", config["model"],
            "--port", str(self.port),
            "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
            "--max-num-seqs", str(config["max_num_seqs"]),
            "--disable-log-stats",  # Reduce noise
            "--enforce-eager",  # Faster startup, no cudagraph
            "--max-model-len", "512",  # Small context for injector
        ]
        
        # Set CUDA_VISIBLE_DEVICES to target GPU and copy current environment
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        
        logger.info(f"Starting injector ({preset} preset) on GPU {self.gpu_id}, port {self.port}")
        logger.info(f"Command: {' '.join(cmd)}")
        
        # Start vLLM instance
        with open(log_file, 'w') as f:
            self.vllm_process = subprocess.Popen(
                cmd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=str(Path(__file__).parent.parent.parent)  # Run from project root
            )
        
        # Wait for ready
        if not self._wait_for_ready(timeout=180):
            self.stop()
            raise RuntimeError("Injector failed to start")
        
        self.is_running = True
        logger.info(f"✓ Injector started (PID: {self.vllm_process.pid})")
    
    def _wait_for_ready(self, timeout: int = 240) -> bool:
        """Wait for injector to be ready.
        
        Args:
            timeout: Maximum wait time in seconds (default 4 minutes for model loading)
        
        Returns:
            True if ready, False if timeout
        """
        url = f"http://localhost:{self.port}/health"
        elapsed = 0
        last_log = 0
        
        logger.info(f"Waiting for injector to be ready at {url}...")
        
        while elapsed < timeout:
            try:
                response = requests.get(url, timeout=2)
                if response.status_code == 200:
                    logger.info(f"✓ Injector ready after {elapsed}s")
                    return True
            except requests.RequestException:
                pass
            
            # Log progress every 15 seconds
            if elapsed - last_log >= 15:
                logger.info(f"Still waiting... ({elapsed}/{timeout}s)")
                last_log = elapsed
            
            time.sleep(3)
            elapsed += 3
        
        logger.error(f"Injector failed to start after {timeout}s")
        return False
    
    async def start_traffic(self, duration: Optional[int] = None):
        """Start sending continuous traffic to injector.
        
        Args:
            duration: How long to run traffic (seconds). None = run indefinitely
        """
        if not self.is_running:
            raise RuntimeError("Injector not started. Call start() first")
        
        logger.info(f"Starting injector traffic (QPS: {self.traffic_config['qps']})")
        
        self.traffic_task = asyncio.create_task(
            self._traffic_loop(duration)
        )
    
    async def _traffic_loop(self, duration: Optional[int]):
        """Internal traffic generation loop."""
        from openai import AsyncOpenAI
        
        client = AsyncOpenAI(
            base_url=f"http://localhost:{self.port}/v1",
            api_key="EMPTY"
        )
        
        qps = self.traffic_config['qps']
        prompt_tokens = self.traffic_config['prompt_tokens']
        max_tokens = self.traffic_config['max_tokens']
        interval = 1.0 / qps
        
        # Generate dummy prompt
        dummy_prompt = "hello world " * (prompt_tokens // 2)
        
        start_time = time.time()
        request_count = 0
        
        try:
            while True:
                # Check duration limit
                if duration and (time.time() - start_time) > duration:
                    break
                
                # Send request (fire and forget)
                try:
                    await client.completions.create(
                        model=self.traffic_config["model"],
                        prompt=dummy_prompt,
                        max_tokens=max_tokens,
                        timeout=30
                    )
                    request_count += 1
                except Exception as e:
                    logger.debug(f"Injector request failed: {e}")
                
                # Wait before next request
                await asyncio.sleep(interval)
        
        except asyncio.CancelledError:
            logger.info(f"Traffic stopped (sent {request_count} requests)")
    
    def stop_traffic(self):
        """Stop traffic generation."""
        if self.traffic_task and not self.traffic_task.done():
            self.traffic_task.cancel()
            logger.info("Stopped injector traffic")
    
    def stop(self):
        """Stop injector instance and traffic."""
        self.stop_traffic()
        
        if self.vllm_process:
            logger.info("Stopping injector vLLM instance")
            self.vllm_process.terminate()
            try:
                self.vllm_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning("Injector didn't stop gracefully, killing")
                self.vllm_process.kill()
            
            self.vllm_process = None
        
        self.is_running = False
        logger.info("✓ Injector stopped")
