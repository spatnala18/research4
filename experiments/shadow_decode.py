"""Shadow decode experiment."""

from src.checkpoint.shadow_launcher import ShadowLauncher
from src.checkpoint.kv_manager import KVManager
from src.workload.generator import WorkloadGenerator

def run_shadow_decode():
    """Run shadow decode experiment."""
    kv_manager = KVManager()
    launcher = ShadowLauncher(kv_manager)
    
    # Implementation
    raise NotImplementedError

if __name__ == "__main__":
    run_shadow_decode()