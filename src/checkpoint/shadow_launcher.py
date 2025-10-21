"""Shadow decode launcher."""

class ShadowLauncher:
    def __init__(self, kv_manager):
        self.kv_manager = kv_manager
        
    def launch_shadow(self, instance_id):
        """Launch shadow decoder for an instance."""
        raise NotImplementedError