"""Straggler injection."""

class StragglerInjector:
    def __init__(self, probability):
        self.probability = probability
        
    def inject_straggler(self, instance_id):
        """Inject straggler behavior into instance."""
        raise NotImplementedError