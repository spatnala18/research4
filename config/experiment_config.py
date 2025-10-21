"""Experiment parameters configuration."""

# Experiment parameters
EXPERIMENT_CONFIG = {
    "num_requests": 1000,
    "batch_size": 32,
    "sequence_length": 128,
    "num_instances": 4,
    "straggler_probability": 0.1,
    "checkpoint_interval": 100,
}