#!/bin/bash

# Run all experiments
echo "Running baseline experiment..."
python experiments/baseline.py

echo "Running shadow decode experiment..."
python experiments/shadow_decode.py

echo "Running ablation studies..."
python experiments/ablation.py

# Compute metrics
echo "Computing metrics..."
python analysis/compute_metrics.py

echo "Experiments completed"