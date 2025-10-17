#!/bin/bash
# Run disaggregated system test with proper environment

cd /home/hice1/spatnala8/scratch/llm_inference

# Activate venv
source .venv/bin/activate

# Run test
python experiments/disaggregated/test_basic.py
