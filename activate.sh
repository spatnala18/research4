#!/bin/bash
# Activation script for research4 project
# Usage: source activate.sh

# Activate virtual environment
source venv/bin/activate

# Set HuggingFace token
export HF_TOKEN=YOUR_HF_TOKEN_HERE

# Set project root
export PROJECT_ROOT=$(pwd)

echo "✓ Virtual environment activated"
echo "✓ HF_TOKEN set"
echo "✓ PROJECT_ROOT: $PROJECT_ROOT"
echo ""
echo "Ready to run experiments!"
