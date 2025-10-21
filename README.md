# Research Project

This project implements a distributed system for efficient large language model inference using vLLM.

## Project Structure

- `config/`: Configuration files for vLLM and experiments
- `src/`: Main source code
  - `orchestrator/`: Orchestration and straggler detection (Person A)
  - `checkpoint/`: Checkpoint management (Person B)
  - `workload/`: Workload generation and injection (Person B)
  - `common/`: Shared utilities and interfaces
- `experiments/`: Experiment scripts
- `analysis/`: Analysis and visualization scripts
- `scripts/`: Utility scripts
- `tests/`: Unit tests

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

See `scripts/run_experiments.sh` for details on running experiments.

## Team

- Person A: Orchestration and metrics
- Person B: Checkpoint management and workload generation