# vLLM Disaggregated Serving (1P1D)

This project implements a disaggregated serving system using vLLM, configured with one Prefill instance and one Decode instance coordinated by a custom proxy.

## This branch deals with benchmarking and proving our hypothesis right. Please refer to "rescue-mechanism" branch to reproduce the results regarding request migration. 


## Prerequisites

*   **OS**: Linux
*   **Hardware**: NVIDIA GPUs (Minimum 2 GPUs required: 1 for Prefill, 1 for Decode)
*   **Software**: 
    *   Conda (Miniconda or Anaconda)
    *   Docker & Docker Compose (optional, for monitoring)

## Installation & Setup

1.  **Clone the repository**
    ```bash
    git clone <repository_url>
    cd research4
    ```

2.  **Set up the Environment**
    Create a new Conda environment and install the required dependencies.
    ```bash
    conda create -n vllm_disagg python=3.10
    conda activate vllm_disagg
    pip install -r requirements.txt
    ```

3.  **Configure Startup Script**
    The `startup.sh` script contains hardcoded paths that must be updated for your environment.
    
    Open `startup.sh` and edit the following lines:
    *   `CONDA_ENV`: Set this to the path of your active conda environment.
        *   You can find this by running: `echo $CONDA_PREFIX`
    *   `HF_CACHE_ROOT`: Set this to your desired HuggingFace cache directory.

## Usage

### Starting the System
To launch the Proxy, Prefill, and Decode servers:

```bash
./startup.sh
```

*   The script will automatically launch processes on GPU 0 (Prefill) and GPU 1 (Decode).
*   It waits until all services (Proxy, Prefill, Decode) are fully initialized and listening on their respective ports.
*   **Custom Model**: You can specify a different model using the `MODEL` environment variable:
    ```bash
    MODEL=facebook/opt-125m ./startup.sh
    ```

### Stopping the System
To terminate all running processes and free up network ports:

```bash
./cleanup.sh
```

## Benchmarking

Use the provided script to generate a mixed workload (steady small requests + rare long requests) to test the system.

```bash
./scripts/mixed_vllm_load.sh
```

**Common Options:**
*   `--duration`: Duration of the test in seconds (default: 100).
*   `--rps-small`: Requests per second for the small/steady load.
*   `--rps-long`: Requests per second for the long/straggler load.

Example:
```bash
./scripts/mixed_vllm_load.sh --duration 60 --rps-small 20 --rps-long 0.2
```

## Monitoring (Prometheus & Grafana)

To enable metrics collection and visualization:

1.  Navigate to the monitoring directory:
    ```bash
    cd prometheus_grafana
    ```

2.  Start the monitoring stack:
    ```bash
    ./start_monitoring.sh
    ```
    *   This requires Docker and Docker Compose.
    *   It starts Prometheus (metrics collection) and Grafana (visualization).

3.  **Access Grafana**: Open your browser and navigate to the port specified in the output (usually `http://localhost:3000`).

4. Port forwarding on local machine
eg.

```
(base) adityapandit@ipsec-10-2-0-201 ~ %  ssh -L 3000:atl1-1-03-011-23-0:3000 \
    -L 9090:atl1-1-03-011-23-0:9090 \
    apandit63@login-ice.pace.gatech.edu
apandit63@login-ice.pace.gatech.edu's password: 
Last failed login: Mon Nov 24 11:33:29 EST 2025 from 128.61.69.203 on ssh:notty
There was 1 failed login attempt since the last successful login.
Terms of Use

This computer system is the property of Georgia Institute of
Technology.  Any user of this system must comply with all Institute
and Board of Regents policies, including the Acceptable Use
Policy (AUP), Data Privacy Policy (DPP) and Cyber Security
Policy (CSP), see http://b.gatech.edu/it-policies.  Users should
have no expectation of privacy, as any and all files on this system
may be intercepted, monitored, copied, inspected, and/or disclosed to
authorized personnel in order to meet institute obligations.

By using this system, I acknowledge and consent to these terms.

Software or services appearing on the State of Georgia's Prohibited 
Software & Services list may not be used on this computer system. 
This includes DeepSeek and Qwen (an Alibaba product). 
The full list may be found at
https://gta-psg.georgia.gov/psg/prohibited-software-services-ss-22-002.

#######################################
# Welcome to GT Instructional Cluster #
#######################################

If you require assistance with this system, please contact your
course instructor or teaching assistant (TA).
(base) [apandit63@login-ice-4 ~]$

5. Access http://localhost:3000 on local machine
6. Import dashboard in grafana, select add new and upload prometheus_grafana/grafana_pd.json
7. Select datasource as http://localhost:9090
