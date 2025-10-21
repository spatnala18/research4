"""Latency plotting utilities."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_latency_distribution(latencies, output_path):
    """Plot latency distribution."""
    plt.figure(figsize=(10, 6))
    sns.histplot(latencies)
    plt.title("Request Latency Distribution")
    plt.xlabel("Latency (ms)")
    plt.ylabel("Count")
    plt.savefig(output_path)
    plt.close()