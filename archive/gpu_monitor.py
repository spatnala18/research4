#!/usr/bin/env python3
"""
GPU Monitor for PD-Disaggregated vLLM System

Monitors GPU metrics for each vLLM instance:
- GPU utilization (%)
- Temperature (°C)
- Memory usage (total, used, free)
- Running processes

Saves time-series data and generates analysis of spikes and patterns.
"""

import subprocess
import time
import json
import argparse
from datetime import datetime
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import xml.etree.ElementTree as ET


@dataclass
class GPUSnapshot:
    """Single GPU measurement snapshot"""
    timestamp: float
    datetime_str: str
    gpu_id: int
    gpu_name: str
    utilization_percent: float
    temperature_celsius: float
    memory_total_mb: float
    memory_used_mb: float
    memory_free_mb: float
    memory_util_percent: float
    power_draw_w: float
    power_limit_w: float
    processes: List[Dict[str, Any]]


class GPUMonitor:
    """Monitor GPU metrics over time"""
    
    def __init__(self, gpu_ids: List[int], sample_interval: float = 1.0):
        """
        Args:
            gpu_ids: List of GPU IDs to monitor (e.g., [0, 1, 2] for Decode-A, Decode-B, Prefill)
            sample_interval: Time between samples in seconds
        """
        self.gpu_ids = gpu_ids
        self.sample_interval = sample_interval
        self.snapshots: List[GPUSnapshot] = []
        
        # GPU to vLLM instance mapping
        self.gpu_names = {
            0: "Decode-A",
            1: "Decode-B", 
            2: "Prefill"
        }
    
    def query_gpu_stats(self) -> str:
        """Query nvidia-smi for GPU stats in XML format"""
        try:
            result = subprocess.run(
                ['nvidia-smi', '-q', '-x'],
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout
        except subprocess.CalledProcessError as e:
            print(f"Error querying nvidia-smi: {e}")
            return ""
    
    def parse_gpu_data(self, xml_data: str) -> List[GPUSnapshot]:
        """Parse nvidia-smi XML output"""
        snapshots = []
        
        try:
            root = ET.fromstring(xml_data)
            timestamp = time.time()
            datetime_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            
            for gpu in root.findall('gpu'):
                # Get GPU ID
                minor_number = gpu.find('minor_number')
                if minor_number is None:
                    continue
                gpu_id = int(minor_number.text)
                
                # Only monitor specified GPUs
                if gpu_id not in self.gpu_ids:
                    continue
                
                # GPU name
                product_name = gpu.find('product_name')
                gpu_name = product_name.text if product_name is not None else "Unknown"
                
                # Utilization
                utilization = gpu.find('utilization')
                gpu_util = utilization.find('gpu_util') if utilization is not None else None
                util_percent = float(gpu_util.text.replace('%', '').strip()) if gpu_util is not None and gpu_util.text else 0.0
                
                # Temperature
                temperature = gpu.find('temperature')
                gpu_temp = temperature.find('gpu_temp') if temperature is not None else None
                temp_celsius = float(gpu_temp.text.replace('C', '').strip()) if gpu_temp is not None and gpu_temp.text else 0.0
                
                # Memory
                fb_memory = gpu.find('fb_memory_usage')
                if fb_memory is not None:
                    total_mb = float(fb_memory.find('total').text.replace('MiB', '').strip())
                    used_mb = float(fb_memory.find('used').text.replace('MiB', '').strip())
                    free_mb = float(fb_memory.find('free').text.replace('MiB', '').strip())
                    memory_util_percent = (used_mb / total_mb * 100) if total_mb > 0 else 0.0
                else:
                    total_mb = used_mb = free_mb = memory_util_percent = 0.0
                
                # Power
                power_readings = gpu.find('gpu_power_readings')
                if power_readings is not None:
                    power_draw = power_readings.find('power_draw')
                    power_limit = power_readings.find('max_power_limit')
                    power_draw_w = float(power_draw.text.replace('W', '').strip()) if power_draw is not None and power_draw.text else 0.0
                    power_limit_w = float(power_limit.text.replace('W', '').strip()) if power_limit is not None and power_limit.text else 0.0
                else:
                    power_draw_w = power_limit_w = 0.0
                
                # Processes
                processes = []
                processes_info = gpu.find('processes')
                if processes_info is not None:
                    for proc in processes_info.findall('process_info'):
                        pid = proc.find('pid')
                        process_name = proc.find('process_name')
                        used_memory = proc.find('used_memory')
                        
                        if pid is not None and process_name is not None:
                            proc_dict = {
                                'pid': int(pid.text),
                                'name': process_name.text,
                                'memory_mb': float(used_memory.text.replace('MiB', '').strip()) if used_memory is not None and used_memory.text else 0.0
                            }
                            processes.append(proc_dict)
                
                snapshot = GPUSnapshot(
                    timestamp=timestamp,
                    datetime_str=datetime_str,
                    gpu_id=gpu_id,
                    gpu_name=gpu_name,
                    utilization_percent=util_percent,
                    temperature_celsius=temp_celsius,
                    memory_total_mb=total_mb,
                    memory_used_mb=used_mb,
                    memory_free_mb=free_mb,
                    memory_util_percent=memory_util_percent,
                    power_draw_w=power_draw_w,
                    power_limit_w=power_limit_w,
                    processes=processes
                )
                snapshots.append(snapshot)
        
        except ET.ParseError as e:
            print(f"Error parsing XML: {e}")
        
        return snapshots
    
    def collect_sample(self):
        """Collect a single sample from all GPUs"""
        xml_data = self.query_gpu_stats()
        if xml_data:
            snapshots = self.parse_gpu_data(xml_data)
            self.snapshots.extend(snapshots)
            return snapshots
        return []
    
    def monitor(self, duration: float):
        """
        Monitor GPUs for specified duration
        
        Args:
            duration: Monitoring duration in seconds
        """
        print(f"Starting GPU monitoring for {duration}s (sample interval: {self.sample_interval}s)")
        print(f"Monitoring GPUs: {self.gpu_ids}")
        gpu_mapping = ', '.join([f'GPU-{gid}={self.gpu_names.get(gid, f"GPU-{gid}")}' for gid in self.gpu_ids])
        print(f"GPU mapping: {gpu_mapping}")
        print("-" * 80)
        
        start_time = time.time()
        sample_count = 0
        
        try:
            while (time.time() - start_time) < duration:
                sample_start = time.time()
                snapshots = self.collect_sample()
                
                # Print real-time summary
                if snapshots:
                    sample_count += 1
                    elapsed = time.time() - start_time
                    print(f"\n[Sample {sample_count} @ {elapsed:.1f}s]")
                    for snap in snapshots:
                        instance_name = self.gpu_names.get(snap.gpu_id, f"GPU-{snap.gpu_id}")
                        print(f"  {instance_name} (GPU-{snap.gpu_id}): "
                              f"Util={snap.utilization_percent:.1f}% | "
                              f"Temp={snap.temperature_celsius:.1f}°C | "
                              f"Mem={snap.memory_used_mb:.0f}/{snap.memory_total_mb:.0f}MB ({snap.memory_util_percent:.1f}%) | "
                              f"Power={snap.power_draw_w:.1f}W | "
                              f"Procs={len(snap.processes)}")
                
                # Sleep for remainder of interval
                elapsed_sample = time.time() - sample_start
                sleep_time = max(0, self.sample_interval - elapsed_sample)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        
        except KeyboardInterrupt:
            print("\n\nMonitoring interrupted by user")
        
        print(f"\n{'='*80}")
        print(f"Monitoring complete: {sample_count} samples collected over {time.time() - start_time:.1f}s")
    
    def save_data(self, filename: str):
        """Save collected data to JSON file"""
        data = {
            'gpu_ids': self.gpu_ids,
            'gpu_names': self.gpu_names,
            'sample_interval': self.sample_interval,
            'total_samples': len(self.snapshots),
            'snapshots': [asdict(s) for s in self.snapshots]
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\nData saved to: {filename}")
    
    def analyze_and_report(self):
        """Analyze collected data and generate report"""
        if not self.snapshots:
            print("No data to analyze")
            return
        
        print(f"\n{'='*80}")
        print("GPU MONITORING ANALYSIS")
        print('='*80)
        
        # Group snapshots by GPU
        gpu_data = {}
        for snap in self.snapshots:
            if snap.gpu_id not in gpu_data:
                gpu_data[snap.gpu_id] = []
            gpu_data[snap.gpu_id].append(snap)
        
        # Analyze each GPU
        for gpu_id in sorted(gpu_data.keys()):
            snapshots = gpu_data[gpu_id]
            instance_name = self.gpu_names.get(gpu_id, f"GPU-{gpu_id}")
            
            print(f"\n{instance_name} (GPU-{gpu_id})")
            print("-" * 80)
            
            # Calculate statistics
            utils = [s.utilization_percent for s in snapshots]
            temps = [s.temperature_celsius for s in snapshots]
            mem_used = [s.memory_used_mb for s in snapshots]
            mem_util = [s.memory_util_percent for s in snapshots]
            power = [s.power_draw_w for s in snapshots]
            
            print(f"\n  Utilization:")
            print(f"    Min:  {min(utils):.1f}%")
            print(f"    Max:  {max(utils):.1f}%")
            print(f"    Avg:  {sum(utils)/len(utils):.1f}%")
            print(f"    Std:  {self._std(utils):.1f}%")
            
            print(f"\n  Temperature:")
            print(f"    Min:  {min(temps):.1f}°C")
            print(f"    Max:  {max(temps):.1f}°C")
            print(f"    Avg:  {sum(temps)/len(temps):.1f}°C")
            
            print(f"\n  Memory:")
            print(f"    Total:     {snapshots[0].memory_total_mb:.0f} MB")
            print(f"    Used Min:  {min(mem_used):.0f} MB ({min(mem_util):.1f}%)")
            print(f"    Used Max:  {max(mem_used):.0f} MB ({max(mem_util):.1f}%)")
            print(f"    Used Avg:  {sum(mem_used)/len(mem_used):.0f} MB ({sum(mem_util)/len(mem_util):.1f}%)")
            
            print(f"\n  Power:")
            print(f"    Min:  {min(power):.1f}W")
            print(f"    Max:  {max(power):.1f}W")
            print(f"    Avg:  {sum(power)/len(power):.1f}W")
            print(f"    Limit: {snapshots[0].power_limit_w:.1f}W")
            
            # Detect spikes (values > mean + 2*std)
            util_mean = sum(utils) / len(utils)
            util_std = self._std(utils)
            util_threshold = util_mean + 2 * util_std
            util_spikes = [(i, u) for i, u in enumerate(utils) if u > util_threshold]
            
            mem_mean = sum(mem_util) / len(mem_util)
            mem_std = self._std(mem_util)
            mem_threshold = mem_mean + 2 * mem_std
            mem_spikes = [(i, m) for i, m in enumerate(mem_util) if m > mem_threshold]
            
            if util_spikes or mem_spikes:
                print(f"\n  ⚠️  SPIKES DETECTED:")
                if util_spikes:
                    print(f"    Utilization spikes (>{util_threshold:.1f}%): {len(util_spikes)} samples")
                    for idx, val in util_spikes[:5]:  # Show first 5
                        snap = snapshots[idx]
                        print(f"      - Sample {idx}: {val:.1f}% at {snap.datetime_str}")
                    if len(util_spikes) > 5:
                        print(f"      ... and {len(util_spikes)-5} more")
                
                if mem_spikes:
                    print(f"    Memory spikes (>{mem_threshold:.1f}%): {len(mem_spikes)} samples")
                    for idx, val in mem_spikes[:5]:
                        snap = snapshots[idx]
                        print(f"      - Sample {idx}: {val:.1f}% at {snap.datetime_str}")
                    if len(mem_spikes) > 5:
                        print(f"      ... and {len(mem_spikes)-5} more")
            else:
                print(f"\n  ✓ No significant spikes detected (threshold: >{util_threshold:.1f}% util, >{mem_threshold:.1f}% mem)")
            
            # Process summary
            all_processes = {}
            for snap in snapshots:
                for proc in snap.processes:
                    pid = proc['pid']
                    if pid not in all_processes:
                        all_processes[pid] = {
                            'name': proc['name'],
                            'samples': 0,
                            'total_mem': 0
                        }
                    all_processes[pid]['samples'] += 1
                    all_processes[pid]['total_mem'] += proc['memory_mb']
            
            if all_processes:
                print(f"\n  Processes ({len(all_processes)} unique):")
                for pid, info in sorted(all_processes.items(), key=lambda x: x[1]['total_mem'], reverse=True)[:5]:
                    avg_mem = info['total_mem'] / info['samples']
                    print(f"    PID {pid} ({info['name']}): {avg_mem:.0f} MB avg, seen in {info['samples']} samples")
            else:
                print(f"\n  Processes: None detected")
        
        print(f"\n{'='*80}\n")
    
    def _std(self, values: List[float]) -> float:
        """Calculate standard deviation"""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5


def main():
    parser = argparse.ArgumentParser(
        description='Monitor GPU metrics for PD-disaggregated vLLM system',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Monitor all 3 GPUs for 60 seconds, sample every 1 second
  python3 gpu_monitor.py --duration 60 --interval 1.0
  
  # Monitor only Decode-A and Decode-B (GPUs 0,1) for 2 minutes
  python3 gpu_monitor.py --gpus 0 1 --duration 120 --interval 0.5
  
  # Monitor during experiment with custom output file
  python3 gpu_monitor.py --duration 300 --output gpu_metrics_experiment1.json
        """
    )
    
    parser.add_argument(
        '--gpus',
        type=int,
        nargs='+',
        default=[0, 1, 2],
        help='GPU IDs to monitor (default: 0 1 2 for Decode-A, Decode-B, Prefill)'
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=60.0,
        help='Monitoring duration in seconds (default: 60)'
    )
    parser.add_argument(
        '--interval',
        type=float,
        default=1.0,
        help='Sample interval in seconds (default: 1.0)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='gpu_metrics.json',
        help='Output JSON file (default: gpu_metrics.json)'
    )
    parser.add_argument(
        '--no-analysis',
        action='store_true',
        help='Skip analysis and only save raw data'
    )
    
    args = parser.parse_args()
    
    # Create monitor
    monitor = GPUMonitor(gpu_ids=args.gpus, sample_interval=args.interval)
    
    # Collect data
    monitor.monitor(duration=args.duration)
    
    # Save data
    monitor.save_data(args.output)
    
    # Analyze
    if not args.no_analysis:
        monitor.analyze_and_report()


if __name__ == '__main__':
    main()
