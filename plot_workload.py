#!/usr/bin/env python3
"""Plot workload timeline, concurrency, and latency distributions from JSONL output.

Usage:
  python plot_workload.py --jsonl results.jsonl --output-dir plots

Expected JSONL fields per line (produced by updated workload_runner.py when --print-each and --output-jsonl are enabled):
  request_id
  request_type (optional)
  max_new_tokens (optional)
  latency_s
  submit_offset_s
  completion_offset_s
  planned_delay_s (continuous only)
  planned_timestamp
  prompt / response_text / error (optional)

Generates:
  timeline_scatter.png  - each request's submit & completion (segment) colored by request_type
  concurrency.png       - in-flight request count over time
  latency_hist.png      - latency histogram
  latency_cdf.png       - latency CDF curve

If matplotlib isn't installed, prompts user to install it.
"""
import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

try:
    import matplotlib.pyplot as plt
except Exception as e:  # pragma: no cover
    raise SystemExit("matplotlib is required. Install with: pip install matplotlib")

@dataclass
class ReqRecord:
    request_id: str
    request_type: Optional[str]
    max_new_tokens: Optional[int]
    latency: float
    submit: float
    completion: float
    planned_delay: Optional[float]
    planned_offset: Optional[float]  # normalized planned arrival offset (seconds since earliest planned timestamp)

def load_jsonl(path: str) -> List[ReqRecord]:
    raw: List[Dict[str, Any]] = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            raw.append(obj)
    # Compute earliest planned_timestamp to normalize planned offsets if present
    planned_ts_values = [r.get('planned_timestamp') for r in raw if isinstance(r.get('planned_timestamp'), (int, float))]
    min_planned = min(planned_ts_values) if planned_ts_values else None
    out: List[ReqRecord] = []
    for obj in raw:
        submit = obj.get('submit_offset_s')
        completion = obj.get('completion_offset_s')
        latency = obj.get('latency_s')
        if submit is None or completion is None or latency is None:
            continue
        planned_ts = obj.get('planned_timestamp')
        if min_planned is not None and isinstance(planned_ts, (int, float)):
            planned_offset = float(planned_ts - min_planned)
        else:
            planned_offset = None
        out.append(ReqRecord(
            request_id=str(obj.get('request_id')),
            request_type=obj.get('request_type'),
            max_new_tokens=obj.get('max_new_tokens'),
            latency=float(latency),
            submit=float(submit),
            completion=float(completion),
            planned_delay=obj.get('planned_delay_s') if obj.get('planned_delay_s') is not None else None,
            planned_offset=planned_offset,
        ))
    return out

def build_concurrency(records: List[ReqRecord]) -> List[Dict[str, float]]:
    events = []
    for r in records:
        events.append((r.submit, +1))
        events.append((r.completion, -1))
    events.sort(key=lambda x: x[0])
    concurrency_points = []
    cur = 0
    for t, delta in events:
        cur += delta
        concurrency_points.append({'time': t, 'concurrency': cur})
    return concurrency_points

def plot_timeline(records: List[ReqRecord], output_dir: str):
    # Timeline: horizontal bars from submit to completion; color by type
    types = [r.request_type or 'unknown' for r in records]
    unique = sorted(set(types))
    # Use non-deprecated colormap access and sample colors manually
    base_cmap = plt.colormaps.get_cmap('tab20')
    color_map = {t: base_cmap(i / max(1, len(unique)-1)) for i, t in enumerate(unique)}

    # Map request_id -> y index to avoid categorical plotting issues
    ids = [r.request_id for r in records]
    id_to_y = {rid: idx for idx, rid in enumerate(ids)}

    plt.figure(figsize=(10, 0.2*max(6, len(records))))
    for r in records:
        c = color_map[r.request_type or 'unknown']
        y = id_to_y[r.request_id]
        # Draw line from submit to completion
        plt.hlines(y=y, xmin=r.submit, xmax=r.completion, color=c, linewidth=2)
        # Mark start and end
        plt.plot([r.submit, r.completion], [y, y], marker='|', color=c, linestyle='None')
    plt.xlabel('Time since start (s)')
    plt.ylabel('Request')
    plt.title('Request execution intervals')
    # Optionally set limited y-ticks for readability
    if len(ids) <= 50:
        plt.yticks(range(len(ids)), ids)
    else:
        plt.yticks([])
    # Legend
    handles = [plt.Line2D([0], [0], color=color_map[t], lw=4) for t in unique]
    plt.legend(handles, unique, title='request_type', bbox_to_anchor=(1.04, 1), loc='upper left')
    plt.tight_layout()
    path = os.path.join(output_dir, 'timeline_scatter.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path

def plot_concurrency(records: List[ReqRecord], output_dir: str):
    points = build_concurrency(records)
    if not points:
        return None
    xs = [p['time'] for p in points]
    ys = [p['concurrency'] for p in points]
    plt.figure(figsize=(10, 4))
    plt.step(xs, ys, where='post')
    plt.xlabel('Time since start (s)')
    plt.ylabel('In-flight requests')
    plt.title('Concurrency over time')
    plt.grid(alpha=0.3)
    path = os.path.join(output_dir, 'concurrency.png')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path

def _percentiles(vals: List[float], ps: List[float]) -> Dict[float, float]:
    if not vals:
        return {p: 0.0 for p in ps}
    xs = sorted(vals)
    out = {}
    n = len(xs)
    for p in ps:
        idx = int(p * (n - 1))
        out[p] = xs[idx]
    return out

def plot_latency(records: List[ReqRecord], output_dir: str):
    latencies = [r.latency for r in records]
    if not latencies:
        return None, None
    pct = _percentiles(latencies, [0.5, 0.9, 0.95, 0.99])
    # Histogram
    plt.figure(figsize=(8,4))
    plt.hist(latencies, bins=30, color='#1f77b4', alpha=0.8)
    # percentile markers
    for p, x in pct.items():
        plt.axvline(x, color='red', linestyle='--', alpha=0.6, label=f"p{int(p*100)}={x:.3f}s")
    # single legend entry per percentile
    handles, labels = plt.gca().get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    if uniq:
        plt.legend(uniq.values(), uniq.keys(), loc='best')
    plt.xlabel('Latency (s)')
    plt.ylabel('Count')
    plt.title('Latency histogram')
    path_hist = os.path.join(output_dir, 'latency_hist.png')
    plt.tight_layout()
    plt.savefig(path_hist, dpi=150)
    plt.close()
    # CDF
    plt.figure(figsize=(8,4))
    xs = sorted(latencies)
    ys = [i/ (len(xs)-1) if len(xs) > 1 else 1.0 for i in range(len(xs))]
    plt.plot(xs, ys, color='#ff7f0e')
    for p, x in pct.items():
        plt.axvline(x, color='red', linestyle='--', alpha=0.4)
        plt.text(x, p, f"p{int(p*100)}\n{x:.3f}s", color='red', fontsize=8, ha='right', va='bottom')
    plt.xlabel('Latency (s)')
    plt.ylabel('CDF')
    plt.title('Latency CDF')
    plt.grid(alpha=0.3)
    path_cdf = os.path.join(output_dir, 'latency_cdf.png')
    plt.tight_layout()
    plt.savefig(path_cdf, dpi=150)
    plt.close()
    return path_hist, path_cdf

def plot_arrival_completion(records: List[ReqRecord], output_dir: str, annotate_top: int = 0):
    """Plot per-request duration as a line from arrival (submit) to completion.
    If planned_offset is present, show a faint marker at planned arrival.
    """
    if not records:
        return None
    types = [r.request_type or 'unknown' for r in records]
    unique = sorted(set(types))
    base_cmap = plt.colormaps.get_cmap('tab20')
    color_map = {t: base_cmap(i / max(1, len(unique)-1)) for i, t in enumerate(unique)}
    # y axis order by submit time to make temporal layering intuitive
    ordered = sorted(records, key=lambda r: r.submit)
    plt.figure(figsize=(10, 0.15*max(10, len(ordered))))
    for idx, r in enumerate(ordered):
        c = color_map[r.request_type or 'unknown']
        # planned arrival marker if available
        if r.planned_offset is not None:
            plt.plot(r.planned_offset, idx, marker='o', markersize=3, color=c, alpha=0.3)
        # duration line
        plt.hlines(y=idx, xmin=r.submit, xmax=r.completion, color=c, linewidth=2)
        # endpoints
        plt.plot([r.submit, r.completion], [idx, idx], marker='|', color=c, linestyle='None')
    # annotate top-N longest latencies
    if annotate_top and annotate_top > 0:
        by_latency = sorted([(r.latency, i, r) for i, r in enumerate(ordered)], reverse=True)[:annotate_top]
        for lat, idx, r in by_latency:
            plt.text(r.completion, idx, f" {r.request_id} ({lat:.3f}s)", fontsize=8, va='center', ha='left', color='black', alpha=0.8)
    plt.xlabel('Time since start (s)')
    plt.ylabel('Requests (sorted by arrival)')
    plt.title('Arrival → Completion durations')
    if len(ordered) <= 100:
        # sparse y tick labeling for readability
        step = max(1, len(ordered)//25)
        labels = [ordered[i].request_id for i in range(0, len(ordered), step)]
        plt.yticks(range(0, len(ordered), step), labels)
    else:
        plt.yticks([])
    handles = [plt.Line2D([0], [0], color=color_map[t], lw=4) for t in unique]
    plt.legend(handles, unique, title='request_type', bbox_to_anchor=(1.04, 1), loc='upper left')
    plt.tight_layout()
    path = os.path.join(output_dir, 'arrival_to_completion.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Plot workload metrics from JSONL results')
    ap.add_argument('--jsonl', required=True, help='Path to JSONL produced by workload_runner.py')
    ap.add_argument('--output-dir', default='plots', help='Directory to write plot PNGs')
    ap.add_argument('--limit', type=int, help='Optional cap on number of records loaded for quick inspection')
    ap.add_argument('--annotate-top', type=int, default=0, help='Annotate top-N longest latency requests on arrival/completion plot')
    ap.add_argument('--export-csv', help='Optional path to export per-request metrics as CSV')
    return ap.parse_args(argv)

def export_csv(records: List[ReqRecord], path: str):
    import csv
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['request_id','request_type','max_new_tokens','submit_offset_s','completion_offset_s','latency_s','planned_delay_s','planned_offset_s','arrival_skew_s'])
        for r in records:
            planned_offset = r.planned_offset
            arrival_skew = (r.submit - planned_offset) if planned_offset is not None else ''
            w.writerow([
                r.request_id,
                r.request_type or '',
                r.max_new_tokens if r.max_new_tokens is not None else '',
                f"{r.submit:.6f}",
                f"{r.completion:.6f}",
                f"{r.latency:.6f}",
                f"{r.planned_delay:.6f}" if r.planned_delay is not None else '',
                f"{planned_offset:.6f}" if planned_offset is not None else '',
                f"{arrival_skew:.6f}" if planned_offset is not None else '',
            ])

def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    records = load_jsonl(args.jsonl)
    if args.limit is not None:
        records = records[:args.limit]
    if not records:
        print('No records with timing info found. Did you run the updated runner with --output-jsonl and --print-each?')
        return 1
    timeline_path = plot_timeline(records, args.output_dir)
    arrival_comp_path = plot_arrival_completion(records, args.output_dir, annotate_top=args.annotate_top)
    concurrency_path = plot_concurrency(records, args.output_dir)
    hist_path, cdf_path = plot_latency(records, args.output_dir)
    if args.export_csv:
        export_csv(records, args.export_csv)
    print('Generated plots:')
    for p in (timeline_path, arrival_comp_path, concurrency_path, hist_path, cdf_path):
        if p:
            print('  -', p)
    if args.export_csv:
        print('  - CSV:', args.export_csv)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
