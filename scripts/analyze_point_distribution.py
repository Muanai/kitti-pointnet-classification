#!/usr/bin/env python
"""
Point Density Distribution Analysis for KITTI 3D Objects.

Calculates the actual distribution of raw LiDAR points per bounding box
across target classes (Car, Pedestrian, Cyclist) prior to upsampling/downsampling.
"""

import os
import sys
import glob
import argparse
import numpy as np
from typing import Dict, List

# Ensure src/ is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from data.preprocess import (
    resolve_kitti_paths,
    load_velodyne,
    parse_calib,
    parse_labels,
    extract_object_points,
)


def analyze_point_distribution(
    base_data_dir: str = "data",
    min_points: int = 5,
    limit: int = None,
    output_report: str = "outputs/point_density_analysis.md",
) -> Dict[str, dict]:
    lbl_dir, vl_dir, clb_dir = resolve_kitti_paths(base_data_dir)

    label_files = sorted(glob.glob(os.path.join(lbl_dir, "*.txt")))
    if limit is not None and limit > 0:
        label_files = label_files[:limit]

    classes = ["Car", "Pedestrian", "Cyclist"]
    raw_counts = {c: [] for c in classes}
    skipped_counts = {c: 0 for c in classes}

    print(f"[Analyze] Processing {len(label_files)} scene label files...")

    for idx, l_path in enumerate(label_files, 1):
        if idx % 200 == 0 or idx == len(label_files):
            print(f"  Processed {idx}/{len(label_files)} scenes...")

        base = os.path.splitext(os.path.basename(l_path))[0]
        v_path = os.path.join(vl_dir, f"{base}.bin")
        c_path = os.path.join(clb_dir, f"{base}.txt")

        if not os.path.exists(v_path) or not os.path.exists(c_path):
            continue

        points = load_velodyne(v_path)
        Tr, R0 = parse_calib(c_path)
        objects = parse_labels(l_path)

        for obj in objects:
            cls_name = obj["type"]
            if cls_name not in classes:
                continue

            obj_pts = extract_object_points(points, obj, Tr, R0)
            n_pts = len(obj_pts)

            if n_pts < min_points:
                skipped_counts[cls_name] += 1
            else:
                raw_counts[cls_name].append(n_pts)

    stats = {}
    report_lines = [
        "# KITTI 3D Object Point Density Analysis Report",
        "",
        f"**Scenes Analyzed**: {len(label_files)}",
        f"**Min Points Cutoff**: {min_points}",
        "",
        "## 1. Summary Statistics",
        "",
        "| Class | Kept Count | Skipped (<5) | Mean | Median | Std | Min | Max |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for c in classes:
        arr = np.array(raw_counts[c], dtype=np.float64)
        if len(arr) == 0:
            continue
        stats[c] = {
            "count": len(arr),
            "skipped": skipped_counts[c],
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": int(np.min(arr)),
            "max": int(np.max(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p25": float(np.percentile(arr, 25)),
            "p50": float(np.percentile(arr, 50)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "lt_128": float(np.mean(arr < 128) * 100),
            "lt_256": float(np.mean(arr < 256) * 100),
            "lt_512": float(np.mean(arr < 512) * 100),
            "lt_1024": float(np.mean(arr < 1024) * 100),
        }
        report_lines.append(
            f"| **{c}** | {stats[c]['count']} | {stats[c]['skipped']} | "
            f"{stats[c]['mean']:.1f} | {stats[c]['median']:.1f} | {stats[c]['std']:.1f} | "
            f"{stats[c]['min']} | {stats[c]['max']} |"
        )

    report_lines.extend([
        "",
        "## 2. Sparsity Threshold Percentages (% of Objects Below N Points)",
        "",
        "| Class | < 128 Pts (N=128) | < 256 Pts (N=256) | < 512 Pts (N=512) | < 1024 Pts (Upsampled) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for c in classes:
        if c in stats:
            s = stats[c]
            report_lines.append(
                f"| **{c}** | {s['lt_128']:.1f}% | {s['lt_256']:.1f}% | {s['lt_512']:.1f}% | **{s['lt_1024']:.1f}%** |"
            )

    report_lines.extend([
        "",
        "## 3. Percentiles (Point Count Distribution)",
        "",
        "| Class | 10th % | 25th % | 50th % (Median) | 75th % | 90th % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for c in classes:
        if c in stats:
            s = stats[c]
            report_lines.append(
                f"| **{c}** | {s['p10']:.0f} | {s['p25']:.0f} | {s['p50']:.0f} | {s['p75']:.0f} | {s['p90']:.0f} |"
            )

    report_content = "\n".join(report_lines) + "\n"

    if output_report:
        os.makedirs(os.path.dirname(output_report), exist_ok=True)
        with open(output_report, "w", encoding="utf-8") as f:
            f.write(report_content)
        print(f"\n[Analyze] Report saved to {output_report}")

    print("\n" + report_content)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Analyze KITTI raw point count distribution.")
    parser.add_argument("--base-data-dir", type=str, default="data", help="Root data directory.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of scene files to process.")
    parser.add_argument("--min-points", type=int, default=5, help="Minimum raw point cutoff.")
    parser.add_argument("--output", type=str, default="outputs/point_density_analysis.md", help="Output report path.")
    args = parser.parse_args()

    analyze_point_distribution(
        base_data_dir=args.base_data_dir,
        min_points=args.min_points,
        limit=args.limit,
        output_report=args.output,
    )


if __name__ == "__main__":
    main()
