#!/usr/bin/env python
"""
PointNet Double Sparsity Statistical Evaluation CLI.
Computes Two-Way ANOVA and Tukey HSD post-hoc tests directly from outputs/results.csv.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --results outputs/results.csv --output outputs/report.md
"""

import sys
import os
import csv
import json
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from pointnet_thesis.evaluation.stats import (
    compute_two_way_anova,
    compute_tukey_hsd,
    format_anova_markdown_table,
)


def load_results_csv(csv_path: str) -> list:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results CSV file not found: {csv_path}")

    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                "run_id": row.get("run_id"),
                "data_sparsity": str(row.get("num_points")),
                "model_sparsity": str(int(float(row.get("remaining_ratio", 1.0)) * 100)),
                "macro_f1": float(row.get("macro_f1", 0.0)),
                "accuracy": float(row.get("accuracy", 0.0)),
                "r_ped_to_cyc": float(row.get("r_ped_to_cyc", 0.0)),
                "r_cyc_to_ped": float(row.get("r_cyc_to_ped", 0.0)),
            })
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate Experiment Results via Two-Way ANOVA & Tukey HSD")
    parser.add_argument("--results", type=str, default="outputs/results.csv", help="Path to results CSV file")
    parser.add_argument("--output", type=str, default="outputs/statistical_report.md", help="Path for output Markdown report")
    parser.add_argument("--metric", type=str, default="macro_f1", help="Target evaluation metric for ANOVA")

    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"[Evaluate] No results file found at '{args.results}'. Execute experiments first.")
        sys.exit(0)

    records = load_results_csv(args.results)
    print(f"[Evaluate] Loaded {len(records)} run records from {args.results}.")

    anova = compute_two_way_anova(records, target_metric=args.metric)
    tukey_data = compute_tukey_hsd(records, factor="data_sparsity", target_metric=args.metric)
    tukey_model = compute_tukey_hsd(records, factor="model_sparsity", target_metric=args.metric)

    table_md = format_anova_markdown_table(anova)

    print("\n--- Two-Way ANOVA Summary Table ---")
    print(table_md)

    # Save to file
    report_lines = [
        f"# Statistical Analysis Report: PointNet Double Sparsity",
        f"\n**Evaluated Metric**: `{args.metric}`",
        f"**Total Observations**: {len(records)} runs",
        f"\n## 1. Two-Way ANOVA Summary",
        table_md,
        f"\n## 2. Tukey HSD Post-Hoc Analysis (Data Sparsity)",
        "```json",
        json.dumps(tukey_data, indent=2),
        "```",
        f"\n## 3. Tukey HSD Post-Hoc Analysis (Model Sparsity)",
        "```json",
        json.dumps(tukey_model, indent=2),
        "```",
    ]

    report_content = "\n".join(report_lines)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"\n[Evaluate] Full report saved to: {args.output}")


if __name__ == "__main__":
    main()
