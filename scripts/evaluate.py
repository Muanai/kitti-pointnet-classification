#!/usr/bin/env python
"""
PointNet Double Sparsity Statistical Evaluation CLI.
Computes Two-Way ANOVA, Tukey HSD post-hoc tests, and Two One-Sided Tests (TOST)
equivalence tests directly from outputs/results.csv.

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

from evaluation.stats import (
    compute_two_way_anova,
    compute_tukey_hsd,
    compute_tost_equivalence,
    format_anova_markdown_table,
)


def load_results_csv(csv_path: str) -> list:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results CSV file not found: {csv_path}")

    # Keyed by run_id so re-appended/stale duplicate rows keep only the last entry.
    by_run_id = {}
    n_raw = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_raw += 1
            by_run_id[row.get("run_id")] = {
                "run_id": row.get("run_id"),
                "data_sparsity": str(row.get("num_points", row.get("sampling_ratio"))),
                "model_sparsity": str(int(round(float(row.get("remaining_ratio", 1.0)) * 100))),
                "macro_f1": float(row.get("macro_f1", 0.0)),
                "accuracy": float(row.get("accuracy", 0.0)),
                "r_ped_to_cyc": float(row.get("r_ped_to_cyc", 0.0)),
                "r_cyc_to_ped": float(row.get("r_cyc_to_ped", 0.0)),
            }
    if n_raw != len(by_run_id):
        print(f"[Evaluate] WARNING: dropped {n_raw - len(by_run_id)} duplicate run_id rows "
              f"({n_raw} -> {len(by_run_id)}).")
    return list(by_run_id.values())


def main():
    parser = argparse.ArgumentParser(description="Evaluate Experiment Results via Two-Way ANOVA, Tukey HSD, & TOST")
    parser.add_argument("--results", type=str, default="outputs/results.csv", help="Path to results CSV file")
    parser.add_argument("--output", type=str, default="outputs/statistical_report.md", help="Path for output Markdown report")
    parser.add_argument("--metric", type=str, default="macro_f1", help="Target evaluation metric for ANOVA")
    parser.add_argument("--delta-equiv", type=float, default=0.01, help="Equivalence margin for TOST (default: 0.01)")

    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"[Evaluate] No results file found at '{args.results}'. Execute experiments first.")
        sys.exit(0)

    records = load_results_csv(args.results)
    print(f"[Evaluate] Loaded {len(records)} run records from {args.results}.")

    anova = compute_two_way_anova(records, target_metric=args.metric)
    tukey_data = compute_tukey_hsd(records, factor="data_sparsity", target_metric=args.metric)
    tukey_model = compute_tukey_hsd(records, factor="model_sparsity", target_metric=args.metric)

    # TOST equivalence testing against dense baseline (D0=1024 or 1.0, M0=100)
    baseline_records = [
        r[args.metric] for r in records
        if (r["data_sparsity"] in ["1024", "1.0", "d100"] and r["model_sparsity"] == "100")
    ]
    tost_results = {}
    if len(baseline_records) >= 2:
        # Group by (data_sparsity, model_sparsity)
        grouped = {}
        for r in records:
            key = f"data_{r['data_sparsity']}_model_{r['model_sparsity']}"
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(r[args.metric])

        for cell_key, vals in grouped.items():
            if len(vals) >= 2:
                tost_results[cell_key] = compute_tost_equivalence(
                    baseline_vals=baseline_records,
                    test_vals=vals,
                    delta=args.delta_equiv,
                )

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
        f"\n## 4. Two One-Sided Tests (TOST) Equivalence Analysis (Margin Delta = {args.delta_equiv})",
        "```json",
        json.dumps(tost_results, indent=2),
        "```",
    ]

    report_content = "\n".join(report_lines)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"\n[Evaluate] Full report saved to: {args.output}")


if __name__ == "__main__":
    main()
