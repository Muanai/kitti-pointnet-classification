#!/usr/bin/env python
"""
PointNet Double Sparsity Automated Experiment Runner.
Executes the 4x4 factorial matrix (16 conditions x 3 seeds = 48 runs)
with fault-tolerant checkpoint recovery, W&B logging, and local manifest creation.

Usage:
    python scripts/run_experiment.py
    python scripts/run_experiment.py --single-run data512_model50_seed42
    python scripts/run_experiment.py --dry-run
"""

import sys
import os
import argparse

# Add src to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from pointnet_thesis.experiments.matrix import generate_factorial_runs, parse_run_id
from pointnet_thesis.experiments.runner import run_single_condition, run_factorial_suite


def main():
    parser = argparse.ArgumentParser(description="PointNet Double Sparsity Factorial Experiment Runner")
    parser.add_argument("--config-dir", type=str, default="configs", help="Directory containing YAML configuration files")
    parser.add_argument("--output-root", type=str, default="outputs", help="Root directory for outputs and manifests")
    parser.add_argument("--device", type=str, default="cuda", help="Target computing device (cuda or cpu)")
    parser.add_argument("--no-resume", action="store_true", help="Disable checkpoint recovery (re-run completed runs)")
    parser.add_argument("--dry-run", action="store_true", help="Execute in dry-run mode (mock training for testing pipeline)")
    parser.add_argument("--single-run", type=str, default=None, help="Execute a single run by ID (e.g. data512_model50_seed42)")

    args = parser.parse_args()
    resume = not args.no_resume

    if args.single_run:
        print(f"[CLI] Running single condition: {args.single_run}")
        run_spec = parse_run_id(args.single_run)
        run_spec["run_id"] = args.single_run
        run_spec["group"] = "single-run"
        run_spec["dry_run"] = args.dry_run

        res = run_single_condition(
            run_spec=run_spec,
            config_dir=args.config_dir,
            output_root=args.output_root,
            device_str=args.device,
            resume=resume,
            dry_run=args.dry_run,
        )
        print(f"[CLI] Result: {res}")
    else:
        print("[CLI] Starting 4x4 factorial suite (48 runs)...")
        matrix = generate_factorial_runs()
        results = run_factorial_suite(
            matrix=matrix,
            config_dir=args.config_dir,
            output_root=args.output_root,
            device_str=args.device,
            resume=resume,
            dry_run=args.dry_run,
        )
        print(f"[CLI] Execution completed for {len(results)} runs.")


if __name__ == "__main__":
    main()
