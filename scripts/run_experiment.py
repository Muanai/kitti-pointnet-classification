#!/usr/bin/env python
"""
PointNet Double Sparsity Automated Experiment Runner.
Executes the 12 progressive IMP trajectories (4 Data Sparsity levels x 3 Seeds x 4 Rounds = 48 cycles)
with fault-tolerant checkpoint recovery, initial weight W0 rewinding, and master results CSV logging.

Usage:
    python scripts/run_experiment.py
    python scripts/run_experiment.py --trajectory traj_d100_seed42
    python scripts/run_experiment.py --dry-run
"""

import sys
import os
import argparse

# Add src to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from experiments.matrix import generate_factorial_runs, generate_imp_trajectories, parse_run_id
from experiments.runner import (
    run_single_condition,
    run_factorial_suite,
    run_imp_trajectory,
    run_all_imp_trajectories,
)


def main():
    parser = argparse.ArgumentParser(description="PointNet Double Sparsity Factorial & IMP Experiment Runner")
    parser.add_argument("--config-dir", type=str, default="configs", help="Directory containing YAML configuration files")
    parser.add_argument("--output-root", type=str, default="outputs", help="Root directory for outputs and manifests")
    parser.add_argument("--device", type=str, default="cuda", help="Target computing device (cuda or cpu)")
    parser.add_argument("--no-resume", action="store_true", help="Disable checkpoint recovery (re-run completed runs)")
    parser.add_argument("--dry-run", action="store_true", help="Execute in dry-run mode (mock training for testing pipeline)")
    parser.add_argument("--trajectory", type=str, default=None, help="Execute a specific IMP trajectory by ID (e.g., traj_d100_seed42)")
    parser.add_argument("--single-run", type=str, default=None, help="Execute a single isolated run by ID (e.g., data512_model50_seed42)")
    parser.add_argument("--legacy-factorial", action="store_true", help="Run legacy independent one-shot factorial matrix instead of progressive IMP")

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
    elif args.trajectory:
        print(f"[CLI] Running specific IMP trajectory: {args.trajectory}")
        trajs = generate_imp_trajectories()
        target_traj = next((t for t in trajs if t["trajectory_id"] == args.trajectory), None)
        if not target_traj:
            print(f"[CLI ERROR] Trajectory '{args.trajectory}' not found. Available: {[t['trajectory_id'] for t in trajs]}")
            sys.exit(1)

        res = run_imp_trajectory(
            trajectory_spec=target_traj,
            config_dir=args.config_dir,
            output_root=args.output_root,
            device_str=args.device,
            resume=resume,
            dry_run=args.dry_run,
        )
        print(f"[CLI] Completed trajectory {args.trajectory} with {len(res)} rounds.")
    elif args.legacy_factorial:
        print("[CLI] Starting legacy 4x4 factorial suite (48 runs)...")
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
    else:
        print("[CLI] Starting 12 Progressive IMP Trajectories (48 cycles total)...")
        results = run_all_imp_trajectories(
            config_dir=args.config_dir,
            output_root=args.output_root,
            device_str=args.device,
            resume=resume,
            dry_run=args.dry_run,
        )
        print(f"[CLI] All 12 trajectories executed ({len(results)} cycles).")


if __name__ == "__main__":
    main()
