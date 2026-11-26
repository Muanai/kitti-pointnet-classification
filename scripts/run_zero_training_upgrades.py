#!/usr/bin/env python
"""
Run all 4 Zero-Training Upgrades for the TJEE CS manuscript without retraining.

Generates structured CSV datasets and markdown reports under `outputs/tjee_upgrades/`
from saved IMP trajectory checkpoints (`checkpoints/traj_*`).
"""

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.zero_training_upgrades import run_all_zero_training_upgrades  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Zero-Training Upgrades for TJEE CS Paper")
    parser.add_argument("--output-dir", type=str, default="outputs/tjee_upgrades", help="Directory to write upgrade CSVs and reports")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Processed object .npy root directory")
    parser.add_argument("--split-file", type=str, default="data/splits/test.txt", help="Fixed test split manifest")
    parser.add_argument("--base-data-dir", type=str, default="data", help="Raw KITTI dataset root directory")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints", help="Root directory containing traj_* checkpoints")
    parser.add_argument("--results-csv", type=str, default="outputs/results.csv", help="Original epoch-100 results CSV for audit comparison")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[ZeroTrainingUpgrades] Starting evaluation pipeline...")

    def _on_progress(idx: int, total: int, filename: str, tag: str) -> None:
        elapsed = time.perf_counter() - t0
        if idx == 1 or idx % 4 == 0 or idx == total:
            print(f"  [{idx:02d}/{total:02d}] Evaluated {tag} ({filename}) | elapsed={elapsed:.1f}s", flush=True)

    summary = run_all_zero_training_upgrades(
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        split_file=args.split_file,
        base_data_dir=args.base_data_dir,
        checkpoints_dir=args.checkpoints_dir,
        results_csv=args.results_csv,
        progress_fn=_on_progress,
    )

    print("[ZeroTrainingUpgrades] Completed successfully:")
    for k, v in summary.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
