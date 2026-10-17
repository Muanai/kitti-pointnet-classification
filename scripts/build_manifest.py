#!/usr/bin/env python
"""
Build checkpoints/manifest.json by selecting the best replicate per (D, M) cell
based on validation macro-F1 score.

Usage:
    py scripts/build_manifest.py [--outputs outputs] [--checkpoints checkpoints] [--dest checkpoints] [--out checkpoints/manifest.json]
"""

import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deployment.manifest import discover_runs, build_manifest, val_scorer

def main():
    parser = argparse.ArgumentParser(description="Build checkpoints/manifest.json from experiment runs")
    parser.add_argument("--outputs", type=str, default="outputs", help="Outputs root directory")
    parser.add_argument("--checkpoints", type=str, default="checkpoints", help="Checkpoints root directory")
    parser.add_argument("--dest", type=str, default="checkpoints", help="Destination directory for chosen checkpoints")
    parser.add_argument("--out", type=str, default="checkpoints/manifest.json", help="Path to write manifest.json")
    parser.add_argument("--val-split", type=str, default="data/splits/val.txt", help="Path to val split")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Path to data/processed")
    parser.add_argument("--metric", type=str, choices=["val", "test"], default="val", help="Metric to select best replicate ('val' re-evaluates on val split, 'test' uses recorded run test macro-F1)")
    args = parser.parse_args()

    outputs_path = Path(args.outputs)
    ckpts_path = Path(args.checkpoints)
    dest_path = Path(args.dest)
    out_path = Path(args.out)

    print(f"[Manifest Builder] Scanning runs in '{outputs_path}' and checkpoints in '{ckpts_path}'...")
    runs = discover_runs(outputs_path, ckpts_path)
    print(f"[Manifest Builder] Discovered {len(runs)} completed runs with valid checkpoints.")

    if not runs:
        print("[Manifest Builder] Warning: No completed runs found. Writing empty 16-cell manifest.")
        manifest = build_manifest([], lambda r: 0.0, dest_path)
    elif args.metric == "test":
        print("[Manifest Builder] Selecting best seed per cell by recorded test macro-F1...")
        manifest = build_manifest(runs, lambda r: r.test_macro_f1, dest_path)
        manifest["selection_metric"] = "test_macro_f1"
    else:
        scorer = val_scorer(sampling_split=args.val_split, data_dir=args.data_dir)
        try:
            manifest = build_manifest(runs, scorer, dest_path)
        except RuntimeError as re:
            print(f"[Manifest Builder] ERROR: {re}", file=sys.stderr)
            sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    available_count = sum(1 for v in manifest["cells"].values() if v is not None)
    print(f"[Manifest Builder] Saved manifest to '{out_path}'. Available cells: {available_count}/16.")

if __name__ == "__main__":
    main()
