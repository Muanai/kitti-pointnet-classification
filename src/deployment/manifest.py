"""Manifest builder and run discovery for 16-model (D, M) evaluation matrix."""

import os
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Callable, Optional

from src.deployment.cells import (
    D_RATIOS,
    M_REMAINING,
    cell_key,
    ratio_to_d_level,
)

@dataclass
class RunRecord:
    trajectory_id: str
    d_level: int
    m_level: int
    seed: int
    test_macro_f1: float
    checkpoint: Path


def _remaining_ratio_to_m_level(remaining: float) -> int:
    for lvl, rem in M_REMAINING.items():
        if abs(remaining - rem) < 1e-4:
            return lvl
    raise ValueError(f"Unknown remaining_ratio: {remaining}")


def discover_runs(outputs_root: Path, checkpoints_root: Path) -> List[RunRecord]:
    """
    Discovers completed experiment runs and matches them to valid checkpoints.
    """
    outputs_root = Path(outputs_root)
    checkpoints_root = Path(checkpoints_root)
    exp_dir = outputs_root / "experiments" if (outputs_root / "experiments").exists() else outputs_root

    if not exp_dir.exists():
        return []

    records: List[RunRecord] = []

    for meta_file in exp_dir.glob("*/metadata.json"):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        status = meta.get("status")
        if status not in (None, "COMPLETED"):
            continue

        traj_id = meta.get("trajectory_id") or meta.get("condition_code")
        if not traj_id:
            continue

        sampling_ratio = meta.get("sampling_ratio")
        if sampling_ratio is None:
            # Fall back to data_sparsity_ratio inversion if sampling_ratio missing
            dsr = meta.get("data_sparsity_ratio")
            if dsr is not None:
                sampling_ratio = round(1.0 - dsr, 4)
            else:
                sampling_ratio = 1.0

        try:
            d_level = ratio_to_d_level(float(sampling_ratio))
        except ValueError:
            continue

        remaining_ratio = meta.get("remaining_ratio", 1.0)
        try:
            m_level = _remaining_ratio_to_m_level(float(remaining_ratio))
        except ValueError:
            continue

        seed = int(meta.get("seed", 42))

        # Checkpoint path check
        ckpt_candidate = checkpoints_root / traj_id / f"best_round_{m_level}.pt"
        if not ckpt_candidate.exists():
            # Check alternative naming: best_round_{m_level}.pt directly in checkpoints
            alt_candidate = checkpoints_root / f"{traj_id}_best_round_{m_level}.pt"
            if alt_candidate.exists():
                ckpt_candidate = alt_candidate
            else:
                continue

        test_f1 = float(meta.get("macro_f1", 0.0))

        records.append(RunRecord(
            trajectory_id=traj_id,
            d_level=d_level,
            m_level=m_level,
            seed=seed,
            test_macro_f1=test_f1,
            checkpoint=ckpt_candidate
        ))

    return records


def build_manifest(
    runs: List[RunRecord],
    scorer: Callable[[RunRecord], float],
    dest_dir: Path
) -> Dict[str, Any]:
    """
    Groups runs by (d_level, m_level), scores them using the scorer,
    copies the winning checkpoint, and produces a 16-cell manifest.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Group runs by cell
    grouped: Dict[str, List[RunRecord]] = {}
    for r in runs:
        k = cell_key(r.d_level, r.m_level)
        grouped.setdefault(k, []).append(r)

    manifest_cells: Dict[str, Optional[Dict[str, Any]]] = {}

    for d in range(4):
        for m in range(4):
            k = cell_key(d, m)
            cell_runs = grouped.get(k, [])
            if not cell_runs:
                manifest_cells[k] = None
                continue

            # Pick best run using scorer
            best_run = None
            best_score = -1.0
            for run in cell_runs:
                score = float(scorer(run))
                if best_run is None or score > best_score:
                    best_score = score
                    best_run = run

            dest_filename = f"{k}_seed{best_run.seed}.pt"
            dest_path = dest_dir / dest_filename
            if best_run.checkpoint.resolve() != dest_path.resolve():
                shutil.copy2(best_run.checkpoint, dest_path)

            manifest_cells[k] = {
                "file": dest_filename,
                "seed": best_run.seed,
                "val_macro_f1": round(best_score, 4),
                "test_macro_f1": round(best_run.test_macro_f1, 4)
            }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_metric": "val_macro_f1",
        "cells": manifest_cells
    }


def val_scorer(
    sampling_split: str = "data/splits/val.txt",
    data_dir: str = "data/processed"
) -> Callable[[RunRecord], float]:
    """
    Returns a scoring function that evaluates checkpoints on the validation split.
    Raises RuntimeError immediately if validation files are missing.
    """
    split_path = Path(sampling_split)
    proc_dir = Path(data_dir)

    def _score(run: RunRecord) -> float:
        if not split_path.exists() or not proc_dir.exists():
            raise RuntimeError(
                f"Validation data not found: '{split_path}' or '{proc_dir}' does not exist. "
                "build_manifest needs data/processed and data/splits/val.txt to score runs by validation F1."
            )

        from src.deployment.loading import load_pointnet_checkpoint
        from src.data.dataset import get_dataloader
        from src.training.trainer import evaluate_model
        import torch

        sampling_ratio = D_RATIOS[run.d_level]
        val_loader = get_dataloader(
            split_file=str(split_path),
            data_dir=str(proc_dir),
            sampling_ratio=sampling_ratio,
            batch_size=32,
            shuffle=False
        )
        model = load_pointnet_checkpoint(run.checkpoint)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        metrics = evaluate_model(model, val_loader, device=device)
        return float(metrics.get("macro_f1", 0.0))

    return _score
