"""
Shared utilities, prediction cache, and constants for all 9 reviewer upgrades.

Reuses checkpoint loading, packed inference, FPS downsampling, metadata loading,
and clean metric formatting from `src.evaluation.zero_training_upgrades`.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from src.evaluation.zero_training_upgrades import (
    CLASS_NAMES_TITLE,
    DATA_LEVELS,
    DATA_LEVEL_ORDER,
    MODEL_LEVELS,
    MODEL_LEVEL_ORDER,
    PRUNABLE_LAYER_NAMES,
    SEEDS,
    PackedPointNetEvaluator,
    compute_full_metrics,
    downsample_fps,
    get_checkpoint_path,
    load_clean_epoch100_rows,
    load_test_objects_and_metadata,
    normalize_unit_sphere,
)

__all__ = [
    "CLASS_NAMES_TITLE",
    "DATA_LEVELS",
    "DATA_LEVEL_ORDER",
    "MODEL_LEVELS",
    "MODEL_LEVEL_ORDER",
    "PRUNABLE_LAYER_NAMES",
    "SEEDS",
    "PackedPointNetEvaluator",
    "build_fps_variants",
    "compute_full_metrics",
    "downsample_fps",
    "ensure_dir",
    "get_checkpoint_path",
    "load_clean_epoch100_rows",
    "load_or_build_prediction_cache",
    "load_test_objects_and_metadata",
    "normalize_unit_sphere",
    "predict_log_probs",
    "write_csv_rows",
]


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory (and parents) if missing and return `Path`."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_csv_rows(path: Union[str, Path], rows: Sequence[Dict[str, Any]]) -> Path:
    """Write a sequence of uniform dictionaries to UTF-8 CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return out_path
    fieldnames = list(rows[0].keys())
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def predict_log_probs(
    evaluator: PackedPointNetEvaluator,
    points_list: Sequence[np.ndarray],
    chunk_size: int = 128,
) -> np.ndarray:
    """Run packed inference and return float32 log-probabilities of shape `(N, 3)`."""
    total = len(points_list)
    if total == 0:
        return np.empty((0, evaluator.model.num_classes), dtype=np.float32)

    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            lp = evaluator.predict_chunk(points_list[start:end])
            chunks.append(lp.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(chunks, axis=0)


def build_fps_variants(
    objects_pts: Sequence[np.ndarray],
    levels: Sequence[str] = DATA_LEVEL_ORDER,
    min_points: int = 16,
) -> Dict[str, List[np.ndarray]]:
    """Build deterministic FPS variants (`D0..D3`) for a list of object clouds."""
    variants: Dict[str, List[np.ndarray]] = {}
    for lvl in levels:
        ratio = DATA_LEVELS[lvl]["sampling_ratio"]
        if ratio >= 1.0:
            variants[lvl] = [pts.astype(np.float32, copy=False) for pts in objects_pts]
        else:
            variants[lvl] = [downsample_fps(pts, ratio, min_points=min_points) for pts in objects_pts]
    return variants


def load_or_build_prediction_cache(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    checkpoints_dir: Union[str, Path] = "checkpoints",
    data_dir: Union[str, Path] = "data/processed",
    base_data_dir: Union[str, Path] = "data",
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """
    Load (or build once and cache on disk) per-object predictions and log-probs for
    Upgrades 1, 2, 7, and 8 so inference across all 48 checkpoints runs only once.

    Returns a dictionary containing:
      - `test_pts`, `test_labels`, `test_meta`, `test_variants`
      - `val_pts`, `val_labels`, `val_meta`, `val_variants`
      - `matched_preds`: dict `(d_lvl, m_lvl, seed) -> (N_test,) int64`
      - `cross_preds`: dict `(train_lvl, test_lvl, m_lvl, seed) -> (N_test,) int64`
      - `test_log_probs`: dict `(train_lvl, test_lvl, m_lvl, seed) -> (N_test, 3) float32`
      - `val_log_probs`: dict `(train_lvl, test_lvl, m_lvl, seed) -> (N_val, 3) float32`
    """
    out_root = ensure_dir(output_dir)
    cache_path = ensure_dir(out_root / "cache") / "predictions_cache.npz"

    splits_dir = Path(base_data_dir) / "splits"
    test_pts, test_labels, test_meta = load_test_objects_and_metadata(
        split_file=splits_dir / "test.txt",
        data_dir=data_dir,
        base_data_dir=base_data_dir,
    )
    val_pts, val_labels, val_meta = load_test_objects_and_metadata(
        split_file=splits_dir / "val.txt",
        data_dir=data_dir,
        base_data_dir=base_data_dir,
    )

    t_fps = time.perf_counter()
    test_variants = build_fps_variants(test_pts)
    val_variants = build_fps_variants(val_pts)
    print(f"[Cache] Built test+val FPS variants in {time.perf_counter() - t_fps:.2f}s", flush=True)

    if cache_path.is_file() and not force_rebuild:
        with np.load(cache_path, allow_pickle=False) as zf:
            if (
                int(zf["n_test"][0]) == len(test_pts)
                and int(zf["n_val"][0]) == len(val_pts)
            ):
                matched_preds: Dict[Tuple[str, str, int], np.ndarray] = {}
                cross_preds: Dict[Tuple[str, str, str, int], np.ndarray] = {}
                test_log_probs: Dict[Tuple[str, str, str, int], np.ndarray] = {}
                val_log_probs: Dict[Tuple[str, str, str, int], np.ndarray] = {}
                for k in zf.files:
                    if k.startswith("matched__"):
                        _, d_lvl, m_lvl, s_str = k.split("__")
                        matched_preds[(d_lvl, m_lvl, int(s_str))] = zf[k].astype(np.int64)
                    elif k.startswith("cross__"):
                        _, tr, te, m_lvl, s_str = k.split("__")
                        cross_preds[(tr, te, m_lvl, int(s_str))] = zf[k].astype(np.int64)
                    elif k.startswith("testlp__"):
                        _, tr, te, m_lvl, s_str = k.split("__")
                        test_log_probs[(tr, te, m_lvl, int(s_str))] = zf[k].astype(np.float32)
                    elif k.startswith("vallp__"):
                        _, tr, te, m_lvl, s_str = k.split("__")
                        val_log_probs[(tr, te, m_lvl, int(s_str))] = zf[k].astype(np.float32)

                return {
                    "test_pts": test_pts,
                    "test_labels": test_labels,
                    "test_meta": test_meta,
                    "test_variants": test_variants,
                    "val_pts": val_pts,
                    "val_labels": val_labels,
                    "val_meta": val_meta,
                    "val_variants": val_variants,
                    "matched_preds": matched_preds,
                    "cross_preds": cross_preds,
                    "test_log_probs": test_log_probs,
                    "val_log_probs": val_log_probs,
                }

    matched_preds = {}
    cross_preds = {}
    test_log_probs = {}
    val_log_probs = {}
    save_arrays: Dict[str, np.ndarray] = {
        "n_test": np.asarray([len(test_pts)], dtype=np.int64),
        "n_val": np.asarray([len(val_pts)], dtype=np.int64),
    }

    ckpt_idx = 0
    total_ckpts = len(DATA_LEVEL_ORDER) * len(MODEL_LEVEL_ORDER) * len(SEEDS)
    for tr_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                ckpt_idx += 1
                ckpt_path = get_checkpoint_path(checkpoints_dir, tr_lvl, m_lvl, seed)
                evaluator = PackedPointNetEvaluator.from_checkpoint(ckpt_path)

                # Determine which test densities are needed:
                # 1) Matched density for all 48 checkpoints (Upgrade 1 & 2)
                # 2) All D0..D3 test+val for (D0, D2) x (M0, M3) (Upgrade 7 & 8)
                # 3) D0 test for D3 x (M0, M3) (D3 -> D0 VRU shift in Upgrade 7)
                needed_test_lvls: List[str] = [tr_lvl]
                if tr_lvl in ("D0", "D2") and m_lvl in ("M0", "M3"):
                    needed_test_lvls = list(DATA_LEVEL_ORDER)
                elif tr_lvl == "D3" and m_lvl in ("M0", "M3"):
                    needed_test_lvls = ["D0", "D3"]

                t_c = time.perf_counter()
                for te_lvl in needed_test_lvls:
                    lp_test = predict_log_probs(evaluator, test_variants[te_lvl])
                    pred_test = np.argmax(lp_test, axis=1).astype(np.int64)
                    cross_preds[(tr_lvl, te_lvl, m_lvl, seed)] = pred_test
                    save_arrays[f"cross__{tr_lvl}__{te_lvl}__{m_lvl}__{seed}"] = pred_test.astype(np.int8)
                    if tr_lvl == te_lvl:
                        matched_preds[(tr_lvl, m_lvl, seed)] = pred_test
                        save_arrays[f"matched__{tr_lvl}__{m_lvl}__{seed}"] = pred_test.astype(np.int8)

                    if tr_lvl in ("D0", "D2") and m_lvl in ("M0", "M3"):
                        test_log_probs[(tr_lvl, te_lvl, m_lvl, seed)] = lp_test
                        save_arrays[f"testlp__{tr_lvl}__{te_lvl}__{m_lvl}__{seed}"] = lp_test.astype(np.float16)

                # Validation log-probs for Upgrade #8 routing/ensemble tuning
                if tr_lvl in ("D0", "D2") and m_lvl in ("M0", "M3"):
                    for te_lvl in DATA_LEVEL_ORDER:
                        lp_val = predict_log_probs(evaluator, val_variants[te_lvl])
                        val_log_probs[(tr_lvl, te_lvl, m_lvl, seed)] = lp_val
                        save_arrays[f"vallp__{tr_lvl}__{te_lvl}__{m_lvl}__{seed}"] = lp_val.astype(np.float16)

                print(
                    f"[Cache] ckpt {ckpt_idx}/{total_ckpts} ({tr_lvl}_{m_lvl}_seed{seed}) "
                    f"({len(needed_test_lvls)} test lvls) in {time.perf_counter() - t_c:.1f}s",
                    flush=True,
                )

    np.savez_compressed(cache_path, **save_arrays)

    return {
        "test_pts": test_pts,
        "test_labels": test_labels,
        "test_meta": test_meta,
        "test_variants": test_variants,
        "val_pts": val_pts,
        "val_labels": val_labels,
        "val_meta": val_meta,
        "val_variants": val_variants,
        "matched_preds": matched_preds,
        "cross_preds": cross_preds,
        "test_log_probs": test_log_probs,
        "val_log_probs": val_log_probs,
    }


def safe_logit(p: float, eps: float = 1e-12) -> float:
    p_c = min(1.0 - eps, max(eps, float(p)))
    return math.log(p_c / (1.0 - p_c))
