"""
Upgrade 2: Temporal / Sequence Split Leakage Audit via KITTI Raw Mapping.

Maps each KITTI training frame `000000..007480` to its original `(date, drive, frame_num)`
using `data/devkit_object/mapping/{train_rand.txt, train_mapping.txt}` and evaluates
test Accuracy, Macro F1, and per-class Recall stratified by distance to the nearest
training frame in the same drive.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score

from src.data.split import load_split
from src.evaluation.zero_training_upgrades import DATA_LEVEL_ORDER, MODEL_LEVEL_ORDER, SEEDS

from .common import compute_full_metrics, ensure_dir, write_csv_rows

DISTANCE_BINS: List[Tuple[str, float, float]] = [
    ("d_0_exact", 0.0, 0.5),
    ("d_1_5", 0.5, 5.5),
    ("d_6_20", 5.5, 20.5),
    ("d_21_50", 20.5, 50.5),
    ("d_51_200", 50.5, 200.5),
    ("d_gt_200", 200.5, float("inf")),
]


def load_kitti_scene_mapping(
    mapping_dir: Union[str, Path] = "data/devkit_object/mapping",
) -> Dict[str, Dict[str, Any]]:
    """
    Parse KITTI `train_rand.txt` and `train_mapping.txt`.

    Returns dict mapping `scene_id` (`"000000".."007480"`) to:
      `{"date": str, "drive": str, "frame_num": int, "rand_index_1based": int}`
    """
    mdir = Path(mapping_dir)
    rand_path = mdir / "train_rand.txt"
    map_path = mdir / "train_mapping.txt"
    if not rand_path.is_file() or not map_path.is_file():
        raise FileNotFoundError(
            f"Missing KITTI mapping files under '{mdir}'. Expected train_rand.txt and train_mapping.txt."
        )

    rand_tokens = [tok.strip() for tok in rand_path.read_text(encoding="utf-8").strip().split(",") if tok.strip()]
    rand_indices = [int(tok) for tok in rand_tokens]
    map_lines = [ln.strip() for ln in map_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if len(rand_indices) != len(map_lines):
        raise ValueError(f"Mapping length mismatch: train_rand={len(rand_indices)}, train_mapping={len(map_lines)}")

    n = len(rand_indices)
    if min(rand_indices) != 1 or max(rand_indices) != n or len(set(rand_indices)) != n:
        raise ValueError("train_rand.txt is not a valid 1-based permutation.")

    scene_map: Dict[str, Dict[str, Any]] = {}
    for scene_idx, rand_1based in enumerate(rand_indices):
        parts = map_lines[rand_1based - 1].split()
        if len(parts) != 3:
            raise ValueError(f"Malformed train_mapping line {rand_1based}: {map_lines[rand_1based - 1]!r}")
        date_str, drive_str, frame_str = parts
        scene_id = f"{scene_idx:06d}"
        scene_map[scene_id] = {
            "date": date_str,
            "drive": drive_str,
            "frame_num": int(frame_str),
            "rand_index_1based": rand_1based,
        }
    return scene_map


def _nearest_frame_distance(target_frame: int, sorted_frames: List[int]) -> float:
    """Return min |target_frame - f| for f in sorted_frames, or inf if empty."""
    if not sorted_frames:
        return float("inf")
    pos = bisect_left(sorted_frames, target_frame)
    best = float("inf")
    if pos < len(sorted_frames):
        best = min(best, float(abs(sorted_frames[pos] - target_frame)))
    if pos > 0:
        best = min(best, float(abs(sorted_frames[pos - 1] - target_frame)))
    return best


def _extract_split_scenes(split_path: Union[str, Path]) -> set[str]:
    """Extract unique 6-digit scene IDs present in a split file."""
    samples = load_split(str(split_path))
    return {Path(rel).stem.rsplit("_", 1)[0] for rel, _ in samples}


def _assign_distance_bin(dist: float) -> str:
    if math.isinf(dist):
        return "disjoint_drive"
    for name, lo, hi in DISTANCE_BINS:
        if lo <= dist < hi:
            return name
    return "d_gt_200"


def _fit_simple_logistic(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Fit 1D logistic regression logit(P(y=1)) = b0 + b1 * x via BFGS + exact Hessian SE."""
    X = np.column_stack([np.ones_like(x, dtype=np.float64), x.astype(np.float64)])
    yf = y.astype(np.float64)

    def nll(beta: np.ndarray) -> float:
        z = np.clip(X @ beta, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, z) - yf * z))

    def grad(beta: np.ndarray) -> np.ndarray:
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return X.T @ (p - yf)

    res = optimize.minimize(nll, np.zeros(2), jac=grad, method="BFGS")
    b = res.x
    z = np.clip(X @ b, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-z))
    w = np.maximum(p * (1.0 - p), 1e-12)
    info = (X * w[:, None]).T @ X
    cov = np.linalg.inv(info)
    se1 = float(math.sqrt(cov[1, 1]))
    b1 = float(b[1])
    z_stat = b1 / se1 if se1 > 0 else 0.0
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {"slope": b1, "se": se1, "odds_ratio": float(math.exp(b1)), "z_stat": z_stat, "p_value": p_val}


def run_upgrade2_split_leakage(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    base_data_dir: Union[str, Path] = "data",
    mapping_dir: Union[str, Path] = "data/devkit_object/mapping",
) -> Dict[str, Any]:
    """Execute Upgrade 2 split leakage audit and export CSVs."""
    out_root = ensure_dir(output_dir)
    scene_map = load_kitti_scene_mapping(mapping_dir)

    splits_dir = Path(base_data_dir) / "splits"
    train_scenes = _extract_split_scenes(splits_dir / "train.txt")
    val_scenes = _extract_split_scenes(splits_dir / "val.txt")
    test_scenes = _extract_split_scenes(splits_dir / "test.txt")

    if (train_scenes & test_scenes) or (train_scenes & val_scenes) or (val_scenes & test_scenes):
        raise AssertionError("Non-zero scene_id overlap across train/val/test splits!")

    train_frames_by_drive: Dict[str, List[int]] = defaultdict(list)
    train_val_frames_by_drive: Dict[str, List[int]] = defaultdict(list)
    for sid in train_scenes:
        info = scene_map[sid]
        train_frames_by_drive[info["drive"]].append(info["frame_num"])
        train_val_frames_by_drive[info["drive"]].append(info["frame_num"])
    for sid in val_scenes:
        info = scene_map[sid]
        train_val_frames_by_drive[info["drive"]].append(info["frame_num"])

    for drv in train_frames_by_drive:
        train_frames_by_drive[drv].sort()
    for drv in train_val_frames_by_drive:
        train_val_frames_by_drive[drv].sort()

    train_drives = set(train_frames_by_drive.keys())
    val_drives = {scene_map[sid]["drive"] for sid in val_scenes}
    test_drives = {scene_map[sid]["drive"] for sid in test_scenes}
    all_drives = train_drives | val_drives | test_drives

    # Per-object distance to nearest training frame (and train+val frame) in same drive
    test_meta = cache["test_meta"]
    test_labels = cache["test_labels"]
    matched_preds = cache["matched_preds"]

    min_dist_train = np.empty(len(test_meta), dtype=np.float64)
    min_dist_trainval = np.empty(len(test_meta), dtype=np.float64)
    bin_labels: List[str] = []
    bin_labels_tv: List[str] = []

    test_scene_dists: Dict[str, float] = {}
    for idx, meta in enumerate(test_meta):
        sid = meta["scene_id"]
        info = scene_map[sid]
        d_tr = _nearest_frame_distance(info["frame_num"], train_frames_by_drive.get(info["drive"], []))
        d_tv = _nearest_frame_distance(info["frame_num"], train_val_frames_by_drive.get(info["drive"], []))
        min_dist_train[idx] = d_tr
        min_dist_trainval[idx] = d_tv
        bin_labels.append(_assign_distance_bin(d_tr))
        bin_labels_tv.append(_assign_distance_bin(d_tv))
        test_scene_dists[sid] = d_tr

    same_drive_test_scenes = sum(1 for d in test_scene_dists.values() if not math.isinf(d))
    disjoint_drive_test_scenes = sum(1 for d in test_scene_dists.values() if math.isinf(d))
    same_drive_dists = np.asarray([d for d in min_dist_train if not math.isinf(d)], dtype=np.float64)

    drive_summary_rows = [{
        "total_mapped_scenes": len(scene_map),
        "total_unique_drives_in_splits": len(all_drives),
        "train_scenes": len(train_scenes),
        "val_scenes": len(val_scenes),
        "test_scenes": len(test_scenes),
        "train_drives": len(train_drives),
        "val_drives": len(val_drives),
        "test_drives": len(test_drives),
        "test_drives_shared_with_train": len(test_drives & train_drives),
        "test_drives_disjoint_from_train": len(test_drives - train_drives),
        "test_scenes_same_drive_as_train": same_drive_test_scenes,
        "test_scenes_disjoint_drive": disjoint_drive_test_scenes,
        "test_objects_total": len(test_meta),
        "test_objects_same_drive": int(np.isfinite(min_dist_train).sum()),
        "test_objects_disjoint_drive": int(np.isinf(min_dist_train).sum()),
        "same_drive_dist_median_frames": round(float(np.median(same_drive_dists)), 2) if len(same_drive_dists) else "",
        "same_drive_dist_mean_frames": round(float(np.mean(same_drive_dists)), 2) if len(same_drive_dists) else "",
        "same_drive_dist_p90_frames": round(float(np.percentile(same_drive_dists, 90)), 2) if len(same_drive_dists) else "",
    }]

    # Evaluate across key configurations (plus all 16 cells if desired; let's evaluate 6 focal cells)
    focal_cells = [
        ("D0", "M0"),
        ("D0", "M3"),
        ("D2", "M0"),
        ("D2", "M3"),
        ("D3", "M0"),
        ("D3", "M3"),
    ]
    ordered_bins = [name for name, _, _ in DISTANCE_BINS] + ["disjoint_drive"]

    by_dist_rows: List[Dict[str, Any]] = []
    trend_rows: List[Dict[str, Any]] = []

    for ref_name, obj_bins in [("nearest_train", bin_labels), ("nearest_train_or_val", bin_labels_tv)]:
        for bin_name in ordered_bins:
            idxs = np.asarray([i for i, b in enumerate(obj_bins) if b == bin_name], dtype=np.int64)
            if len(idxs) == 0:
                continue
            y_sub = test_labels[idxs]
            counts = [int((y_sub == c).sum()) for c in range(3)]
            n_scenes_bin = len({test_meta[int(i)]["scene_id"] for i in idxs})

            for d_lvl, m_lvl in focal_cells:
                seed_metrics = [
                    compute_full_metrics(y_sub, matched_preds[(d_lvl, m_lvl, s)][idxs])
                    for s in SEEDS
                ]
                acc_m = float(np.mean([m["accuracy"] for m in seed_metrics]))
                acc_sd = float(np.std([m["accuracy"] for m in seed_metrics], ddof=1))
                f1_m = float(np.mean([m["macro_f1"] for m in seed_metrics]))
                f1_sd = float(np.std([m["macro_f1"] for m in seed_metrics], ddof=1))

                by_dist_rows.append({
                    "reference_split": ref_name,
                    "distance_bin": bin_name,
                    "data_level": d_lvl,
                    "model_level": m_lvl,
                    "n_scenes": n_scenes_bin,
                    "n_objects": int(len(idxs)),
                    "n_car": counts[0],
                    "n_pedestrian": counts[1],
                    "n_cyclist": counts[2],
                    "accuracy_mean": round(acc_m, 6),
                    "accuracy_std": round(acc_sd, 6),
                    "macro_f1_mean": round(f1_m, 6),
                    "macro_f1_std": round(f1_sd, 6),
                    "recall_car_mean": round(float(np.mean([m["recall_car"] for m in seed_metrics])), 6),
                    "recall_pedestrian_mean": round(float(np.mean([m["recall_pedestrian"] for m in seed_metrics])), 6),
                    "recall_cyclist_mean": round(float(np.mean([m["recall_cyclist"] for m in seed_metrics])), 6),
                })

    # Continuous trend analysis vs nearest training frame distance (finite same-drive objects + disjoint contrast)
    finite_mask = np.isfinite(min_dist_train)
    log_dist = np.log1p(min_dist_train[finite_mask])
    is_disjoint = np.isinf(min_dist_train).astype(np.float64)

    for d_lvl, m_lvl in focal_cells:
        # Correctness indicator averaged or per seed; use 3-seed majority + mean per-seed stats
        seed_accs_finite = []
        seed_accs_disjoint = []
        spearman_rhos = []
        slopes_log_dist = []
        p_vals_log_dist = []

        for s in SEEDS:
            ok = (matched_preds[(d_lvl, m_lvl, s)] == test_labels).astype(np.float64)
            ok_fin = ok[finite_mask]
            seed_accs_finite.append(float(np.mean(ok_fin)))
            seed_accs_disjoint.append(float(np.mean(ok[~finite_mask])) if np.any(~finite_mask) else float("nan"))
            rho, _ = stats.spearmanr(min_dist_train[finite_mask], ok_fin)
            spearman_rhos.append(float(rho))
            fit = _fit_simple_logistic(log_dist, ok_fin)
            slopes_log_dist.append(fit["slope"])
            p_vals_log_dist.append(fit["p_value"])

        # Also pooled 3-seed correctness averaged at scene level (scene-clustered correlation!)
        scene_ids = sorted(set(test_scene_dists.keys()))
        scene_same = [sid for sid in scene_ids if not math.isinf(test_scene_dists[sid])]
        scene_d = np.asarray([test_scene_dists[sid] for sid in scene_same], dtype=np.float64)
        scene_ok = []
        for sid in scene_same:
            idxs = [i for i, m in enumerate(test_meta) if m["scene_id"] == sid]
            vals = [float(np.mean(matched_preds[(d_lvl, m_lvl, s)][idxs] == test_labels[idxs])) for s in SEEDS]
            scene_ok.append(float(np.mean(vals)))
        scene_rho, scene_rho_p = stats.spearmanr(scene_d, np.asarray(scene_ok))

        # Near-frame (<=5) vs Far/Disjoint (>50 or disjoint drive) comparison
        near_mask = min_dist_train <= 5.0
        far_mask = (min_dist_train > 50.0) | np.isinf(min_dist_train)
        near_f1 = float(np.mean([compute_full_metrics(test_labels[near_mask], matched_preds[(d_lvl, m_lvl, s)][near_mask])["macro_f1"] for s in SEEDS])) if np.any(near_mask) else float("nan")
        far_f1 = float(np.mean([compute_full_metrics(test_labels[far_mask], matched_preds[(d_lvl, m_lvl, s)][far_mask])["macro_f1"] for s in SEEDS])) if np.any(far_mask) else float("nan")
        near_acc = float(np.mean([np.mean(matched_preds[(d_lvl, m_lvl, s)][near_mask] == test_labels[near_mask]) for s in SEEDS])) if np.any(near_mask) else float("nan")
        far_acc = float(np.mean([np.mean(matched_preds[(d_lvl, m_lvl, s)][far_mask] == test_labels[far_mask]) for s in SEEDS])) if np.any(far_mask) else float("nan")

        trend_rows.append({
            "cell": f"{d_lvl}_{m_lvl}",
            "n_near_le5": int(near_mask.sum()),
            "n_far_gt50_or_disjoint": int(far_mask.sum()),
            "near_le5_acc": round(near_acc, 6),
            "far_gt50_or_disjoint_acc": round(far_acc, 6),
            "far_minus_near_acc": round(far_acc - near_acc, 6),
            "near_le5_macro_f1": round(near_f1, 6),
            "far_gt50_or_disjoint_macro_f1": round(far_f1, 6),
            "far_minus_near_macro_f1": round(far_f1 - near_f1, 6),
            "same_drive_acc_mean": round(float(np.mean(seed_accs_finite)), 6),
            "disjoint_drive_acc_mean": round(float(np.mean(seed_accs_disjoint)), 6),
            "obj_spearman_rho_mean": round(float(np.mean(spearman_rhos)), 6),
            "logit_slope_log1p_dist_mean": round(float(np.mean(slopes_log_dist)), 6),
            "logit_slope_median_p": round(float(np.median(p_vals_log_dist)), 6),
            "scene_level_spearman_rho": round(float(scene_rho), 6),
            "scene_level_spearman_p": round(float(scene_rho_p), 6),
        })

    write_csv_rows(out_root / "upgrade2_drive_overlap_summary.csv", drive_summary_rows)
    write_csv_rows(out_root / "upgrade2_split_leakage_by_distance.csv", by_dist_rows)
    write_csv_rows(out_root / "upgrade2_split_leakage_trend.csv", trend_rows)

    return {
        "drive_summary": drive_summary_rows,
        "by_distance": by_dist_rows,
        "trend": trend_rows,
    }
