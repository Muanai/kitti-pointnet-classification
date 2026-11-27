"""
Upgrade 4: Physically Realistic Test-Time Perturbations.

Tests 18 checkpoints (`D0, D2, D3` x `M0, M3` x `3 seeds`) on the fixed KITTI test set
(`7,196` objects) under three physically grounded perturbations using raw Velodyne +
local bounding-box geometry:
  4a. Per-beam LiDAR ring decimation (elevation angle -> 64 rings; keep 32/16/8 beams).
  4b. Viewpoint-based azimuth occlusion (drop 25%/50%/75% of angular span from sensor POV).
  4c. Ground-truth yaw alignment noise (+/-10 deg, +/-20 deg, +/-45 deg around vertical Y-axis).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

from src.data.preprocess import load_velodyne, parse_calib, resolve_kitti_paths
from src.evaluation.metrics import compute_classification_metrics, compute_vru_misclassifications
from src.evaluation.zero_training_upgrades import (
    CLASS_NAMES_TITLE,
    PRUNABLE_LAYER_NAMES,
    SEEDS,
    PackedPointNetEvaluator,
    get_checkpoint_path,
    normalize_unit_sphere,
)

from .common import compute_full_metrics, ensure_dir, predict_log_probs, write_csv_rows
from .filter_audit import object_box_mask, parse_labels_with_metadata, project_velo_to_rect


def compute_velodyne_ring_ids(velo_xyz: np.ndarray) -> np.ndarray:
    """
    Estimate Velodyne HDL-64E beam ring ID `0..63` from vertical elevation angle
    `phi_deg = degrees(arctan2(z, sqrt(x^2 + y^2)))` mapped over nominal FOV [-24.9, +2.0] deg.
    """
    r_xy = np.hypot(velo_xyz[:, 0], velo_xyz[:, 1])
    elev_deg = np.degrees(np.arctan2(velo_xyz[:, 2], np.maximum(r_xy, 1e-8)))
    rings = np.rint((elev_deg + 24.9) / (26.9 / 63.0)).astype(np.int32)
    return np.clip(rings, 0, 63)


def apply_ring_decimation(
    local_xyz: np.ndarray,
    velo_xyz: np.ndarray,
    stride: int,
    phase: int = 0,
) -> np.ndarray:
    """Keep points whose derived elevation ring satisfies `ring % stride == phase`."""
    rings = compute_velodyne_ring_ids(velo_xyz)
    keep = (rings % stride) == phase
    return np.ascontiguousarray(local_xyz[keep], dtype=np.float32)


def apply_viewpoint_azimuth_occlusion(
    local_xyz: np.ndarray,
    velo_xyz: np.ndarray,
    drop_fraction: float,
    side: int,
) -> np.ndarray:
    """
    Remove `drop_fraction` of points along the object's sensor-frame azimuth span.
    `side == 0` drops from left edge `[az_min, cutoff]`; `side == 1` drops `[cutoff, az_max]`.
    """
    az = np.arctan2(velo_xyz[:, 1], velo_xyz[:, 0])
    # Unwrap relative to circular mean azimuth so objects near +-pi do not split
    az_center = float(np.arctan2(np.mean(np.sin(az)), np.mean(np.cos(az))))
    rel_az = np.arctan2(np.sin(az - az_center), np.cos(az - az_center))
    az_min = float(np.min(rel_az))
    az_max = float(np.max(rel_az))
    span = az_max - az_min
    if span <= 1e-7:
        return np.ascontiguousarray(local_xyz, dtype=np.float32)

    if side == 0:
        cutoff = az_min + drop_fraction * span
        keep = rel_az >= cutoff
    else:
        cutoff = az_max - drop_fraction * span
        keep = rel_az <= cutoff
    return np.ascontiguousarray(local_xyz[keep], dtype=np.float32)


def rotate_local_y_deg(local_xyz: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate canonical local `(N, 3)` points around vertical camera Y-axis by `angle_deg`."""
    rad = math.radians(float(angle_deg))
    c = math.cos(rad)
    s = math.sin(rad)
    rot = np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float32)
    return np.ascontiguousarray(local_xyz @ rot.T, dtype=np.float32)


def load_test_raw_and_local_points(
    test_meta: Sequence[Dict[str, Any]],
    base_data_dir: Union[str, Path] = "data",
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Extract exact raw Velodyne-frame `(N_i, 3)` and canonical local box-centered `(N_i, 3)`
    coordinates for all 7,196 test objects, grouping scene file I/O per unique scene.
    Verifies exact point-count agreement with `test_meta[i]["raw_num_points"]`.
    """
    lbl_dir, vl_dir, clb_dir = resolve_kitti_paths(str(base_data_dir))
    scene_to_items: Dict[str, List[Tuple[int, int, str, int]]] = defaultdict(list)
    for sample_idx, m in enumerate(test_meta):
        scene_to_items[m["scene_id"]].append((sample_idx, int(m["obj_idx"]), m["class_name"], int(m["raw_num_points"])))

    raw_velo_list: List[np.ndarray] = [np.empty((0, 3), dtype=np.float32)] * len(test_meta)
    raw_local_list: List[np.ndarray] = [np.empty((0, 3), dtype=np.float32)] * len(test_meta)

    for sid, items in sorted(scene_to_items.items()):
        points = load_velodyne(str(Path(vl_dir) / f"{sid}.bin"))
        Tr, R0 = parse_calib(str(Path(clb_dir) / f"{sid}.txt"))
        pts_rect = project_velo_to_rect(points, Tr, R0)
        objects = parse_labels_with_metadata(Path(lbl_dir) / f"{sid}.txt")

        for sample_idx, obj_idx, cls_name, expected_n in items:
            obj = objects[obj_idx]
            if obj["type"] != cls_name:
                raise AssertionError(f"Scene {sid} obj {obj_idx} type mismatch: {obj['type']} vs {cls_name}")
            mask, local_pts = object_box_mask(pts_rect, obj)
            if local_pts.shape[0] != expected_n:
                raise AssertionError(
                    f"Point count mismatch {sid}_{obj_idx}: extracted {local_pts.shape[0]} vs processed {expected_n}"
                )
            raw_velo_list[sample_idx] = np.ascontiguousarray(points[mask, :3], dtype=np.float32)
            raw_local_list[sample_idx] = np.ascontiguousarray(local_pts, dtype=np.float32)

    return raw_velo_list, raw_local_list


def _normalize_perturbed_clouds(
    perturbed_local: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Normalize non-empty clouds to unit sphere; return `(norm_nonempty, nonempty_mask, counts)`."""
    n = len(perturbed_local)
    counts = np.asarray([arr.shape[0] for arr in perturbed_local], dtype=np.int64)
    nonempty_mask = counts > 0
    norm_list = [normalize_unit_sphere(arr) for arr, keep in zip(perturbed_local, nonempty_mask) if keep]
    return norm_list, nonempty_mask, counts


def build_realistic_perturbation_conditions(
    raw_velo_list: Sequence[np.ndarray],
    raw_local_list: Sequence[np.ndarray],
    labels: np.ndarray,
    seed: int = 42,
) -> Tuple[Dict[str, Tuple[List[np.ndarray], np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    """
    Build the 9 realistic test-time perturbation conditions and record point-retention stats
    alongside the clean `D0` reference counts.
    """
    rng = np.random.default_rng(seed)
    n = len(raw_local_list)
    sides = rng.integers(0, 2, size=n)
    unif_10 = rng.uniform(-10.0, 10.0, size=n)
    unif_20 = rng.uniform(-20.0, 20.0, size=n)
    signs_fixed = rng.choice(np.array([-1.0, 1.0]), size=n)

    raw_conditions: Dict[str, List[np.ndarray]] = {
        "clean_d0": [np.ascontiguousarray(p, dtype=np.float32) for p in raw_local_list],
        "beam_32": [apply_ring_decimation(loc, vel, stride=2, phase=0) for loc, vel in zip(raw_local_list, raw_velo_list)],
        "beam_16": [apply_ring_decimation(loc, vel, stride=4, phase=0) for loc, vel in zip(raw_local_list, raw_velo_list)],
        "beam_8": [apply_ring_decimation(loc, vel, stride=8, phase=0) for loc, vel in zip(raw_local_list, raw_velo_list)],
        "viewpoint_occ_25": [apply_viewpoint_azimuth_occlusion(loc, vel, 0.25, int(sd)) for loc, vel, sd in zip(raw_local_list, raw_velo_list, sides)],
        "viewpoint_occ_50": [apply_viewpoint_azimuth_occlusion(loc, vel, 0.50, int(sd)) for loc, vel, sd in zip(raw_local_list, raw_velo_list, sides)],
        "viewpoint_occ_75": [apply_viewpoint_azimuth_occlusion(loc, vel, 0.75, int(sd)) for loc, vel, sd in zip(raw_local_list, raw_velo_list, sides)],
        "yaw_unif_10": [rotate_local_y_deg(loc, ang) for loc, ang in zip(raw_local_list, unif_10)],
        "yaw_unif_20": [rotate_local_y_deg(loc, ang) for loc, ang in zip(raw_local_list, unif_20)],
        "yaw_fixed_20": [rotate_local_y_deg(loc, 20.0 * sgn) for loc, sgn in zip(raw_local_list, signs_fixed)],
    }

    conditions: Dict[str, Tuple[List[np.ndarray], np.ndarray, np.ndarray]] = {}
    retention_rows: List[Dict[str, Any]] = []
    for cond_name, raw_list in raw_conditions.items():
        norm_nonempty, nonempty_mask, counts = _normalize_perturbed_clouds(raw_list)
        conditions[cond_name] = (norm_nonempty, nonempty_mask, counts)

        for cls_scope, mask in [("All", np.ones(n, dtype=bool))] + [
            (cls_name, labels == idx) for idx, cls_name in enumerate(CLASS_NAMES_TITLE)
        ]:
            c_sub = counts[mask]
            surv_sub = c_sub[c_sub > 0]
            retention_rows.append({
                "condition": cond_name,
                "class_name": cls_scope,
                "n_total": int(mask.sum()),
                "n_surviving_ge1": int((c_sub > 0).sum()),
                "n_empty_0pts": int((c_sub == 0).sum()),
                "n_ge16": int((c_sub >= 16).sum()),
                "survival_pct": round(100.0 * float((c_sub > 0).mean()), 2),
                "mean_pts_all": round(float(np.mean(c_sub)), 2),
                "median_pts_all": round(float(np.median(c_sub)), 1),
                "mean_pts_surviving": round(float(np.mean(surv_sub)), 2) if len(surv_sub) else 0.0,
                "median_pts_surviving": round(float(np.median(surv_sub)), 1) if len(surv_sub) else 0.0,
            })

    return conditions, retention_rows


def run_upgrade4_realistic_perturbations(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    checkpoints_dir: Union[str, Path] = "checkpoints",
    base_data_dir: Union[str, Path] = "data",
) -> Dict[str, Any]:
    """Execute Upgrade 4 realistic LiDAR perturbations across 18 checkpoints (`D0, D2, D3` x `M0, M3`)."""
    out_root = ensure_dir(output_dir)
    test_meta = cache["test_meta"]
    labels = cache["test_labels"]

    raw_velo_list, raw_local_list = load_test_raw_and_local_points(test_meta, base_data_dir=base_data_dir)
    conditions, retention_rows = build_realistic_perturbation_conditions(raw_velo_list, raw_local_list, labels, seed=42)

    cross_preds = cache.get("cross_preds", {})
    eval_rows: List[Dict[str, Any]] = []
    focal_models = [(d, m) for d in ("D0", "D2", "D3") for m in ("M0", "M3")]
    total_ckpts = len(focal_models) * len(SEEDS)
    ckpt_idx = 0

    for d_lvl, m_lvl in focal_models:
        for seed in SEEDS:
            ckpt_idx += 1
            t_c = time.perf_counter()
            ckpt_path = get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed)
            evaluator = PackedPointNetEvaluator.from_checkpoint(ckpt_path)

            for cond_name, (norm_nonempty, nonempty_mask, counts) in conditions.items():
                if cond_name == "clean_d0" and (d_lvl, "D0", m_lvl, seed) in cross_preds:
                    pred_nonempty = cross_preds[(d_lvl, "D0", m_lvl, seed)]
                else:
                    lp_nonempty = predict_log_probs(evaluator, norm_nonempty, chunk_size=128)
                    pred_nonempty = np.argmax(lp_nonempty, axis=1).astype(np.int64)
                y_true_surv = labels[nonempty_mask]
                cond_metrics = compute_full_metrics(y_true_surv, pred_nonempty)

                # Unconditional accuracy: 0-point dropped objects count as false (-1 -> always wrong)
                pred_uncond = np.full(len(labels), -1, dtype=np.int64)
                pred_uncond[nonempty_mask] = pred_nonempty
                uncond_acc = float(np.mean(pred_uncond == labels))

                # Unconditional per-class recall (TP / total class instances including 0-pt misses)
                uncond_recalls = {}
                for cls_idx, cls_name in enumerate(["car", "pedestrian", "cyclist"]):
                    cls_tot = int((labels == cls_idx).sum())
                    cls_tp = int(((labels == cls_idx) & (pred_uncond == cls_idx)).sum())
                    uncond_recalls[cls_name] = float(cls_tp) / float(cls_tot) if cls_tot > 0 else 0.0

                eval_rows.append({
                    "train_data_level": d_lvl,
                    "model_level": m_lvl,
                    "seed": int(seed),
                    "condition": cond_name,
                    "n_total": len(labels),
                    "n_surviving_ge1": int(nonempty_mask.sum()),
                    "n_empty_0pts": int((~nonempty_mask).sum()),
                    "cond_accuracy": round(float(cond_metrics["accuracy"]), 6),
                    "cond_macro_f1": round(float(cond_metrics["macro_f1"]), 6),
                    "cond_recall_car": round(float(cond_metrics["recall_car"]), 6),
                    "cond_recall_pedestrian": round(float(cond_metrics["recall_pedestrian"]), 6),
                    "cond_recall_cyclist": round(float(cond_metrics["recall_cyclist"]), 6),
                    "cond_r_ped_to_cyc": round(float(cond_metrics["r_ped_to_cyc"]), 6),
                    "cond_r_cyc_to_ped": round(float(cond_metrics["r_cyc_to_ped"]), 6),
                    "uncond_accuracy": round(uncond_acc, 6),
                    "uncond_recall_car": round(uncond_recalls["car"], 6),
                    "uncond_recall_pedestrian": round(uncond_recalls["pedestrian"], 6),
                    "uncond_recall_cyclist": round(uncond_recalls["cyclist"], 6),
                })

            print(
                f"[Upgrade 4] ckpt {ckpt_idx}/{total_ckpts} ({d_lvl}_{m_lvl}_seed{seed}) in {time.perf_counter() - t_c:.1f}s",
                flush=True,
            )

    write_csv_rows(out_root / "upgrade4_perturbation_retention_stats.csv", retention_rows)
    write_csv_rows(out_root / "upgrade4_realistic_perturbations.csv", eval_rows)

    return {
        "conditions": conditions,
        "retention_rows": retention_rows,
        "eval_rows": eval_rows,
    }
