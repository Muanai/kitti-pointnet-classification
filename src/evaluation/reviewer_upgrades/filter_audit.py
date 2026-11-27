"""
Upgrade 3: Audit Objects Dropped by the `N_raw >= 16` Point-Count Filter.

Scans all 7,481 raw KITTI Velodyne + calib + label_2 scenes using the exact coordinate
projection and 3D bounding-box membership geometry of `src/data/preprocess.py`,
quantifies kept vs. dropped (`N_raw == 0`, `1 <= N_raw <= 15`, total `< 16`) by class,
3D range bin, and occlusion level, and cross-checks kept counts against `22,541`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.data.preprocess import load_velodyne, parse_calib, resolve_kitti_paths

from .common import ensure_dir, write_csv_rows

TARGET_CLASSES: Tuple[str, ...] = ("Car", "Pedestrian", "Cyclist")


def parse_labels_with_metadata(label_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Parse all non-DontCare objects from KITTI `label_2`, preserving geometry and
    metadata (`truncated`, `occluded`, `distance_m`).
    """
    objects: List[Dict[str, Any]] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            d = line.split()
            if not d or d[0] == "DontCare":
                continue
            tx, ty, tz = float(d[11]), float(d[12]), float(d[13])
            objects.append({
                "type": d[0],
                "truncated": float(d[1]),
                "occluded": int(float(d[2])),
                "h": float(d[8]),
                "w": float(d[9]),
                "l": float(d[10]),
                "t": np.array([tx, ty, tz], dtype=np.float32),
                "ry": float(d[14]),
                "distance_m": float(math.sqrt(tx * tx + ty * ty + tz * tz)),
            })
    return objects


def project_velo_to_rect(points: np.ndarray, Tr: np.ndarray, R0: np.ndarray) -> np.ndarray:
    """
    Project Velodyne points `(N, >=3)` to rectified camera 3D `(N, 3)` matching
    `src/data/preprocess.py::extract_object_points` exactly.
    """
    pts_homo = np.hstack((points[:, :3].astype(np.float32, copy=False), np.ones((points.shape[0], 1), dtype=np.float32)))
    pts_cam = np.dot(pts_homo, Tr.T)
    return np.dot(pts_cam, R0.T)[:, :3]


def object_box_mask(pts_rect: np.ndarray, obj: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return `(mask, pts_local)` matching `src/data/preprocess.py::extract_object_points`.
    `pts_local` contains box-centered points shifted so y is centered in `[-h/2, h/2]`.
    """
    pts_centered = pts_rect - obj["t"]
    cos_ry = np.cos(-obj["ry"])
    sin_ry = np.sin(-obj["ry"])
    R = np.array([
        [cos_ry, 0.0, sin_ry],
        [0.0, 1.0, 0.0],
        [-sin_ry, 0.0, cos_ry],
    ], dtype=np.float32)
    pts_local = np.dot(pts_centered, R.T)

    w, h, l = obj["w"], obj["h"], obj["l"]
    mask = (
        (pts_local[:, 0] >= -w / 2.0) & (pts_local[:, 0] <= w / 2.0)
        & (pts_local[:, 1] >= -h) & (pts_local[:, 1] <= 0.0)
        & (pts_local[:, 2] >= -l / 2.0) & (pts_local[:, 2] <= l / 2.0)
    )
    extracted = pts_local[mask, :3].copy()
    if extracted.shape[0] > 0:
        extracted[:, 1] += h / 2.0
    return mask, extracted


def _dist_bin_3(dist: float) -> str:
    if dist < 15.0:
        return "near_<15m"
    if dist < 30.0:
        return "mid_15_30m"
    return "far_>=30m"


def _dist_bin_5(dist: float) -> str:
    if dist < 10.0:
        return "00_10m"
    if dist < 20.0:
        return "10_20m"
    if dist < 30.0:
        return "20_30m"
    if dist < 40.0:
        return "30_40m"
    return "40m_plus"


def run_upgrade3_filter_audit(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    base_data_dir: Union[str, Path] = "data",
    min_points: int = 16,
    expected_kept_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Audit all annotated `Car`, `Pedestrian`, and `Cyclist` objects across all 7,481 KITTI
    scenes, counting kept (`N_raw >= 16`) vs. dropped (`N_raw < 16`, `N_raw == 0`, `1..15`).
    """
    if expected_kept_counts is None:
        expected_kept_counts = {"Car": 17072, "Pedestrian": 4124, "Cyclist": 1345}

    out_root = ensure_dir(output_dir)
    lbl_dir, vl_dir, clb_dir = resolve_kitti_paths(str(base_data_dir))
    label_files = sorted(Path(lbl_dir).glob("*.txt"))

    kept_by_cls: Dict[str, int] = {c: 0 for c in TARGET_CLASSES}
    other_classes: Dict[str, int] = defaultdict(int)

    # Aggregation keys: (stratum_type, stratum_key)
    stats_acc: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _add_record(stype: str, skey: str, n_raw: int, dist: float) -> None:
        key = (stype, skey)
        if key not in stats_acc:
            stats_acc[key] = {
                "total": 0,
                "kept_ge16": 0,
                "dropped_lt16": 0,
                "dropped_0pts": 0,
                "dropped_1_to_15pts": 0,
                "n_raw_all": [],
                "n_raw_kept": [],
                "dist_kept": [],
                "dist_dropped": [],
            }
        b = stats_acc[key]
        b["total"] += 1
        b["n_raw_all"].append(n_raw)
        if n_raw >= min_points:
            b["kept_ge16"] += 1
            b["n_raw_kept"].append(n_raw)
            b["dist_kept"].append(dist)
        else:
            b["dropped_lt16"] += 1
            b["dist_dropped"].append(dist)
            if n_raw == 0:
                b["dropped_0pts"] += 1
            else:
                b["dropped_1_to_15pts"] += 1

    for lbl_path in label_files:
        sid = lbl_path.stem
        velo_path = Path(vl_dir) / f"{sid}.bin"
        calib_path = Path(clb_dir) / f"{sid}.txt"
        if not velo_path.is_file() or not calib_path.is_file():
            continue

        points = load_velodyne(str(velo_path))
        Tr, R0 = parse_calib(str(calib_path))
        pts_rect = project_velo_to_rect(points, Tr, R0)
        objects = parse_labels_with_metadata(lbl_path)

        for obj in objects:
            cls = obj["type"]
            if cls not in TARGET_CLASSES:
                other_classes[cls] += 1
                continue

            mask, _ = object_box_mask(pts_rect, obj)
            n_raw = int(np.count_nonzero(mask))
            dist = float(obj["distance_m"])
            d3 = _dist_bin_3(dist)
            d5 = _dist_bin_5(dist)
            occ = f"occ_{obj['occluded']}"

            if n_raw >= min_points:
                kept_by_cls[cls] += 1

            _add_record("overall", "All_Target_Classes", n_raw, dist)
            _add_record("by_class", cls, n_raw, dist)
            _add_record("by_distance_3bin", d3, n_raw, dist)
            _add_record("by_distance_5bin", d5, n_raw, dist)
            _add_record("by_class_x_dist3", f"{cls}|{d3}", n_raw, dist)
            _add_record("by_class_x_dist5", f"{cls}|{d5}", n_raw, dist)
            _add_record("by_class_x_occ", f"{cls}|{occ}", n_raw, dist)

    # Strict cross-check against data/processed/*.npy counts
    for cls, exp_n in expected_kept_counts.items():
        if kept_by_cls[cls] != exp_n:
            raise AssertionError(
                f"Upgrade 3 kept count mismatch for {cls}: got {kept_by_cls[cls]}, expected {exp_n}"
            )

    summary_rows: List[Dict[str, Any]] = []
    for (stype, skey), b in sorted(stats_acc.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        tot = b["total"]
        kept = b["kept_ge16"]
        drop = b["dropped_lt16"]
        drop0 = b["dropped_0pts"]
        drop1 = b["dropped_1_to_15pts"]
        summary_rows.append({
            "stratum_type": stype,
            "stratum": skey,
            "total_annotated": tot,
            "kept_ge16": kept,
            "dropped_lt16": drop,
            "dropped_0pts": drop0,
            "dropped_1_to_15pts": drop1,
            "drop_rate_pct": round(100.0 * drop / tot, 2) if tot > 0 else 0.0,
            "kept_rate_pct": round(100.0 * kept / tot, 2) if tot > 0 else 0.0,
            "median_pts_all": round(float(np.median(b["n_raw_all"])), 1),
            "median_pts_kept": round(float(np.median(b["n_raw_kept"])), 1) if b["n_raw_kept"] else "",
            "mean_dist_kept_m": round(float(np.mean(b["dist_kept"])), 2) if b["dist_kept"] else "",
            "mean_dist_dropped_m": round(float(np.mean(b["dist_dropped"])), 2) if b["dist_dropped"] else "",
        })

    other_rows = [{"class_name": k, "count": v} for k, v in sorted(other_classes.items())]

    write_csv_rows(out_root / "upgrade3_dropped_objects_summary.csv", summary_rows)
    write_csv_rows(out_root / "upgrade3_other_kitti_classes.csv", other_rows)

    return {
        "n_scenes_scanned": len(label_files),
        "kept_by_class": kept_by_cls,
        "summary_rows": summary_rows,
        "other_classes": dict(other_classes),
    }
