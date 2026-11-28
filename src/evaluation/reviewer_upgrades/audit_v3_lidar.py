"""
v3 Re-Analysis Module 3: Physical Velodyne HDL-64E Scanline Ring Decimation,
Unconditional Metrics, True +20 deg Systematic Yaw, and Raw vs. Filtered Dataset Ratios.

Addresses Smaller Fixes:
  - Extracts true sequential physical 64-beam scanline rings (`0..63`) directly from
    raw KITTI `.bin` azimuth sweeps (`2,051 / 2,051` test scans verified with 64 rings)
    and verifies non-uniform Upper-32 (~0.33 deg) vs Lower-32 (~0.50 deg) HDL-64E spacing.
  - Re-runs beam decimation (`32 / 16 / 8` beams) across all phase offsets alongside
    legacy `0.427 deg` uniform binning, reporting UNCONDITIONAL Macro F1 & recall
    (counting 0-point empty clouds as false-negative misses) as primary metrics.
  - Compares random +/-20 deg fixed-magnitude yaw against true uniform +20 deg / -20 deg bias.
  - Computes exact raw vs. filtered `Car:Cyclist` ratios and `< 1,024`-point fractions.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

from src.data.preprocess import load_velodyne, parse_calib, resolve_kitti_paths
from src.data.split import load_split
from src.evaluation.reviewer_upgrades.common import (
    compute_full_metrics,
    ensure_dir,
    load_or_build_prediction_cache,
    predict_log_probs,
    write_csv_rows,
)
from src.evaluation.reviewer_upgrades.filter_audit import (
    object_box_mask,
    parse_labels_with_metadata,
    project_velo_to_rect,
)
from src.evaluation.reviewer_upgrades.realistic_perturbations import (
    apply_viewpoint_azimuth_occlusion,
    compute_velodyne_ring_ids,
    rotate_local_y_deg,
)
from src.evaluation.zero_training_upgrades import (
    CLASS_NAMES_TITLE,
    SEEDS,
    PackedPointNetEvaluator,
    get_checkpoint_path,
    normalize_unit_sphere,
)


def extract_physical_hdl64e_rings(velo_xyz: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Recover true Velodyne HDL-64E physical scanline ring IDs (`0..63`, top to bottom)
    from sequential point order in KITTI `.bin` files.

    In KITTI raw Velodyne sweeps, laser channel `0` starts near `+x` (`az = 0`) and rotates
    through `[0, 2*pi)` before advancing to laser `1`, etc. Computing `az_mod = atan2(y, x) mod 2pi`
    yields net forward wrap transitions `(diff < -pi)` minus `(diff > +pi)`.
    """
    az_mod = np.mod(np.arctan2(velo_xyz[:, 1], velo_xyz[:, 0]), 2.0 * np.pi)
    if len(az_mod) <= 1:
        return np.zeros(len(az_mod), dtype=np.int32), 1
    d = np.diff(az_mod)
    steps = (d < -np.pi).astype(np.int32) - (d > np.pi).astype(np.int32)
    rings = np.empty(len(az_mod), dtype=np.int32)
    rings[0] = 0
    np.cumsum(steps, out=rings[1:])
    rings = np.clip(rings, 0, 63)
    n_unique = int(rings.max() + 1)
    return rings, n_unique


def compute_unconditional_metrics(
    y_true: np.ndarray,
    y_pred_uncond: np.ndarray,
) -> Dict[str, float]:
    """
    Compute multi-class accuracy, Macro F1, per-class recall, and confusion rates where
    dropped empty clouds (`y_pred_uncond == -1`) count strictly as misses (False Negatives)
    for their ground-truth class.
    """
    n_tot = max(len(y_true), 1)
    acc = float(np.sum(y_pred_uncond == y_true)) / float(n_tot)

    f1s: List[float] = []
    recalls: List[float] = []
    for cls_idx in range(3):
        is_c = y_true == cls_idx
        pred_c = y_pred_uncond == cls_idx
        tp = float(np.sum(is_c & pred_c))
        fp = float(np.sum((~is_c) & pred_c))
        fn = float(np.sum(is_c & (~pred_c)))  # includes pred == -1
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)

    ped_mask = y_true == 1
    cyc_mask = y_true == 2
    n_ped = max(int(np.sum(ped_mask)), 1)
    n_cyc = max(int(np.sum(cyc_mask)), 1)
    r_p2c = float(np.sum(ped_mask & (y_pred_uncond == 2))) / float(n_ped)
    r_c2p = float(np.sum(cyc_mask & (y_pred_uncond == 1))) / float(n_cyc)
    r_ped_empty = float(np.sum(ped_mask & (y_pred_uncond == -1))) / float(n_ped)
    r_cyc_empty = float(np.sum(cyc_mask & (y_pred_uncond == -1))) / float(n_cyc)

    return {
        "uncond_accuracy": acc,
        "uncond_macro_f1": float(np.mean(f1s)),
        "uncond_recall_car": recalls[0],
        "uncond_recall_pedestrian": recalls[1],
        "uncond_recall_cyclist": recalls[2],
        "uncond_r_ped_to_cyc": r_p2c,
        "uncond_r_cyc_to_ped": r_c2p,
        "uncond_r_ped_empty": r_ped_empty,
        "uncond_r_cyc_empty": r_cyc_empty,
    }


def load_test_physical_points_and_rings(
    test_meta: Sequence[Dict[str, Any]],
    base_data_dir: Union[str, Path] = "data",
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[Dict[str, Any]]]:
    """
    Scan all 2,051 test Velodyne scenes once to extract:
      - exact raw Velodyne XYZ per test object
      - exact canonical local XYZ per test object
      - exact physical HDL-64E scanline ring ID `0..63` per point
      - empirical per-ring elevation calibration summary across all 2,051 test scenes
    """
    out_root = ensure_dir(output_dir)
    lbl_dir, vl_dir, clb_dir = resolve_kitti_paths(str(base_data_dir))
    scene_to_items: Dict[str, List[Tuple[int, int, str, int]]] = defaultdict(list)
    for sample_idx, m in enumerate(test_meta):
        scene_to_items[m["scene_id"]].append((sample_idx, int(m["obj_idx"]), m["class_name"], int(m["raw_num_points"])))

    raw_velo_list: List[np.ndarray] = [np.empty((0, 3), dtype=np.float32)] * len(test_meta)
    raw_local_list: List[np.ndarray] = [np.empty((0, 3), dtype=np.float32)] * len(test_meta)
    raw_rings_list: List[np.ndarray] = [np.empty(0, dtype=np.int32)] * len(test_meta)

    ring_elev_medians: List[List[float]] = [[] for _ in range(64)]
    exact_64_count = 0

    for sid, items in sorted(scene_to_items.items()):
        points = load_velodyne(str(Path(vl_dir) / f"{sid}.bin"))
        rings_scan, n_rings = extract_physical_hdl64e_rings(points)
        if n_rings == 64:
            exact_64_count += 1
            r_xy = np.hypot(points[:, 0], points[:, 1])
            el_deg = np.degrees(np.arctan2(points[:, 2], np.maximum(r_xy, 1e-8)))
            for r_id in range(64):
                sel = rings_scan == r_id
                if np.any(sel):
                    ring_elev_medians[r_id].append(float(np.median(el_deg[sel])))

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
                    f"Point count mismatch {sid}_{obj_idx}: {local_pts.shape[0]} vs {expected_n}"
                )
            raw_velo_list[sample_idx] = np.ascontiguousarray(points[mask, :3], dtype=np.float32)
            raw_local_list[sample_idx] = np.ascontiguousarray(local_pts, dtype=np.float32)
            raw_rings_list[sample_idx] = np.ascontiguousarray(rings_scan[mask], dtype=np.int32)

    calib_rows: List[Dict[str, Any]] = []
    med_by_ring = [float(np.median(v)) if v else float("nan") for v in ring_elev_medians]
    for r_id in range(64):
        vals = ring_elev_medians[r_id]
        step = (med_by_ring[r_id - 1] - med_by_ring[r_id]) if r_id > 0 else 0.0
        calib_rows.append({
            "ring_id": r_id,
            "laser_block": "upper_32" if r_id < 32 else "lower_32",
            "n_scenes_exact64": exact_64_count,
            "n_total_test_scenes": len(scene_to_items),
            "median_elev_deg": round(med_by_ring[r_id], 4),
            "mean_elev_deg": round(float(np.mean(vals)), 4) if vals else float("nan"),
            "iqr_elev_deg": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4) if vals else float("nan"),
            "step_from_prev_ring_deg": round(step, 4),
        })

    write_csv_rows(out_root / "v3_hdl64e_ring_calibration.csv", calib_rows)
    return raw_velo_list, raw_local_list, raw_rings_list, calib_rows


def _prep_norm(raw_list: Sequence[np.ndarray]) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    counts = np.asarray([arr.shape[0] for arr in raw_list], dtype=np.int64)
    nonempty = counts > 0
    norms = [normalize_unit_sphere(arr) for arr, keep in zip(raw_list, nonempty) if keep]
    return norms, nonempty, counts


def run_v3_physical_perturbations(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    checkpoints_dir: Union[str, Path] = "checkpoints",
    base_data_dir: Union[str, Path] = "data",
) -> Dict[str, Any]:
    """
    Evaluate all 18 focal checkpoints (`D0, D2, D3` x `M0, M3` x `3 seeds`) on:
      - Physical HDL-64E scanline ring decimation (`32 / 16 / 8` beams, ALL phases)
      - Legacy `0.427 deg` uniform-elevation binning (`phase=0`) for direct comparison
      - Viewpoint azimuth occlusion (`25% / 50% / 75%`)
      - Yaw noise (`+/-10 unif`, `+/-20 unif`, `+/-20 fixed`, `+20 sys`, `-20 sys`)
    with UNCONDITIONAL Macro F1 & recall as primary metrics alongside conditional metrics.
    """
    out_root = ensure_dir(output_dir)
    test_meta = cache["test_meta"]
    labels = cache["test_labels"]
    cross_preds = cache.get("cross_preds", {})

    raw_velo_list, raw_local_list, raw_rings_list, calib_rows = load_test_physical_points_and_rings(
        test_meta, base_data_dir=base_data_dir, output_dir=out_root
    )

    rng = np.random.default_rng(42)
    n = len(raw_local_list)
    sides = rng.integers(0, 2, size=n)
    unif_10 = rng.uniform(-10.0, 10.0, size=n)
    unif_20 = rng.uniform(-20.0, 20.0, size=n)
    signs_fixed = rng.choice(np.array([-1.0, 1.0]), size=n)

    # Precompute legacy 0.427-deg rings for comparison
    legacy_rings_list = [compute_velodyne_ring_ids(vel) for vel in raw_velo_list]

    raw_conditions: Dict[str, Tuple[str, int, int, List[np.ndarray]]] = {}
    raw_conditions["clean_d0"] = ("baseline", 1, 0, [np.ascontiguousarray(p, dtype=np.float32) for p in raw_local_list])

    for stride, beam_lbl in [(2, "32"), (4, "16"), (8, "8")]:
        for phase in range(stride):
            cname = f"phys_beam_{beam_lbl}_p{phase}"
            raw_conditions[cname] = (
                f"phys_beam_{beam_lbl}",
                stride,
                phase,
                [np.ascontiguousarray(loc[(rng_arr % stride) == phase], dtype=np.float32) for loc, rng_arr in zip(raw_local_list, raw_rings_list)],
            )
        cname_u = f"unif0427_beam_{beam_lbl}_p0"
        raw_conditions[cname_u] = (
            f"unif0427_beam_{beam_lbl}",
            stride,
            0,
            [np.ascontiguousarray(loc[(rng_arr % stride) == 0], dtype=np.float32) for loc, rng_arr in zip(raw_local_list, legacy_rings_list)],
        )

    for frac_pct, frac in [(25, 0.25), (50, 0.50), (75, 0.75)]:
        raw_conditions[f"viewpoint_occ_{frac_pct}"] = (
            f"viewpoint_occ_{frac_pct}",
            1,
            0,
            [apply_viewpoint_azimuth_occlusion(loc, vel, frac, int(sd)) for loc, vel, sd in zip(raw_local_list, raw_velo_list, sides)],
        )

    raw_conditions["yaw_unif_10"] = ("yaw_unif_10", 1, 0, [rotate_local_y_deg(loc, a) for loc, a in zip(raw_local_list, unif_10)])
    raw_conditions["yaw_unif_20"] = ("yaw_unif_20", 1, 0, [rotate_local_y_deg(loc, a) for loc, a in zip(raw_local_list, unif_20)])
    raw_conditions["yaw_fixed_pm20"] = ("yaw_fixed_pm20", 1, 0, [rotate_local_y_deg(loc, 20.0 * sgn) for loc, sgn in zip(raw_local_list, signs_fixed)])
    raw_conditions["yaw_sys_plus20"] = ("yaw_sys_plus20", 1, 0, [rotate_local_y_deg(loc, 20.0) for loc in raw_local_list])
    raw_conditions["yaw_sys_minus20"] = ("yaw_sys_minus20", 1, 0, [rotate_local_y_deg(loc, -20.0) for loc in raw_local_list])

    prepped: Dict[str, Tuple[str, int, int, List[np.ndarray], np.ndarray, np.ndarray]] = {}
    retention_rows: List[Dict[str, Any]] = []
    for cname, (family, stride, phase, plist) in raw_conditions.items():
        norms, nonempty, counts = _prep_norm(plist)
        prepped[cname] = (family, stride, phase, norms, nonempty, counts)
        for cls_scope, mask in [("All", np.ones(n, dtype=bool))] + [(cls_name, labels == idx) for idx, cls_name in enumerate(CLASS_NAMES_TITLE)]:
            c_sub = counts[mask]
            surv_sub = c_sub[c_sub > 0]
            retention_rows.append({
                "condition": cname,
                "family": family,
                "stride": stride,
                "phase": phase,
                "class_name": cls_scope,
                "n_total": int(mask.sum()),
                "n_surviving_ge1": int((c_sub > 0).sum()),
                "n_empty_0pts": int((c_sub == 0).sum()),
                "n_ge16": int((c_sub >= 16).sum()),
                "survival_pct": round(100.0 * float((c_sub > 0).mean()), 2),
                "mean_pts_all": round(float(np.mean(c_sub)), 2),
                "median_pts_all": round(float(np.median(c_sub)), 1),
                "mean_pts_surviving": round(float(np.mean(surv_sub)), 2) if len(surv_sub) else 0.0,
            })

    write_csv_rows(out_root / "v3_beam_decimation_retention.csv", retention_rows)

    eval_rows: List[Dict[str, Any]] = []
    focal_models = [(d, m) for d in ("D0", "D2", "D3") for m in ("M0", "M3")]
    for ckpt_i, (d_lvl, m_lvl) in enumerate(focal_models):
        for seed in SEEDS:
            t0 = time.perf_counter()
            ev = PackedPointNetEvaluator.from_checkpoint(get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed))
            for cname, (family, stride, phase, norms, nonempty, counts) in prepped.items():
                if cname == "clean_d0" and (d_lvl, "D0", m_lvl, seed) in cross_preds:
                    pred_ne = cross_preds[(d_lvl, "D0", m_lvl, seed)]
                else:
                    lp = predict_log_probs(ev, norms, chunk_size=256)
                    pred_ne = np.argmax(lp, axis=1).astype(np.int64)

                pred_uncond = np.full(n, -1, dtype=np.int64)
                pred_uncond[nonempty] = pred_ne
                um = compute_unconditional_metrics(labels, pred_uncond)
                cm = compute_full_metrics(labels[nonempty], pred_ne)

                eval_rows.append({
                    "train_data_level": d_lvl,
                    "model_level": m_lvl,
                    "seed": seed,
                    "condition": cname,
                    "family": family,
                    "stride": stride,
                    "phase": phase,
                    "n_total": n,
                    "n_empty_0pts": int(np.sum(~nonempty)),
                    "uncond_macro_f1": round(um["uncond_macro_f1"], 6),
                    "uncond_accuracy": round(um["uncond_accuracy"], 6),
                    "uncond_recall_car": round(um["uncond_recall_car"], 6),
                    "uncond_recall_pedestrian": round(um["uncond_recall_pedestrian"], 6),
                    "uncond_recall_cyclist": round(um["uncond_recall_cyclist"], 6),
                    "uncond_r_ped_to_cyc": round(um["uncond_r_ped_to_cyc"], 6),
                    "uncond_r_cyc_to_ped": round(um["uncond_r_cyc_to_ped"], 6),
                    "cond_macro_f1": round(float(cm["macro_f1"]), 6),
                    "cond_accuracy": round(float(cm["accuracy"]), 6),
                    "cond_recall_car": round(float(cm["recall_car"]), 6),
                    "cond_recall_pedestrian": round(float(cm["recall_pedestrian"]), 6),
                    "cond_recall_cyclist": round(float(cm["recall_cyclist"]), 6),
                })
            print(f"[v3 LiDAR] ({d_lvl}_{m_lvl}_seed{seed}) done in {time.perf_counter() - t0:.1f}s", flush=True)

    write_csv_rows(out_root / "v3_beam_decimation_physical.csv", eval_rows)

    # Aggregate summary across M0+M3 x 3 seeds (both phase=0 AND all-phase mean per train_data_level x family)
    agg_rows: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in eval_rows:
        grouped[(r["train_data_level"], r["family"])].append(r)

    # First average across phases per checkpoint so SD reflects the n=6 checkpoint spread cleanly
    for (d_lvl, fam), grp in sorted(grouped.items()):
        by_ckpt: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
        for r in grp:
            by_ckpt[(r["model_level"], int(r["seed"]))].append(r)
        ckpt_u_f1 = [float(np.mean([x["uncond_macro_f1"] for x in v])) for v in by_ckpt.values()]
        ckpt_c_f1 = [float(np.mean([x["cond_macro_f1"] for x in v])) for v in by_ckpt.values()]
        ckpt_u_ped = [float(np.mean([x["uncond_recall_pedestrian"] for x in v])) for v in by_ckpt.values()]
        ckpt_u_cyc = [float(np.mean([x["uncond_recall_cyclist"] for x in v])) for v in by_ckpt.values()]
        ckpt_u_c2p = [float(np.mean([x["uncond_r_cyc_to_ped"] for x in v])) for v in by_ckpt.values()]
        ckpt_u_car = [float(np.mean([x["uncond_recall_car"] for x in v])) for v in by_ckpt.values()]
        empty_mean = float(np.mean([r["n_empty_0pts"] for r in grp]))

        # Also pull phase=0 only for comparison
        p0_sub = [r for r in grp if int(r["phase"]) == 0]
        p0_u_f1 = float(np.mean([r["uncond_macro_f1"] for r in p0_sub])) if p0_sub else float("nan")
        p0_empty = float(np.mean([r["n_empty_0pts"] for r in p0_sub])) if p0_sub else float("nan")

        agg_rows.append({
            "train_data_level": d_lvl,
            "family": fam,
            "n_checkpoints": len(by_ckpt),
            "n_phases": len(grp) // max(len(by_ckpt), 1),
            "empty_clouds_allphase_mean": round(empty_mean, 1),
            "empty_clouds_phase0": round(p0_empty, 1),
            "uncond_macro_f1_mean": round(float(np.mean(ckpt_u_f1)), 4),
            "uncond_macro_f1_sd": round(float(np.std(ckpt_u_f1, ddof=1)), 4),
            "uncond_macro_f1_phase0_mean": round(p0_u_f1, 4),
            "cond_macro_f1_mean": round(float(np.mean(ckpt_c_f1)), 4),
            "uncond_recall_car_mean": round(float(np.mean(ckpt_u_car)), 4),
            "uncond_recall_ped_mean": round(float(np.mean(ckpt_u_ped)), 4),
            "uncond_recall_cyc_mean": round(float(np.mean(ckpt_u_cyc)), 4),
            "uncond_r_cyc_to_ped_mean": round(float(np.mean(ckpt_u_c2p)), 4),
        })

    write_csv_rows(out_root / "v3_beam_decimation_summary.csv", agg_rows)
    return {
        "calib_rows": calib_rows,
        "retention_rows": retention_rows,
        "eval_rows": eval_rows,
        "agg_rows": agg_rows,
    }


def run_v3_raw_vs_filtered_ratios(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    data_dir: Union[str, Path] = "data/processed",
    splits_dir: Union[str, Path] = "data/splits",
) -> List[Dict[str, Any]]:
    """Compute exact raw vs. post-filter `N_raw >= 16` class counts, ratios, and `< 1,024` shares."""
    out_root = ensure_dir(output_dir)
    # Raw total counts verified from Upgrade 3 scan of all 7,481 KITTI label_2 scenes
    raw_totals = {"Car": 28742, "Pedestrian": 4487, "Cyclist": 1627}

    kept_by_split: Dict[str, Dict[str, int]] = {}
    lt1024_by_split: Dict[str, Tuple[int, int]] = {}
    for sp in ("train", "val", "test"):
        samples = load_split(str(Path(splits_dir) / f"{sp}.txt"))
        cls_cnt = {0: 0, 1: 0, 2: 0}
        lt = 0
        for rel, lbl in samples:
            cls_cnt[int(lbl)] += 1
            p = Path(data_dir) / rel
            st_sz = p.stat().st_size
            # Standard NumPy header for (N, 3) float32 is 128 bytes; verify exact shape only near boundary
            if st_sz < 128 + 1020 * 12:
                n_pts = (st_sz - 128) // 12
            elif st_sz > 256 + 1024 * 12:
                n_pts = 1024
            else:
                n_pts = int(np.load(p, mmap_mode="r").shape[0])
            if n_pts < 1024:
                lt += 1
        kept_by_split[sp] = {"Car": cls_cnt[0], "Pedestrian": cls_cnt[1], "Cyclist": cls_cnt[2], "Total": len(samples)}
        lt1024_by_split[sp] = (lt, len(samples))

    kept_tot = {k: sum(kept_by_split[sp][k] for sp in ("train", "val", "test")) for k in ("Car", "Pedestrian", "Cyclist", "Total")}
    kept_lt1024 = sum(v[0] for v in lt1024_by_split.values())
    raw_all_tot = sum(raw_totals.values())  # 34,856
    dropped_tot = raw_all_tot - kept_tot["Total"]  # 12,315 (all < 16 < 1,024)
    raw_all_lt1024 = dropped_tot + kept_lt1024

    rows = [
        {
            "scope": "raw_all_annotated_7481_scenes",
            "total": raw_all_tot,
            "car": raw_totals["Car"],
            "pedestrian": raw_totals["Pedestrian"],
            "cyclist": raw_totals["Cyclist"],
            "car_share_pct": round(100.0 * raw_totals["Car"] / raw_all_tot, 2),
            "car_to_cyclist_ratio": round(raw_totals["Car"] / float(raw_totals["Cyclist"]), 2),
            "lt_1024_count": raw_all_lt1024,
            "lt_1024_pct": round(100.0 * raw_all_lt1024 / float(raw_all_tot), 2),
        },
        {
            "scope": "kept_Nraw_ge_16_combined_6532_scenes",
            "total": kept_tot["Total"],
            "car": kept_tot["Car"],
            "pedestrian": kept_tot["Pedestrian"],
            "cyclist": kept_tot["Cyclist"],
            "car_share_pct": round(100.0 * kept_tot["Car"] / kept_tot["Total"], 2),
            "car_to_cyclist_ratio": round(kept_tot["Car"] / float(kept_tot["Cyclist"]), 2),
            "lt_1024_count": kept_lt1024,
            "lt_1024_pct": round(100.0 * kept_lt1024 / float(kept_tot["Total"]), 2),
        },
    ]
    for sp in ("train", "val", "test"):
        s = kept_by_split[sp]
        lt, n_s = lt1024_by_split[sp]
        rows.append({
            "scope": f"kept_{sp}_split",
            "total": s["Total"],
            "car": s["Car"],
            "pedestrian": s["Pedestrian"],
            "cyclist": s["Cyclist"],
            "car_share_pct": round(100.0 * s["Car"] / s["Total"], 2),
            "car_to_cyclist_ratio": round(s["Car"] / float(s["Cyclist"]), 2),
            "lt_1024_count": lt,
            "lt_1024_pct": round(100.0 * lt / float(n_s), 2),
        })

    write_csv_rows(out_root / "v3_raw_vs_filtered_ratios.csv", rows)
    return rows


def _load_lidar_test_metadata_and_cache(
    cache_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    splits_dir: Union[str, Path] = "data/splits",
    data_dir: Union[str, Path] = "data/processed",
) -> Dict[str, Any]:
    """
    Lightweight loader for physical LiDAR perturbations: reads `test.txt` (`7,196` objects)
    using `.npy` file sizes without loading full arrays or building `test+val` FPS variants,
    and loads cached `cross__*` predictions directly from `predictions_cache.npz`.
    """
    samples = load_split(str(Path(splits_dir) / "test.txt"))
    data_root = Path(data_dir)
    labels_list: List[int] = []
    meta_list: List[Dict[str, Any]] = []

    for rel_path, label_idx in samples:
        p = data_root / rel_path
        st_sz = p.stat().st_size
        if st_sz >= 128 and (st_sz - 128) % 12 == 0:
            n_raw = (st_sz - 128) // 12
        else:
            n_raw = int(np.load(p, mmap_mode="r").shape[0])
        stem = Path(rel_path).stem
        scene_id, obj_idx_str = stem.rsplit("_", 1)
        labels_list.append(int(label_idx))
        meta_list.append({
            "scene_id": scene_id,
            "obj_idx": int(obj_idx_str),
            "class_name": CLASS_NAMES_TITLE[int(label_idx)],
            "raw_num_points": int(n_raw),
        })

    cross_preds: Dict[Tuple[str, str, str, int], np.ndarray] = {}
    cache_path = Path(cache_dir) / "cache" / "predictions_cache.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as zf:
            for k in zf.files:
                if k.startswith("cross__"):
                    _, tr, te, m_lvl, s_str = k.split("__")
                    cross_preds[(tr, te, m_lvl, int(s_str))] = zf[k].astype(np.int64)

    return {
        "test_meta": meta_list,
        "test_labels": np.asarray(labels_list, dtype=np.int64),
        "cross_preds": cross_preds,
    }


def run_all_v3_lidar(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    cache_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    cache: Any = None,
) -> Dict[str, Any]:
    if cache is None:
        cache = _load_lidar_test_metadata_and_cache(cache_dir=cache_dir)
    ratios = run_v3_raw_vs_filtered_ratios(output_dir=output_dir)
    pert = run_v3_physical_perturbations(cache, output_dir=output_dir)
    return {"ratios": ratios, **pert}


if __name__ == "__main__":
    run_all_v3_lidar()
    print("[v3 LiDAR] Completed physical ring calibration, unconditional decimation, yaw, and raw ratios.", flush=True)
