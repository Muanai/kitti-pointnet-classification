"""
v3 Re-Analysis Module 2: Fair Storage, Leakage Gap Bins, Hierarchical Split-Plot LMM,
Early-Stopping/Val-NLL Audit, Table 3 Simultaneous CIs & VRU McNemar, Within-Seed W0
Mask Overlap, and Off-Diagonal Cross-Density Mixed-Model CIs.

Addresses High Priority Items 2, 3, 4, 5, 6, and 7.
"""

from __future__ import annotations

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy import optimize, stats

from src.deployment.loading import load_pointnet_checkpoint
from src.evaluation.reviewer_upgrades.common import (
    compute_full_metrics,
    ensure_dir,
    load_or_build_prediction_cache,
    write_csv_rows,
)
from src.evaluation.reviewer_upgrades.layer_survival_audit import (
    _extract_masks_and_dead_channels,
    _jaccard_and_dice,
)
from src.evaluation.reviewer_upgrades.runtime_quantization import (
    _quantize_symmetric_per_channel,
    _serialize_storage_sizes_mb,
)
from src.evaluation.reviewer_upgrades.split_leakage import (
    _extract_split_scenes,
    _nearest_frame_distance,
    load_kitti_scene_mapping,
)
from src.evaluation.reviewer_upgrades.statistics_audit import (
    _build_fixed_design,
    _confusion_metrics_batch,
    _majority_vote_preds,
    _mcnemar_exact,
    _scene_confusion_tensor,
    holm_bonferroni_adjust,
)
from src.evaluation.zero_training_upgrades import (
    DATA_LEVELS,
    DATA_LEVEL_ORDER,
    MODEL_LEVELS,
    MODEL_LEVEL_ORDER,
    PRUNABLE_LAYER_NAMES,
    SEEDS,
    PackedPointNetEvaluator,
    get_checkpoint_path,
    load_clean_epoch100_rows,
)


# ---------------------------------------------------------------------------
# Item 2: Fair Storage Comparators
# ---------------------------------------------------------------------------

def run_v3_storage_comparators(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    checkpoints_dir: Union[str, Path] = "checkpoints",
) -> List[Dict[str, Any]]:
    """
    Compute exact storage footprints across M0..M3 (averaged over all 4 data levels x 3 seeds = 12
    runs per M level, and separately D0-only 3 seeds to verify zero D-dependence) and report fair
    same-sparsity-level M3 comparators alongside M0 baselines.
    """
    import io
    raw_rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                ckpt_path = get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed)
                model = load_pointnet_checkpoint(ckpt_path)
                sdict = _serialize_storage_sizes_mb(model, ckpt_path)

                # Also compute unfolded sparse FP16 .npz (keeping BN scalars separate as in v1 footprint script)
                sd = model.state_dict()
                unfolded_fp16: Dict[str, np.ndarray] = {}
                for name, tensor in sd.items():
                    if name.endswith(".weight") and any(name.startswith(f"{ln}.") for ln in PRUNABLE_LAYER_NAMES):
                        arr = tensor.detach().cpu().numpy().reshape(-1)
                        nz = np.flatnonzero(arr != 0.0).astype(np.uint32)
                        unfolded_fp16[f"{name}.idx"] = nz
                        unfolded_fp16[f"{name}.val"] = arr[nz].astype(np.float16)
                    elif tensor.is_floating_point():
                        unfolded_fp16[name] = tensor.detach().cpu().numpy().astype(np.float16)
                buf = io.BytesIO()
                np.savez_compressed(buf, **unfolded_fp16)
                sdict["sparse_fp16_unfolded_npz_mb"] = len(buf.getvalue()) / float(1024 * 1024)

                # Pruned dense FP16 (w!=0 masking preserved) + gzip using standard torch.save
                raw_rows.append({"data_level": d_lvl, "model_level": m_lvl, "seed": seed, **sdict})

    m0_rows = [r for r in raw_rows if r["model_level"] == "M0"]
    m0_fp32_pt = float(np.mean([r["dense_fp32_pt_mb"] for r in m0_rows]))
    m0_fp16_pt = float(np.mean([r["dense_fp16_pt_mb"] for r in m0_rows]))
    m0_fp16_gz = float(np.mean([r["dense_fp16_gzip_mb"] for r in m0_rows]))

    summary: List[Dict[str, Any]] = []
    keys = [
        "raw_ckpt_pt_mb",
        "dense_fp32_pt_mb",
        "dense_fp16_pt_mb",
        "dense_fp16_gzip_mb",
        "dense_fp16_npz_mb",
        "dense_int8_npz_mb",
        "sparse_fp32_npz_mb",
        "sparse_fp16_unfolded_npz_mb",
        "sparse_fp16_npz_mb",
        "sparse_int8_npz_mb",
    ]
    for m_lvl in MODEL_LEVEL_ORDER:
        sub_all = [r for r in raw_rows if r["model_level"] == m_lvl]
        sub_d0 = [r for r in sub_all if r["data_level"] == "D0"]
        rec: Dict[str, Any] = {
            "model_level": m_lvl,
            "remaining_ratio": MODEL_LEVELS[m_lvl]["remaining_ratio"],
            "n_runs": len(sub_all),
        }
        for k in keys:
            rec[f"{k}_d0"] = round(float(np.mean([r[k] for r in sub_d0])), 4)
            rec[f"{k}_all12"] = round(float(np.mean([r[k] for r in sub_all])), 4)

        same_fp16_gz = rec["dense_fp16_gzip_mb_all12"]
        same_fp16_npz = rec["dense_fp16_npz_mb_all12"]
        same_int8_npz = rec["dense_int8_npz_mb_all12"]
        sp16_unf = rec["sparse_fp16_unfolded_npz_mb_all12"]
        sp16_fld = rec["sparse_fp16_npz_mb_all12"]
        sp8 = rec["sparse_int8_npz_mb_all12"]

        # Exact compression factors
        rec["sp16_unfolded_vs_m0_fp32_x"] = round(m0_fp32_pt / sp16_unf, 2)
        rec["sp16_unfolded_vs_m0_fp16_x"] = round(m0_fp16_pt / sp16_unf, 2)
        rec["sp16_folded_vs_m0_fp32_x"] = round(m0_fp32_pt / sp16_fld, 2)
        rec["sp16_folded_vs_m0_fp16_x"] = round(m0_fp16_pt / sp16_fld, 2)
        rec["sp16_unfolded_vs_sameM_fp16_gzip_x"] = round(same_fp16_gz / sp16_unf, 2)
        rec["sp16_folded_vs_sameM_fp16_gzip_x"] = round(same_fp16_gz / sp16_fld, 2)
        rec["sp16_folded_vs_sameM_fp16_npz_x"] = round(same_fp16_npz / sp16_fld, 2)
        rec["sp8_vs_sameM_fp16_gzip_x"] = round(same_fp16_gz / sp8, 2)
        rec["sp8_vs_m0_fp16_gzip_x"] = round(m0_fp16_gz / sp8, 2)
        rec["sp8_vs_sameM_dense_int8_npz_x"] = round(same_int8_npz / sp8, 2)
        summary.append(rec)

    write_csv_rows(Path(output_dir) / "v3_storage_comparators.csv", summary)
    return summary


# ---------------------------------------------------------------------------
# Item 3: Split Leakage Gap Bins + Scene-Bootstrap CIs + Drive-Disjoint
# ---------------------------------------------------------------------------

def _scene_bootstrap_bin(
    scene_indices_sub: np.ndarray,
    y_sub: np.ndarray,
    preds_by_seed: Sequence[np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute scene-cluster bootstrap 95% CIs within an arbitrary subset of objects."""
    if len(y_sub) == 0:
        return {
            "n_scenes": 0,
            "acc_mean": float("nan"),
            "acc_ci95_low": float("nan"),
            "acc_ci95_high": float("nan"),
            "acc_boot": np.zeros(n_boot, dtype=np.float64),
            "f1_mean": float("nan"),
            "f1_ci95_low": float("nan"),
            "f1_ci95_high": float("nan"),
            "f1_boot": np.zeros(n_boot, dtype=np.float64),
        }
    uniq_s, inv_s = np.unique(scene_indices_sub, return_inverse=True)
    n_sc = len(uniq_s)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_sc, np.full(n_sc, 1.0 / n_sc), size=n_boot).astype(np.float64)

    boot_acc = np.zeros(n_boot, dtype=np.float64)
    boot_f1 = np.zeros(n_boot, dtype=np.float64)
    pt_acc = 0.0
    pt_f1 = 0.0
    k_seeds = float(len(preds_by_seed))

    for p_sub in preds_by_seed:
        c_sc = _scene_confusion_tensor(inv_s, n_sc, y_sub, p_sub)
        pt = _confusion_metrics_batch(c_sc.sum(axis=0, keepdims=True))
        pt_acc += float(pt["accuracy"][0]) / k_seeds
        pt_f1 += float(pt["macro_f1"][0]) / k_seeds

        c_b = (weights @ c_sc.reshape(n_sc, 9)).reshape(n_boot, 3, 3)
        bm = _confusion_metrics_batch(c_b)
        boot_acc += bm["accuracy"] / k_seeds
        boot_f1 += bm["macro_f1"] / k_seeds

    acc_ci = np.percentile(boot_acc, [2.5, 97.5])
    f1_ci = np.percentile(boot_f1, [2.5, 97.5])
    return {
        "n_scenes": int(n_sc),
        "acc_mean": pt_acc,
        "acc_ci95_low": float(acc_ci[0]),
        "acc_ci95_high": float(acc_ci[1]),
        "acc_boot": boot_acc,
        "f1_mean": pt_f1,
        "f1_ci95_low": float(f1_ci[0]),
        "f1_ci95_high": float(f1_ci[1]),
        "f1_boot": boot_f1,
    }


def run_v3_split_leakage(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    base_data_dir: Union[str, Path] = "data",
    mapping_dir: Union[str, Path] = "data/devkit_object/mapping",
    n_boot: int = 2000,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Audit split leakage using meaningful gap bins (<=2, 3-10, >10, disjoint) + disjoint class counts."""
    out_root = ensure_dir(output_dir)
    scene_map = load_kitti_scene_mapping(mapping_dir)
    splits_dir = Path(base_data_dir) / "splits"
    train_scenes = _extract_split_scenes(splits_dir / "train.txt")

    train_frames_by_drive: Dict[str, List[int]] = defaultdict(list)
    for sid in train_scenes:
        info = scene_map[sid]
        train_frames_by_drive[info["drive"]].append(info["frame_num"])
    for drv in train_frames_by_drive:
        train_frames_by_drive[drv].sort()

    test_meta = cache["test_meta"]
    test_labels = cache["test_labels"]
    matched_preds = cache["matched_preds"]

    scene_ids = [m["scene_id"] for m in test_meta]
    uniq_scenes = sorted(set(scene_ids))
    scene_to_idx = {sid: i for i, sid in enumerate(uniq_scenes)}
    scene_indices = np.asarray([scene_to_idx[sid] for sid in scene_ids], dtype=np.int64)

    min_dist = np.empty(len(test_meta), dtype=np.float64)
    drives = []
    for idx, m in enumerate(test_meta):
        info = scene_map[m["scene_id"]]
        min_dist[idx] = _nearest_frame_distance(info["frame_num"], train_frames_by_drive.get(info["drive"], []))
        drives.append(info["drive"])

    bin_schemes = [
        ("primary_4bin", [
            ("le_2", (min_dist >= 0.0) & (min_dist <= 2.0)),
            ("gap_3_10", (min_dist >= 3.0) & (min_dist <= 10.0)),
            ("gt_10", np.isfinite(min_dist) & (min_dist > 10.0)),
            ("disjoint_drive", np.isinf(min_dist)),
        ]),
        ("fine_bins", [
            ("le_2", (min_dist >= 0.0) & (min_dist <= 2.0)),
            ("gap_3_5", (min_dist >= 3.0) & (min_dist <= 5.0)),
            ("gap_6_10", (min_dist >= 6.0) & (min_dist <= 10.0)),
            ("gap_11_20", (min_dist >= 11.0) & (min_dist <= 20.0)),
            ("gt_20", np.isfinite(min_dist) & (min_dist > 20.0)),
            ("disjoint_drive", np.isinf(min_dist)),
        ]),
    ]
    focal_cells = [
        ("D0", "M0"), ("D0", "M3"), ("D1", "M2"),
        ("D2", "M0"), ("D2", "M2"), ("D2", "M3"),
        ("D3", "M0"), ("D3", "M3"),
    ]

    bin_rows: List[Dict[str, Any]] = []
    for scheme_name, bins in bin_schemes:
        boot_store: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for bin_idx, (bname, mask) in enumerate(bins):
            y_sub = test_labels[mask]
            sc_sub = scene_indices[mask]
            n_car = int((y_sub == 0).sum())
            n_ped = int((y_sub == 1).sum())
            n_cyc = int((y_sub == 2).sum())
            for d_lvl, m_lvl in focal_cells:
                preds_sub = [matched_preds[(d_lvl, m_lvl, s)][mask] for s in SEEDS]
                # Exact scene bootstrap (note disjoint_drive has only n=22 objects / small scenes, still report CIs for finite bins)
                bs = _scene_bootstrap_bin(sc_sub, y_sub, preds_sub, n_boot=n_boot, seed=42 + bin_idx)
                boot_store[(bname, d_lvl, m_lvl)] = bs

                bin_rows.append({
                    "scheme": scheme_name,
                    "gap_bin": bname,
                    "cell": f"{d_lvl}_{m_lvl}",
                    "n_scenes": bs["n_scenes"],
                    "n_objects": int(len(y_sub)),
                    "n_car": n_car,
                    "n_pedestrian": n_ped,
                    "n_cyclist": n_cyc,
                    "accuracy_mean": round(bs["acc_mean"], 6),
                    "accuracy_ci95_low": round(bs["acc_ci95_low"], 6),
                    "accuracy_ci95_high": round(bs["acc_ci95_high"], 6),
                    "macro_f1_mean": round(bs["f1_mean"], 6),
                    "macro_f1_ci95_low": round(bs["f1_ci95_low"], 6),
                    "macro_f1_ci95_high": round(bs["f1_ci95_high"], 6),
                })

        # Contrast >10 minus <=2 (primary_4bin) and >20 minus <=2 (fine_bins)
        far_key = "gt_10" if scheme_name == "primary_4bin" else "gt_20"
        for d_lvl, m_lvl in focal_cells:
            if (far_key, d_lvl, m_lvl) not in boot_store or ("le_2", d_lvl, m_lvl) not in boot_store:
                continue
            near_b = boot_store[("le_2", d_lvl, m_lvl)]
            far_b = boot_store[(far_key, d_lvl, m_lvl)]
            d_acc = far_b["acc_boot"] - near_b["acc_boot"]
            d_f1 = far_b["f1_boot"] - near_b["f1_boot"]
            acc_ci = np.percentile(d_acc, [2.5, 97.5])
            f1_ci = np.percentile(d_f1, [2.5, 97.5])
            bin_rows.append({
                "scheme": scheme_name,
                "gap_bin": f"contrast_{far_key}_minus_le2",
                "cell": f"{d_lvl}_{m_lvl}",
                "n_scenes": f"{far_b['n_scenes']} vs {near_b['n_scenes']}",
                "n_objects": "",
                "n_car": "",
                "n_pedestrian": "",
                "n_cyclist": "",
                "accuracy_mean": round(far_b["acc_mean"] - near_b["acc_mean"], 6),
                "accuracy_ci95_low": round(float(acc_ci[0]), 6),
                "accuracy_ci95_high": round(float(acc_ci[1]), 6),
                "macro_f1_mean": round(far_b["f1_mean"] - near_b["f1_mean"], 6),
                "macro_f1_ci95_low": round(float(f1_ci[0]), 6),
                "macro_f1_ci95_high": round(float(f1_ci[1]), 6),
            })

    # Detailed drive-disjoint breakdown (22 objects across 6 drives)
    disj_mask = np.isinf(min_dist)
    disj_indices = np.where(disj_mask)[0]
    y_disj = test_labels[disj_mask]
    n_disj_drives = len({drives[int(i)] for i in disj_indices})
    n_disj_scenes = len({test_meta[int(i)]["scene_id"] for i in disj_indices})

    disjoint_rows: List[Dict[str, Any]] = []
    for d_lvl, m_lvl in focal_cells:
        per_seed_err = []
        car_ok, ped_ok, cyc_ok = [], [], []
        for s in SEEDS:
            pr = matched_preds[(d_lvl, m_lvl, s)][disj_mask]
            per_seed_err.append(int(np.sum(pr != y_disj)))
            car_ok.append(int(np.sum((pr == 0) & (y_disj == 0))))
            ped_ok.append(int(np.sum((pr == 1) & (y_disj == 1))))
            cyc_ok.append(int(np.sum((pr == 2) & (y_disj == 2))))
        disjoint_rows.append({
            "cell": f"{d_lvl}_{m_lvl}",
            "n_drives": n_disj_drives,
            "n_scenes": n_disj_scenes,
            "n_objects": int(len(y_disj)),
            "n_car": int((y_disj == 0).sum()),
            "n_pedestrian": int((y_disj == 1).sum()),
            "n_cyclist": int((y_disj == 2).sum()),
            "total_errors_by_seed": "/".join(str(e) for e in per_seed_err),
            "mean_correct": round(float(len(y_disj) - np.mean(per_seed_err)), 3),
            "accuracy_mean": round(float(1.0 - np.mean(per_seed_err) / len(y_disj)), 4),
            "car_correct_by_seed": "/".join(str(x) for x in car_ok),
            "ped_correct_by_seed": "/".join(str(x) for x in ped_ok),
            "cyc_correct_by_seed": "/".join(str(x) for x in cyc_ok),
        })

    write_csv_rows(out_root / "v3_leakage_gap_bins.csv", bin_rows)
    write_csv_rows(out_root / "v3_leakage_disjoint_details.csv", disjoint_rows)
    return bin_rows, disjoint_rows


# ---------------------------------------------------------------------------
# Item 4: Hierarchical Trajectory LMM + Paired Checkpoint Audit + Val NLL
# ---------------------------------------------------------------------------

def _eval_hierarchical_lmm(
    y: np.ndarray,
    X: np.ndarray,
    Z_seed: np.ndarray,
    Z_traj: np.ndarray,
    lam_seed: float,
    lam_traj: float,
    reml: bool,
) -> Dict[str, Any]:
    """Evaluate 2-random-effect profiled REML or ML criterion: V = I + ls*Zs*Zs^T + lt*Zt*Zt^T."""
    n, p = X.shape
    ls = max(0.0, float(lam_seed))
    lt = max(0.0, float(lam_traj))
    V = np.eye(n, dtype=np.float64) + ls * (Z_seed @ Z_seed.T) + lt * (Z_traj @ Z_traj.T)
    L = np.linalg.cholesky(V)
    logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))

    Linv_X = np.linalg.solve(L, X)
    Linv_y = np.linalg.solve(L, y)
    XtVinvX = Linv_X.T @ Linv_X
    L_x = np.linalg.cholesky(XtVinvX)
    logdet_x = 2.0 * float(np.sum(np.log(np.diag(L_x))))
    beta = np.linalg.solve(XtVinvX, Linv_X.T @ Linv_y)
    resid = Linv_y - Linv_X @ beta
    rss = float(resid @ resid)

    denom = float(n - p) if reml else float(n)
    sigma2_e = max(rss / denom, 1e-18)
    sigma2_seed = ls * sigma2_e
    sigma2_traj = lt * sigma2_e
    if reml:
        neg2ll = denom * math.log(sigma2_e) + logdet_V + logdet_x + denom * (1.0 + math.log(2.0 * math.pi))
    else:
        neg2ll = denom * math.log(sigma2_e) + logdet_V + denom * (1.0 + math.log(2.0 * math.pi))

    return {
        "lam_seed": ls,
        "lam_traj": lt,
        "neg2ll": neg2ll,
        "sigma2_e": sigma2_e,
        "sigma2_seed": sigma2_seed,
        "sigma2_traj": sigma2_traj,
        "beta": beta,
        "cov_beta": sigma2_e * np.linalg.inv(XtVinvX),
    }


def fit_hierarchical_trajectory_lmm(
    records: Sequence[Dict[str, Any]],
    target_metric: str = "macro_f1",
    mode: str = "full",
    reml: bool = True,
) -> Dict[str, Any]:
    """
    Fit `y_{ijk} = X beta + u_k(seed) + v_{ik}(seed x D) + eps_{ijk}` checking all
    boundary regimes `(0,0), (ls>0,0), (0,lt>0), (ls>0,lt>0)` and flagging singularity.
    """
    y = np.asarray([float(r[target_metric]) for r in records], dtype=np.float64)
    d_lvls = [str(r["data_level"]) for r in records]
    m_lvls = [str(r["model_level"]) for r in records]
    seeds = [int(r["seed"]) for r in records]
    trajs = [(int(r["seed"]), str(r["data_level"])) for r in records]

    uniq_seeds = sorted(set(seeds))
    uniq_trajs = sorted(set(trajs))
    X = _build_fixed_design(d_lvls, m_lvls, mode=mode)

    Z_seed = np.zeros((len(records), len(uniq_seeds)), dtype=np.float64)
    for i, s in enumerate(seeds):
        Z_seed[i, uniq_seeds.index(s)] = 1.0

    Z_traj = np.zeros((len(records), len(uniq_trajs)), dtype=np.float64)
    for i, tr in enumerate(trajs):
        Z_traj[i, uniq_trajs.index(tr)] = 1.0

    cands: List[Dict[str, Any]] = []
    # 1. Exact boundary (0, 0)
    cands.append(_eval_hierarchical_lmm(y, X, Z_seed, Z_traj, 0.0, 0.0, reml=reml))

    # 2. Boundary (ls >= 0, 0)
    opt_s = optimize.minimize_scalar(
        lambda t: _eval_hierarchical_lmm(y, X, Z_seed, Z_traj, math.expm1(t), 0.0, reml=reml)["neg2ll"],
        bounds=(0.0, math.log1p(1e4)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    cands.append(_eval_hierarchical_lmm(y, X, Z_seed, Z_traj, math.expm1(float(opt_s.x)), 0.0, reml=reml))

    # 3. Boundary (0, lt >= 0)
    opt_t = optimize.minimize_scalar(
        lambda t: _eval_hierarchical_lmm(y, X, Z_seed, Z_traj, 0.0, math.expm1(t), reml=reml)["neg2ll"],
        bounds=(0.0, math.log1p(1e4)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    cands.append(_eval_hierarchical_lmm(y, X, Z_seed, Z_traj, 0.0, math.expm1(float(opt_t.x)), reml=reml))

    # 4. 2D bounded L-BFGS-B in log1p space from multiple starts
    for init in [(0.1, 0.1), (0.5, 0.5), (0.01, 1.0), (1.0, 0.01)]:
        res2 = optimize.minimize(
            lambda uv: _eval_hierarchical_lmm(y, X, Z_seed, Z_traj, math.expm1(uv[0]), math.expm1(uv[1]), reml=reml)["neg2ll"],
            x0=np.log1p(np.asarray(init, dtype=np.float64)),
            bounds=[(0.0, math.log1p(1e4)), (0.0, math.log1p(1e4))],
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-10},
        )
        cands.append(
            _eval_hierarchical_lmm(
                y, X, Z_seed, Z_traj, math.expm1(float(res2.x[0])), math.expm1(float(res2.x[1])), reml=reml
            )
        )

    best = min(cands, key=lambda d: d["neg2ll"])
    tot_var = best["sigma2_seed"] + best["sigma2_traj"] + best["sigma2_e"]
    icc_seed = best["sigma2_seed"] / tot_var if tot_var > 0 else 0.0
    icc_traj = best["sigma2_traj"] / tot_var if tot_var > 0 else 0.0
    icc_within_traj = (best["sigma2_seed"] + best["sigma2_traj"]) / tot_var if tot_var > 0 else 0.0
    seed_zero = best["lam_seed"] < 1e-7
    traj_zero = best["lam_traj"] < 1e-7
    return {
        **best,
        "res_zero": cands[0],
        "res_seed_only": cands[1],
        "icc_seed": icc_seed,
        "icc_traj": icc_traj,
        "icc_within_traj": icc_within_traj,
        "is_singular": bool(seed_zero or traj_zero),
        "seed_at_boundary": bool(seed_zero),
        "traj_at_boundary": bool(traj_zero),
        "n": len(y),
        "p": X.shape[1],
        "k_seeds": len(uniq_seeds),
        "k_trajs": len(uniq_trajs),
    }


def _split_plot_anova(records: Sequence[Dict[str, Any]], target_metric: str) -> Dict[str, Any]:
    """Exact balanced split-plot ANOVA decomposition (whole-plot: D, block: Seed, subplot: M, D x M)."""
    arr = np.zeros((len(SEEDS), len(DATA_LEVEL_ORDER), len(MODEL_LEVEL_ORDER)), dtype=np.float64)
    for r in records:
        si = SEEDS.index(int(r["seed"]))
        di = DATA_LEVEL_ORDER.index(str(r["data_level"]))
        mi = MODEL_LEVEL_ORDER.index(str(r["model_level"]))
        arr[si, di, mi] = float(r[target_metric])

    S, D, M = arr.shape
    grand = np.mean(arr)
    ss_total = float(np.sum((arr - grand) ** 2))
    mean_s = np.mean(arr, axis=(1, 2), keepdims=True)
    mean_d = np.mean(arr, axis=(0, 2), keepdims=True)
    mean_sd = np.mean(arr, axis=2, keepdims=True)
    mean_m = np.mean(arr, axis=(0, 1), keepdims=True)
    mean_dm = np.mean(arr, axis=0, keepdims=True)

    ss_seed = float(D * M * np.sum((mean_s - grand) ** 2))        # df = 2
    ss_d = float(S * M * np.sum((mean_d - grand) ** 2))           # df = 3
    ss_wp_err = float(M * np.sum((mean_sd - mean_s - mean_d + grand) ** 2))  # df = 6 (Seed x D)
    ss_m = float(S * D * np.sum((mean_m - grand) ** 2))           # df = 3
    ss_dm = float(S * np.sum((mean_dm - mean_d - mean_m + grand) ** 2))      # df = 9
    ss_sp_err = float(np.sum((arr - mean_sd - mean_dm + mean_d) ** 2))       # df = 24

    ms_seed = ss_seed / (S - 1)
    ms_d = ss_d / (D - 1)
    ms_wp_err = ss_wp_err / ((S - 1) * (D - 1))
    ms_m = ss_m / (M - 1)
    ms_dm = ss_dm / ((D - 1) * (M - 1))
    ms_sp_err = ss_sp_err / ((S - 1) * D * (M - 1))

    f_d_wp = ms_d / max(ms_wp_err, 1e-18)
    p_d_wp = float(stats.f.sf(f_d_wp, D - 1, (S - 1) * (D - 1)))
    f_m_sp = ms_m / max(ms_sp_err, 1e-18)
    p_m_sp = float(stats.f.sf(f_m_sp, M - 1, (S - 1) * D * (M - 1)))
    f_dm_sp = ms_dm / max(ms_sp_err, 1e-18)
    p_dm_sp = float(stats.f.sf(f_dm_sp, (D - 1) * (M - 1), (S - 1) * D * (M - 1)))
    f_traj_vs_sp = ms_wp_err / max(ms_sp_err, 1e-18)
    p_traj_vs_sp = float(stats.f.sf(f_traj_vs_sp, (S - 1) * (D - 1), (S - 1) * D * (M - 1)))
    f_seed_vs_wp = ms_seed / max(ms_wp_err, 1e-18)
    p_seed_vs_wp = float(stats.f.sf(f_seed_vs_wp, S - 1, (S - 1) * (D - 1)))

    return {
        "ms_seed": ms_seed,
        "ms_d": ms_d,
        "ms_wp_err_seed_x_d": ms_wp_err,
        "ms_m": ms_m,
        "ms_dm": ms_dm,
        "ms_sp_err": ms_sp_err,
        "f_seed_vs_wp": f_seed_vs_wp,
        "p_seed_vs_wp": p_seed_vs_wp,
        "f_traj_vs_sp": f_traj_vs_sp,
        "p_traj_vs_sp": p_traj_vs_sp,
        "f_d_splitplot": f_d_wp,
        "p_d_splitplot": p_d_wp,
        "f_m_splitplot": f_m_sp,
        "p_m_splitplot": p_m_sp,
        "f_dm_splitplot": f_dm_sp,
        "p_dm_splitplot": p_dm_sp,
    }


def run_v3_hierarchical_lmm_and_protocol(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    checkpoints_dir: Union[str, Path] = "checkpoints",
    results_csv: Union[str, Path] = "outputs/results.csv",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run hierarchical LMM, paired protocol diffs, and stopping-epoch / val-NLL audit."""
    out_root = ensure_dir(output_dir)
    matched_preds = cache["matched_preds"]
    labels = cache["test_labels"]

    clean_best: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                m = compute_full_metrics(labels, matched_preds[(d_lvl, m_lvl, seed)])
                clean_best.append({
                    "data_level": d_lvl,
                    "model_level": m_lvl,
                    "seed": seed,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                })
    clean_ep100 = load_clean_epoch100_rows(results_csv)

    # 1. Hierarchical LMM + Split-Plot ANOVA
    lmm_rows: List[Dict[str, Any]] = []
    for ds_name, rows in [("best_round", clean_best), ("epoch100", clean_ep100)]:
        for metric in ("macro_f1", "accuracy"):
            reml_full = fit_hierarchical_trajectory_lmm(rows, target_metric=metric, mode="full", reml=True)
            sp = _split_plot_anova(rows, target_metric=metric)

            ml_full = fit_hierarchical_trajectory_lmm(rows, target_metric=metric, mode="full", reml=False)
            ml_add = fit_hierarchical_trajectory_lmm(rows, target_metric=metric, mode="additive", reml=False)
            ml_data = fit_hierarchical_trajectory_lmm(rows, target_metric=metric, mode="data_only", reml=False)
            ml_model = fit_hierarchical_trajectory_lmm(rows, target_metric=metric, mode="model_only", reml=False)

            lrt_traj = max(0.0, reml_full["res_seed_only"]["neg2ll"] - reml_full["neg2ll"])
            lrt_rand_both = max(0.0, reml_full["res_zero"]["neg2ll"] - reml_full["neg2ll"])
            p_lrt_traj = 0.5 * float(stats.chi2.sf(lrt_traj, df=1)) if lrt_traj > 1e-10 else 1.0

            lrt_inter = max(0.0, ml_add["neg2ll"] - ml_full["neg2ll"])
            lrt_data = max(0.0, ml_model["neg2ll"] - ml_add["neg2ll"])
            lrt_model = max(0.0, ml_data["neg2ll"] - ml_add["neg2ll"])

            beta = reml_full["beta"]
            cov_b = reml_full["cov_beta"]

            def _wald_f(idxs: List[int], df_den: int) -> Tuple[float, int, int, float]:
                b_sub = beta[idxs]
                c_sub = cov_b[np.ix_(idxs, idxs)]
                f_val = float(b_sub.T @ np.linalg.inv(c_sub) @ b_sub) / float(len(idxs))
                return f_val, len(idxs), df_den, float(stats.f.sf(f_val, len(idxs), df_den))

            # Under REML split-plot structure: D uses df_den=6 (whole-plot) if traj>0 else 24 (or 30)
            df_wp = 6 if not reml_full["traj_at_boundary"] else 24
            f_d_w, df1_d, df2_d, p_d_w = _wald_f([1, 2, 3], df_wp)
            f_m_w, df1_m, df2_m, p_m_w = _wald_f([4, 5, 6], 24)
            f_i_w, df1_i, df2_i, p_i_w = _wald_f(list(range(7, 16)), 24)

            terms = [
                ("Random_Seed_Intercept", lrt_rand_both, 1, sp["p_seed_vs_wp"], sp["f_seed_vs_wp"], 2, 6, sp["p_seed_vs_wp"]),
                ("Random_Trajectory_Seed_x_D", lrt_traj, 1, p_lrt_traj, sp["f_traj_vs_sp"], 6, 24, sp["p_traj_vs_sp"]),
                ("Fixed_Data_WholePlot", lrt_data, 3, float(stats.chi2.sf(lrt_data, 3)), sp["f_d_splitplot"], 3, 6, sp["p_d_splitplot"]),
                ("Fixed_Model_SubPlot", lrt_model, 3, float(stats.chi2.sf(lrt_model, 3)), sp["f_m_splitplot"], 3, 24, sp["p_m_splitplot"]),
                ("Fixed_Data_x_Model_SubPlot", lrt_inter, 9, float(stats.chi2.sf(lrt_inter, 9)), sp["f_dm_splitplot"], 9, 24, sp["p_dm_splitplot"]),
                ("REML_Wald_Data", lrt_data, 3, float(stats.chi2.sf(lrt_data, 3)), f_d_w, df1_d, df2_d, p_d_w),
                ("REML_Wald_Model", lrt_model, 3, float(stats.chi2.sf(lrt_model, 3)), f_m_w, df1_m, df2_m, p_m_w),
                ("REML_Wald_Data_x_Model", lrt_inter, 9, float(stats.chi2.sf(lrt_inter, 9)), f_i_w, df1_i, df2_i, p_i_w),
            ]
            for term, lrt_v, df_l, p_l, f_v, dn, dd, p_f in terms:
                lmm_rows.append({
                    "dataset": ds_name,
                    "metric": metric,
                    "term": term,
                    "sigma_seed": round(math.sqrt(reml_full["sigma2_seed"]), 6),
                    "sigma_traj": round(math.sqrt(reml_full["sigma2_traj"]), 6),
                    "sigma_resid": round(math.sqrt(reml_full["sigma2_e"]), 6),
                    "icc_seed": round(reml_full["icc_seed"], 4),
                    "icc_traj": round(reml_full["icc_traj"], 4),
                    "icc_within_traj": round(reml_full["icc_within_traj"], 4),
                    "is_singular": int(reml_full["is_singular"]),
                    "seed_at_boundary": int(reml_full["seed_at_boundary"]),
                    "traj_at_boundary": int(reml_full["traj_at_boundary"]),
                    "reml_neg2ll": round(reml_full["neg2ll"], 4),
                    "ml_lrt_chi2": round(lrt_v, 4),
                    "ml_lrt_p": float(f"{p_l:.6g}"),
                    "F_val": round(f_v, 4),
                    "df_num": dn,
                    "df_den": dd,
                    "F_p": float(f"{p_f:.6g}"),
                })

    write_csv_rows(out_root / "v3_hierarchical_lmm.csv", lmm_rows)

    # 2. Direct paired comparison (best_round - epoch100)
    b_map = {(r["data_level"], r["model_level"], int(r["seed"])): r for r in clean_best}
    e_map = {(r["data_level"], r["model_level"], int(r["seed"])): r for r in clean_ep100}
    paired_diffs_rec: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                k = (d_lvl, m_lvl, seed)
                paired_diffs_rec.append({
                    "data_level": d_lvl,
                    "model_level": m_lvl,
                    "seed": seed,
                    "best_macro_f1": float(b_map[k]["macro_f1"]),
                    "ep100_macro_f1": float(e_map[k]["macro_f1"]),
                    "diff_macro_f1": float(b_map[k]["macro_f1"]) - float(e_map[k]["macro_f1"]),
                    "diff_accuracy": float(b_map[k]["accuracy"]) - float(e_map[k]["accuracy"]),
                })

    # Also test split-plot ANOVA on the paired difference `diff_macro_f1` itself!
    diff_sp = _split_plot_anova(paired_diffs_rec, "diff_macro_f1")

    def _summarize_diff(scope: str, group: str, sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        df1 = np.asarray([r["diff_macro_f1"] for r in sub], dtype=np.float64)
        da = np.asarray([r["diff_accuracy"] for r in sub], dtype=np.float64)
        n = len(df1)
        m1, sd1 = float(np.mean(df1)), float(np.std(df1, ddof=1))
        se1 = sd1 / math.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, n - 1))
        t_val, p_val = stats.ttest_1samp(df1, popmean=0.0)
        try:
            _, w_p = stats.wilcoxon(df1)
        except Exception:
            w_p = 1.0
        return {
            "scope": scope,
            "group": group,
            "n": n,
            "best_macro_f1_mean": round(float(np.mean([r["best_macro_f1"] for r in sub])), 6),
            "ep100_macro_f1_mean": round(float(np.mean([r["ep100_macro_f1"] for r in sub])), 6),
            "diff_macro_f1_mean": round(m1, 6),
            "diff_macro_f1_sd": round(sd1, 6),
            "diff_macro_f1_ci95_low": round(m1 - t_crit * se1, 6),
            "diff_macro_f1_ci95_high": round(m1 + t_crit * se1, 6),
            "cohens_dz": round(m1 / sd1, 4) if sd1 > 0 else 0.0,
            "paired_t": round(float(t_val), 4),
            "paired_t_p": float(f"{float(p_val):.6g}"),
            "wilcoxon_p": float(f"{float(w_p):.6g}"),
            "diff_accuracy_mean": round(float(np.mean(da)), 6),
            "diff_sp_F_dm": round(diff_sp["f_dm_splitplot"], 4) if scope == "overall" else "",
            "diff_sp_p_dm": float(f"{diff_sp['p_dm_splitplot']:.6g}") if scope == "overall" else "",
            "diff_sp_p_d": float(f"{diff_sp['p_d_splitplot']:.6g}") if scope == "overall" else "",
            "diff_sp_p_m": float(f"{diff_sp['p_m_splitplot']:.6g}") if scope == "overall" else "",
        }

    paired_rows: List[Dict[str, Any]] = [_summarize_diff("overall", "All_48", paired_diffs_rec)]
    for d_lvl in DATA_LEVEL_ORDER:
        paired_rows.append(_summarize_diff("by_data", d_lvl, [r for r in paired_diffs_rec if r["data_level"] == d_lvl]))
    for m_lvl in MODEL_LEVEL_ORDER:
        paired_rows.append(_summarize_diff("by_model", m_lvl, [r for r in paired_diffs_rec if r["model_level"] == m_lvl]))
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            paired_rows.append(_summarize_diff("cell", f"{d_lvl}_{m_lvl}", [r for r in paired_diffs_rec if r["data_level"] == d_lvl and r["model_level"] == m_lvl]))

    write_csv_rows(out_root / "v3_checkpoint_paired_diff.csv", paired_rows)

    # 3. Exact stopping epoch + validation Car vs VRU NLL decomposition across all 48 checkpoints
    val_labels = cache["val_labels"]
    val_variants = cache["val_variants"]
    val_lp_map = cache.get("val_log_probs", {})

    stop_rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        val_objs = val_variants[d_lvl]
        for m_lvl in MODEL_LEVEL_ORDER:
            r_idx = MODEL_LEVELS[m_lvl]["round_idx"]
            for seed in SEEDS:
                ckpt_path = get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed)
                raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                sd = raw_ckpt["model_state_dict"] if "model_state_dict" in raw_ckpt else raw_ckpt
                nb = int(sd["bn1.num_batches_tracked"].item())
                cum_epoch = nb // 403
                rem_batches = nb % 403
                in_round_epoch = cum_epoch - 100 * r_idx

                key_vlp = (d_lvl, d_lvl, m_lvl, seed)
                if key_vlp in val_lp_map:
                    lp_val = torch.from_numpy(val_lp_map[key_vlp].astype(np.float32))
                else:
                    ev = PackedPointNetEvaluator.from_checkpoint(ckpt_path)
                    with torch.no_grad():
                        chunks = [ev.predict_chunk(val_objs[s_i : min(s_i + 128, len(val_objs))]) for s_i in range(0, len(val_objs), 128)]
                        lp_val = torch.cat(chunks, dim=0)

                tgt = torch.from_numpy(val_labels.astype(np.int64))
                obj_nll = F.nll_loss(lp_val, tgt, reduction="none").numpy()
                val_preds = lp_val.argmax(dim=1).numpy()
                vm = compute_full_metrics(val_labels, val_preds, float(np.mean(obj_nll)))

                car_mask = val_labels == 0
                ped_mask = val_labels == 1
                cyc_mask = val_labels == 2
                tot_nll_sum = float(np.sum(obj_nll))
                car_nll_sum = float(np.sum(obj_nll[car_mask]))
                ped_nll_sum = float(np.sum(obj_nll[ped_mask]))
                cyc_nll_sum = float(np.sum(obj_nll[cyc_mask]))

                k = (d_lvl, m_lvl, seed)
                test_diff_f1 = float(b_map[k]["macro_f1"]) - float(e_map[k]["macro_f1"])
                stop_rows.append({
                    "data_level": d_lvl,
                    "model_level": m_lvl,
                    "round_idx": r_idx,
                    "seed": seed,
                    "batches_tracked": nb,
                    "batches_mod_403": rem_batches,
                    "cum_epoch": cum_epoch,
                    "in_round_stop_epoch": in_round_epoch,
                    "val_unweighted_nll": round(float(np.mean(obj_nll)), 6),
                    "val_macro_avg_nll": round((float(np.mean(obj_nll[car_mask])) + float(np.mean(obj_nll[ped_mask])) + float(np.mean(obj_nll[cyc_mask]))) / 3.0, 6),
                    "val_nll_car_mean": round(float(np.mean(obj_nll[car_mask])), 6),
                    "val_nll_ped_mean": round(float(np.mean(obj_nll[ped_mask])), 6),
                    "val_nll_cyc_mean": round(float(np.mean(obj_nll[cyc_mask])), 6),
                    "val_car_share_of_total_nll_pct": round(100.0 * car_nll_sum / tot_nll_sum, 2) if tot_nll_sum > 0 else 0.0,
                    "val_ped_share_of_total_nll_pct": round(100.0 * ped_nll_sum / tot_nll_sum, 2) if tot_nll_sum > 0 else 0.0,
                    "val_cyc_share_of_total_nll_pct": round(100.0 * cyc_nll_sum / tot_nll_sum, 2) if tot_nll_sum > 0 else 0.0,
                    "val_macro_f1": round(float(vm["macro_f1"]), 6),
                    "val_accuracy": round(float(vm["accuracy"]), 6),
                    "test_best_macro_f1": round(float(b_map[k]["macro_f1"]), 6),
                    "test_ep100_macro_f1": round(float(e_map[k]["macro_f1"]), 6),
                    "test_best_minus_ep100_f1": round(test_diff_f1, 6),
                })

    write_csv_rows(out_root / "v3_stopping_epoch_val_nll.csv", stop_rows)
    return lmm_rows, paired_rows, stop_rows


# ---------------------------------------------------------------------------
# Item 5: Table 3 Consistency (R_Car, Simultaneous Bonf/Holm Bootstrap, VRU McNemar)
# ---------------------------------------------------------------------------

def run_v3_table3_consistency(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    results_csv: Union[str, Path] = "outputs/results.csv",
    n_boot: int = 10000,
) -> List[Dict[str, Any]]:
    """Reconcile scene-bootstrap Macro F1 CIs with McNemar tests (All + VRU-restricted + Simultaneous CIs)."""
    out_root = ensure_dir(output_dir)
    matched_preds = cache["matched_preds"]
    labels = cache["test_labels"]
    meta = cache["test_meta"]
    ep100_rows = load_clean_epoch100_rows(results_csv)

    ep100_by_cell: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in ep100_rows:
        ep100_by_cell[(r["data_level"], r["model_level"])].append(float(r["macro_f1"]))

    scene_ids = [m["scene_id"] for m in meta]
    uniq_scenes = sorted(set(scene_ids))
    scene_to_idx = {sid: i for i, sid in enumerate(uniq_scenes)}
    scene_indices = np.asarray([scene_to_idx[sid] for sid in scene_ids], dtype=np.int64)
    n_scenes = len(uniq_scenes)

    rng = np.random.default_rng(42)
    weights = rng.multinomial(n_scenes, np.full(n_scenes, 1.0 / n_scenes), size=n_boot).astype(np.float64)

    boot_f1: Dict[Tuple[str, str], np.ndarray] = {}
    boot_acc: Dict[Tuple[str, str], np.ndarray] = {}
    seed_stats: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            bf1 = np.zeros(n_boot, dtype=np.float64)
            bacc = np.zeros(n_boot, dtype=np.float64)
            per_seed_m = []
            for s in SEEDS:
                yp = matched_preds[(d_lvl, m_lvl, s)]
                per_seed_m.append(compute_full_metrics(labels, yp))
                cs = _scene_confusion_tensor(scene_indices, n_scenes, labels, yp)
                bm = _confusion_metrics_batch((weights @ cs.reshape(n_scenes, 9)).reshape(n_boot, 3, 3))
                bf1 += bm["macro_f1"] / float(len(SEEDS))
                bacc += bm["accuracy"] / float(len(SEEDS))
            boot_f1[(d_lvl, m_lvl)] = bf1
            boot_acc[(d_lvl, m_lvl)] = bacc
            seed_stats[(d_lvl, m_lvl)] = {
                "f1_mean": float(np.mean([m["macro_f1"] for m in per_seed_m])),
                "f1_sd": float(np.std([m["macro_f1"] for m in per_seed_m], ddof=1)),
                "acc_mean": float(np.mean([m["accuracy"] for m in per_seed_m])),
                "acc_sd": float(np.std([m["accuracy"] for m in per_seed_m], ddof=1)),
                "rcar_mean": float(np.mean([m["recall_car"] for m in per_seed_m])),
                "rcar_sd": float(np.std([m["recall_car"] for m in per_seed_m], ddof=1)),
                "rped_mean": float(np.mean([m["recall_pedestrian"] for m in per_seed_m])),
                "rcyc_mean": float(np.mean([m["recall_cyclist"] for m in per_seed_m])),
                "rc2p_mean": float(np.mean([m["r_cyc_to_ped"] for m in per_seed_m])),
                "ep100_f1_mean": float(np.mean(ep100_by_cell[(d_lvl, m_lvl)])),
                "ep100_f1_sd": float(np.std(ep100_by_cell[(d_lvl, m_lvl)], ddof=1)),
            }

    # Check 3-way ties across all 16 cells in majority vote
    vru_mask = (labels == 1) | (labels == 2)
    base_stack = np.stack([matched_preds[("D0", "M0", s)] for s in SEEDS], axis=0)
    base_vote = _majority_vote_preds([matched_preds[("D0", "M0", s)] for s in SEEDS])
    base_vote_ok = (base_vote == labels)
    base_seed_ok = {s: (matched_preds[("D0", "M0", s)] == labels) for s in SEEDS}

    base_bf1 = boot_f1[("D0", "M0")]
    base_bacc = boot_acc[("D0", "M0")]
    base_pt = seed_stats[("D0", "M0")]

    # Bonferroni simultaneous CI for 15 comparisons: alpha/15 = 0.05/15 = 0.003333 -> 99.6667%
    q_bonf_low = 100.0 * (0.05 / 15.0 / 2.0)
    q_bonf_high = 100.0 * (1.0 - 0.05 / 15.0 / 2.0)

    out_rows: List[Dict[str, Any]] = []
    nonbase_indices: List[int] = []

    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            st = seed_stats[(d_lvl, m_lvl)]
            cand_stack = np.stack([matched_preds[(d_lvl, m_lvl, s)] for s in SEEDS], axis=0)
            n_ties = int(np.sum((cand_stack[0] != cand_stack[1]) & (cand_stack[1] != cand_stack[2]) & (cand_stack[0] != cand_stack[2])))
            if (d_lvl, m_lvl) == ("D0", "M0"):
                out_rows.append({
                    "cell": "D0_M0",
                    "data_level": "D0",
                    "model_level": "M0",
                    "macro_f1_mean": round(st["f1_mean"], 6),
                    "macro_f1_sd": round(st["f1_sd"], 6),
                    "accuracy_mean": round(st["acc_mean"], 6),
                    "recall_car_mean": round(st["rcar_mean"], 6),
                    "recall_ped_mean": round(st["rped_mean"], 6),
                    "recall_cyc_mean": round(st["rcyc_mean"], 6),
                    "r_cyc_to_ped_mean": round(st["rc2p_mean"], 6),
                    "ep100_macro_f1_mean": round(st["ep100_f1_mean"], 6),
                    "ep100_macro_f1_sd": round(st["ep100_f1_sd"], 6),
                    "vote_ties_3way": n_ties,
                    "diff_f1": 0.0,
                    "diff_f1_ci95_low": 0.0,
                    "diff_f1_ci95_high": 0.0,
                    "diff_f1_ci9967_low": 0.0,
                    "diff_f1_ci9967_high": 0.0,
                    "p_boot_f1_two_sided": 1.0,
                    "p_boot_f1_holm": 1.0,
                    "diff_acc_ci95_low": 0.0,
                    "diff_acc_ci95_high": 0.0,
                    "all_b_c": "0/0",
                    "all_mcnemar_p": 1.0,
                    "all_mcnemar_p_holm": 1.0,
                    "vru_b_c": "0/0",
                    "vru_mcnemar_p": 1.0,
                    "vru_mcnemar_p_holm": 1.0,
                    "vru_seed_med_p": 1.0,
                    "vru_seed_med_p_holm": 1.0,
                    "all_seed_med_p": 1.0,
                    "all_seed_med_p_holm": 1.0,
                })
                continue

            df1 = boot_f1[(d_lvl, m_lvl)] - base_bf1
            dacc = boot_acc[(d_lvl, m_lvl)] - base_bacc
            ci95 = np.percentile(df1, [2.5, 97.5])
            ci_bonf = np.percentile(df1, [q_bonf_low, q_bonf_high])
            ci95_acc = np.percentile(dacc, [2.5, 97.5])
            p_boot_f1 = min(1.0, 2.0 * min(float(np.mean(df1 >= 0.0)), float(np.mean(df1 <= 0.0))))

            cand_vote = _majority_vote_preds([matched_preds[(d_lvl, m_lvl, s)] for s in SEEDS])
            cand_vote_ok = (cand_vote == labels)
            mc_all = _mcnemar_exact(base_vote_ok, cand_vote_ok)
            mc_vru = _mcnemar_exact(base_vote_ok[vru_mask], cand_vote_ok[vru_mask])
            all_seed_ps = [_mcnemar_exact(base_seed_ok[s], matched_preds[(d_lvl, m_lvl, s)] == labels)["p_exact"] for s in SEEDS]
            vru_seed_ps = [_mcnemar_exact(base_seed_ok[s][vru_mask], (matched_preds[(d_lvl, m_lvl, s)] == labels)[vru_mask])["p_exact"] for s in SEEDS]

            nonbase_indices.append(len(out_rows))
            out_rows.append({
                "cell": f"{d_lvl}_{m_lvl}",
                "data_level": d_lvl,
                "model_level": m_lvl,
                "macro_f1_mean": round(st["f1_mean"], 6),
                "macro_f1_sd": round(st["f1_sd"], 6),
                "accuracy_mean": round(st["acc_mean"], 6),
                "recall_car_mean": round(st["rcar_mean"], 6),
                "recall_ped_mean": round(st["rped_mean"], 6),
                "recall_cyc_mean": round(st["rcyc_mean"], 6),
                "r_cyc_to_ped_mean": round(st["rc2p_mean"], 6),
                "ep100_macro_f1_mean": round(st["ep100_f1_mean"], 6),
                "ep100_macro_f1_sd": round(st["ep100_f1_sd"], 6),
                "vote_ties_3way": n_ties,
                "diff_f1": round(st["f1_mean"] - base_pt["f1_mean"], 6),
                "diff_f1_ci95_low": round(float(ci95[0]), 6),
                "diff_f1_ci95_high": round(float(ci95[1]), 6),
                "diff_f1_ci9967_low": round(float(ci_bonf[0]), 6),
                "diff_f1_ci9967_high": round(float(ci_bonf[1]), 6),
                "p_boot_f1_two_sided": p_boot_f1,
                "p_boot_f1_holm": 0.0,
                "diff_acc_ci95_low": round(float(ci95_acc[0]), 6),
                "diff_acc_ci95_high": round(float(ci95_acc[1]), 6),
                "all_b_c": f"{mc_all['n_base_right_cand_wrong']}/{mc_all['n_base_wrong_cand_right']}",
                "all_mcnemar_p": mc_all["p_exact"],
                "all_mcnemar_p_holm": 0.0,
                "vru_b_c": f"{mc_vru['n_base_right_cand_wrong']}/{mc_vru['n_base_wrong_cand_right']}",
                "vru_mcnemar_p": mc_vru["p_exact"],
                "vru_mcnemar_p_holm": 0.0,
                "vru_seed_med_p": float(np.median(vru_seed_ps)),
                "vru_seed_med_p_holm": 0.0,
                "all_seed_med_p": float(np.median(all_seed_ps)),
                "all_seed_med_p_holm": 0.0,
            })

    # Apply Holm across the 15 non-baseline contrasts
    h_boot = holm_bonferroni_adjust([out_rows[i]["p_boot_f1_two_sided"] for i in nonbase_indices])
    h_all = holm_bonferroni_adjust([out_rows[i]["all_mcnemar_p"] for i in nonbase_indices])
    h_vru = holm_bonferroni_adjust([out_rows[i]["vru_mcnemar_p"] for i in nonbase_indices])
    h_vru_s = holm_bonferroni_adjust([out_rows[i]["vru_seed_med_p"] for i in nonbase_indices])
    h_all_s = holm_bonferroni_adjust([out_rows[i]["all_seed_med_p"] for i in nonbase_indices])

    for rank_i, row_idx in enumerate(nonbase_indices):
        r = out_rows[row_idx]
        r["p_boot_f1_two_sided"] = float(f"{r['p_boot_f1_two_sided']:.6g}")
        r["p_boot_f1_holm"] = float(f"{h_boot[rank_i]:.6g}")
        r["all_mcnemar_p"] = float(f"{r['all_mcnemar_p']:.6g}")
        r["all_mcnemar_p_holm"] = float(f"{h_all[rank_i]:.6g}")
        r["vru_mcnemar_p"] = float(f"{r['vru_mcnemar_p']:.6g}")
        r["vru_mcnemar_p_holm"] = float(f"{h_vru[rank_i]:.6g}")
        r["vru_seed_med_p_holm"] = float(f"{h_vru_s[rank_i]:.6g}")
        r["all_seed_med_p_holm"] = float(f"{h_all_s[rank_i]:.6g}")

    write_csv_rows(out_root / "v3_table3_consistency.csv", out_rows)
    return out_rows


# ---------------------------------------------------------------------------
# Item 6: Within-Seed W0 vs Trained IMP & Within-Seed Cross-D Overlaps
# ---------------------------------------------------------------------------

def top_magnitude_mask(weights: Dict[str, np.ndarray], total_keep: int) -> Dict[str, np.ndarray]:
    """Select exact `total_keep` globally largest-magnitude weights from `weights`."""
    flat_abs = np.concatenate([np.abs(weights[ln]).ravel() for ln in PRUNABLE_LAYER_NAMES])
    if total_keep >= flat_abs.size:
        return {ln: np.ones_like(weights[ln], dtype=bool) for ln in PRUNABLE_LAYER_NAMES}
    if total_keep <= 0:
        return {ln: np.zeros_like(weights[ln], dtype=bool) for ln in PRUNABLE_LAYER_NAMES}
    kth = flat_abs.size - total_keep
    thresh = float(np.partition(flat_abs, kth)[kth])
    # Exact tie handling if ever equal to thresh
    masks: Dict[str, np.ndarray] = {}
    strict = np.concatenate([np.abs(weights[ln]).ravel() > thresh for ln in PRUNABLE_LAYER_NAMES])
    need = total_keep - int(np.count_nonzero(strict))
    eq = np.concatenate([np.abs(weights[ln]).ravel() == thresh for ln in PRUNABLE_LAYER_NAMES])
    flat_keep = strict.copy()
    if need > 0:
        eq_idxs = np.flatnonzero(eq)[:need]
        flat_keep[eq_idxs] = True
    pos = 0
    for ln in PRUNABLE_LAYER_NAMES:
        sz = weights[ln].size
        masks[ln] = flat_keep[pos : pos + sz].reshape(weights[ln].shape)
        pos += sz
    return masks


def within_layer_top_magnitude_mask(
    weights: Dict[str, np.ndarray],
    keep_counts_by_layer: Dict[str, int],
) -> Dict[str, np.ndarray]:
    """Select exact `keep_counts_by_layer[ln]` largest-magnitude coordinates independently per layer."""
    out: Dict[str, np.ndarray] = {}
    for ln in PRUNABLE_LAYER_NAMES:
        w = weights[ln]
        k = int(keep_counts_by_layer[ln])
        if k >= w.size:
            out[ln] = np.ones_like(w, dtype=bool)
        elif k <= 0:
            out[ln] = np.zeros_like(w, dtype=bool)
        else:
            flat_abs = np.abs(w).ravel()
            # Stable top-k indices matching k exactly even under ties
            top_idx = np.argpartition(flat_abs, -k)[-k:]
            m = np.zeros(w.size, dtype=bool)
            m[top_idx] = True
            out[ln] = m.reshape(w.shape)
    return out


def _expected_random_jaccard(s1: float, s2: float) -> float:
    denom = s1 + s2 - (s1 * s2)
    return (s1 * s2) / denom if denom > 0 else 1.0


def run_v3_layer_survival_w0_audit(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    checkpoints_dir: Union[str, Path] = "checkpoints",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Verify W0 sharing across D0..D3 per seed and compute within-seed mask overlaps:
      1) Trained IMP mask vs. global top-|W0| mask
      2) Trained IMP mask vs. within-layer top-|W0| mask (controls for layer-width scale!)
      3) Within-seed cross-D IMP mask overlaps (all 6 D-pairs)
      4) Cross-seed same-D IMP mask overlaps (for direct contrast)
    """
    out_root = ensure_dir(output_dir)
    ckpt_root = Path(checkpoints_dir)

    # 1. Load exact W0 per trajectory and verify W0 identity across D0..D3 per seed
    w0_by_traj: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    w0_check_rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        pref = DATA_LEVELS[d_lvl]["traj_prefix"]
        for seed in SEEDS:
            sd = torch.load(ckpt_root / f"traj_{pref}_seed{seed}" / "w0_initial.pt", map_location="cpu", weights_only=True)
            w_dict: Dict[str, np.ndarray] = {}
            for ln in PRUNABLE_LAYER_NAMES:
                t = sd[f"{ln}.weight"].detach().cpu().numpy()
                if t.ndim == 3:
                    t = t[:, :, 0]
                w_dict[ln] = t.astype(np.float32)
            w0_by_traj[(d_lvl, seed)] = w_dict

    for seed in SEEDS:
        max_d_diff = 0.0
        for d_lvl in DATA_LEVEL_ORDER[1:]:
            for ln in PRUNABLE_LAYER_NAMES:
                diff = float(np.max(np.abs(w0_by_traj[(d_lvl, seed)][ln] - w0_by_traj[("D0", seed)][ln])))
                max_d_diff = max(max_d_diff, diff)
        w0_check_rows.append({"check": f"within_seed_{seed}_across_D0_D3", "max_abs_diff": max_d_diff})
    for s1, s2 in itertools.combinations(SEEDS, 2):
        max_s_diff = max(
            float(np.max(np.abs(w0_by_traj[("D0", s1)][ln] - w0_by_traj[("D0", s2)][ln])))
            for ln in PRUNABLE_LAYER_NAMES
        )
        w0_check_rows.append({"check": f"between_seeds_{s1}_vs_{s2}", "max_abs_diff": max_s_diff})

    # 2. Extract trained IMP masks across all 48 checkpoints
    all_masks: Dict[Tuple[str, str, int], Dict[str, np.ndarray]] = {}
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                model = load_pointnet_checkpoint(get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed))
                masks, _ = _extract_masks_and_dead_channels(model)
                all_masks[(d_lvl, m_lvl, seed)] = masks

    detail_rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in ("M1", "M2", "M3"):
            for seed in SEEDS:
                imp_m = all_masks[(d_lvl, m_lvl, seed)]
                w0 = w0_by_traj[(d_lvl, seed)]
                tot_keep = sum(int(np.count_nonzero(imp_m[ln])) for ln in PRUNABLE_LAYER_NAMES)
                keep_by_layer = {ln: int(np.count_nonzero(imp_m[ln])) for ln in PRUNABLE_LAYER_NAMES}

                g_w0 = top_magnitude_mask(w0, tot_keep)
                l_w0 = within_layer_top_magnitude_mask(w0, keep_by_layer)

                for comp_name, ref_m in [("imp_vs_global_topW0", g_w0), ("imp_vs_layer_topW0", l_w0)]:
                    for ln in PRUNABLE_LAYER_NAMES + ["GLOBAL_ALL"]:
                        if ln == "GLOBAL_ALL":
                            a = np.concatenate([imp_m[k].ravel() for k in PRUNABLE_LAYER_NAMES])
                            b = np.concatenate([ref_m[k].ravel() for k in PRUNABLE_LAYER_NAMES])
                        else:
                            a, b = imp_m[ln], ref_m[ln]
                        jacc, dice = _jaccard_and_dice(a, b)
                        s1, s2 = float(np.mean(a)), float(np.mean(b))
                        exp_r = _expected_random_jaccard(s1, s2)
                        detail_rows.append({
                            "comparison_type": comp_name,
                            "data_pair_or_level": d_lvl,
                            "model_level": m_lvl,
                            "seed": seed,
                            "layer_name": ln,
                            "surv1": round(s1, 6),
                            "surv2": round(s2, 6),
                            "random_expected_jaccard": round(exp_r, 6),
                            "observed_jaccard": round(jacc, 6),
                            "observed_dice": round(dice, 6),
                            "excess_over_random_pp": round(100.0 * (jacc - exp_r), 3),
                        })

    # 3. Within-seed cross-D IMP mask overlaps (all 6 pairs of D0..D3)
    d_pairs = list(itertools.combinations(DATA_LEVEL_ORDER, 2))
    for d1, d2 in d_pairs:
        for m_lvl in ("M1", "M2", "M3"):
            for seed in SEEDS:
                m_a = all_masks[(d1, m_lvl, seed)]
                m_b = all_masks[(d2, m_lvl, seed)]
                for ln in PRUNABLE_LAYER_NAMES + ["GLOBAL_ALL"]:
                    if ln == "GLOBAL_ALL":
                        a = np.concatenate([m_a[k].ravel() for k in PRUNABLE_LAYER_NAMES])
                        b = np.concatenate([m_b[k].ravel() for k in PRUNABLE_LAYER_NAMES])
                    else:
                        a, b = m_a[ln], m_b[ln]
                    jacc, dice = _jaccard_and_dice(a, b)
                    s1, s2 = float(np.mean(a)), float(np.mean(b))
                    exp_r = _expected_random_jaccard(s1, s2)
                    detail_rows.append({
                        "comparison_type": "within_seed_cross_D_imp",
                        "data_pair_or_level": f"{d1}_vs_{d2}",
                        "model_level": m_lvl,
                        "seed": seed,
                        "layer_name": ln,
                        "surv1": round(s1, 6),
                        "surv2": round(s2, 6),
                        "random_expected_jaccard": round(exp_r, 6),
                        "observed_jaccard": round(jacc, 6),
                        "observed_dice": round(dice, 6),
                        "excess_over_random_pp": round(100.0 * (jacc - exp_r), 3),
                    })

    # 4. Aggregate summary table across comparison_type x model_level x layer_name
    summary_rows: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in detail_rows:
        grouped[(r["comparison_type"], r["model_level"], r["layer_name"])].append(r)

    for (ctype, m_lvl, ln), grp in sorted(grouped.items()):
        obs_j = [r["observed_jaccard"] for r in grp]
        exp_j = [r["random_expected_jaccard"] for r in grp]
        exc = [r["excess_over_random_pp"] for r in grp]
        summary_rows.append({
            "comparison_type": ctype,
            "model_level": m_lvl,
            "layer_name": ln,
            "n_pairs": len(grp),
            "surv1_mean": round(float(np.mean([r["surv1"] for r in grp])), 4),
            "surv2_mean": round(float(np.mean([r["surv2"] for r in grp])), 4),
            "random_expected_jaccard": round(float(np.mean(exp_j)), 4),
            "observed_jaccard_mean": round(float(np.mean(obs_j)), 4),
            "observed_jaccard_sd": round(float(np.std(obs_j, ddof=1)), 4) if len(obs_j) > 1 else 0.0,
            "observed_dice_mean": round(float(np.mean([r["observed_dice"] for r in grp])), 4),
            "excess_over_random_pp_mean": round(float(np.mean(exc)), 2),
        })

    write_csv_rows(out_root / "v3_w0_identity_check.csv", w0_check_rows)
    write_csv_rows(out_root / "v3_layer_survival_w0_audit.csv", detail_rows)
    write_csv_rows(out_root / "v3_layer_survival_w0_summary.csv", summary_rows)
    return w0_check_rows, summary_rows


# ---------------------------------------------------------------------------
# Item 7: Cross-Density Off-Diagonal Transfer Mixed Model & CIs
# ---------------------------------------------------------------------------

def run_v3_cross_density_offdiag_ci(
    cross_csv: Union[str, Path] = "outputs/tjee_upgrades/cross_density_matrix.csv",
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
) -> List[Dict[str, Any]]:
    """
    Compute exact full-row (n=48/level) and off-diagonal-only (n=36/level) cross-density
    means, fit mixed-effects model on the 144 off-diagonal rows with random seed +
    trajectory (seed x train_D) + checkpoint (seed x train_D x M) effects, and export
    95% CIs on train_D marginal off-diagonal means and pairwise contrasts.
    """
    out_root = ensure_dir(output_dir)
    with open(cross_csv, "r", encoding="utf-8") as f:
        rows_all = list(csv.DictReader(f))

    off_rows = [r for r in rows_all if r["train_data_level"] != r["test_data_level"]]
    y = np.asarray([float(r["macro_f1"]) for r in off_rows], dtype=np.float64)
    n = len(y)  # 144

    # Fixed effects: Intercept (D0) + 3 train_D dummies (D1,D2,D3) + sum-coded test_D (3) + sum-coded M (3)
    def _sum_code(val: str, levels: Sequence[str]) -> np.ndarray:
        row = np.zeros(len(levels) - 1, dtype=np.float64)
        idx = levels.index(val)
        if idx < len(levels) - 1:
            row[idx] = 1.0
        else:
            row[:] = -1.0
        return row

    X_cols = []
    seeds_list = []
    trajs_list = []
    ckpts_list = []
    for r in off_rows:
        tr = r["train_data_level"]
        te = r["test_data_level"]
        ml = r["model_level"]
        s = int(r["seed"])
        tr_dum = [1.0 if tr == d else 0.0 for d in ("D1", "D2", "D3")]
        # Sum-code test_D over D0..D3 (marginalizing over all 4 test levels equally gives 0.25 each; wait off-diag isn't balanced across test_D per train_D!)
        # Wait: let's check both Marginal Test-Adjusted EMMean AND Raw Off-Diagonal Cell Mean!
        te_sc = _sum_code(te, DATA_LEVEL_ORDER)
        ml_sc = _sum_code(ml, MODEL_LEVEL_ORDER)
        X_cols.append(np.concatenate([[1.0], tr_dum, te_sc, ml_sc]))
        seeds_list.append(s)
        trajs_list.append((s, tr))
        ckpts_list.append((s, tr, ml))

    X = np.vstack(X_cols)
    uniq_s = sorted(set(seeds_list))
    uniq_t = sorted(set(trajs_list))
    uniq_c = sorted(set(ckpts_list))

    Zs = np.zeros((n, len(uniq_s)))
    Zt = np.zeros((n, len(uniq_t)))
    Zc = np.zeros((n, len(uniq_c)))
    for i in range(n):
        Zs[i, uniq_s.index(seeds_list[i])] = 1.0
        Zt[i, uniq_t.index(trajs_list[i])] = 1.0
        Zc[i, uniq_c.index(ckpts_list[i])] = 1.0

    K_s = Zs @ Zs.T
    K_t = Zt @ Zt.T
    K_c = Zc @ Zc.T
    I_n = np.eye(n)

    def _fit_3re(ls: float, lt: float, lc: float, reml: bool = True) -> Dict[str, Any]:
        V = I_n + max(0.0, ls) * K_s + max(0.0, lt) * K_t + max(0.0, lc) * K_c
        L = np.linalg.cholesky(V)
        logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
        LX = np.linalg.solve(L, X)
        Ly = np.linalg.solve(L, y)
        XtVinvX = LX.T @ LX
        Lx = np.linalg.cholesky(XtVinvX)
        logdet_x = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        beta = np.linalg.solve(XtVinvX, LX.T @ Ly)
        res = Ly - LX @ beta
        denom = float(n - X.shape[1]) if reml else float(n)
        s2_e = max(float(res @ res) / denom, 1e-18)
        neg2ll = denom * math.log(s2_e) + logdet_V + (logdet_x if reml else 0.0) + denom * (1.0 + math.log(2.0 * math.pi))
        return {
            "ls": max(0.0, ls),
            "lt": max(0.0, lt),
            "lc": max(0.0, lc),
            "neg2ll": neg2ll,
            "s2_e": s2_e,
            "s2_s": max(0.0, ls) * s2_e,
            "s2_t": max(0.0, lt) * s2_e,
            "s2_c": max(0.0, lc) * s2_e,
            "beta": beta,
            "cov_beta": s2_e * np.linalg.inv(XtVinvX),
        }

    cands = [_fit_3re(0.0, 0.0, 0.0, reml=True)]
    for init in [(0.05, 0.2, 0.2), (0.0, 0.5, 0.5), (0.2, 0.0, 0.2), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]:
        opt = optimize.minimize(
            lambda v: _fit_3re(math.expm1(v[0]), math.expm1(v[1]), math.expm1(v[2]), reml=True)["neg2ll"],
            x0=np.log1p(np.asarray(init, dtype=np.float64)),
            bounds=[(0.0, math.log1p(1e3))] * 3,
            method="L-BFGS-B",
            options={"ftol": 1e-12},
        )
        cands.append(_fit_3re(math.expm1(opt.x[0]), math.expm1(opt.x[1]), math.expm1(opt.x[2]), reml=True))

    best = min(cands, key=lambda d: d["neg2ll"])
    beta = best["beta"]
    cov_b = best["cov_beta"]

    # Also evaluate raw unadjusted LMM `y ~ train_D` (no test_D adjustment) AND test_D-adjusted LMM
    # Remember each train_D misses its own diagonal, so test_D mix differs slightly per train_D!
    # Reporting BOTH raw off-diag means (0.9057, 0.9336, 0.9398, 0.9341) AND test_D-adjusted LMM contrasts is completely transparent!
    out_rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        all_sub = [float(r["macro_f1"]) for r in rows_all if r["train_data_level"] == d_lvl]
        off_sub = [float(r["macro_f1"]) for r in off_rows if r["train_data_level"] == d_lvl]
        # EMMean vector at balanced test_D & M (effect-coded 0)
        c_vec = np.zeros(X.shape[1], dtype=np.float64)
        c_vec[0] = 1.0
        if d_lvl in ("D1", "D2", "D3"):
            c_vec[1 + ("D1", "D2", "D3").index(d_lvl)] = 1.0
        est = float(c_vec @ beta)
        se = float(math.sqrt(c_vec @ cov_b @ c_vec))
        t_c = float(stats.t.ppf(0.975, df=6))  # df_traj = (3-1)*(4-1) = 6 for whole-plot train_D
        out_rows.append({
            "type": "train_level_summary",
            "label": d_lvl,
            "full_incl_diag_n48_mean": round(float(np.mean(all_sub)), 6),
            "full_incl_diag_sd": round(float(np.std(all_sub, ddof=1)), 6),
            "offdiag_only_n36_mean": round(float(np.mean(off_sub)), 6),
            "offdiag_only_sd": round(float(np.std(off_sub, ddof=1)), 6),
            "lmm_testD_adjusted_emmean": round(est, 6),
            "lmm_se": round(se, 6),
            "lmm_ci95_df6_low": round(est - t_c * se, 6),
            "lmm_ci95_df6_high": round(est + t_c * se, 6),
            "wald_z_p": "",
            "holm_p": "",
            "sigma_seed": round(math.sqrt(best["s2_s"]), 6),
            "sigma_traj": round(math.sqrt(best["s2_t"]), 6),
            "sigma_ckpt": round(math.sqrt(best["s2_c"]), 6),
            "sigma_resid": round(math.sqrt(best["s2_e"]), 6),
        })

    # Pairwise off-diagonal contrasts from mixed model (adjusted for test_D and M)
    contrasts = [("D2_minus_D1", "D2", "D1"), ("D2_minus_D3", "D2", "D3"), ("D2_minus_D0", "D2", "D0"), ("D3_minus_D1", "D3", "D1")]
    c_pvals = []
    c_start = len(out_rows)
    for cname, d_hi, d_lo in contrasts:
        cv = np.zeros(X.shape[1], dtype=np.float64)
        if d_hi != "D0":
            cv[1 + ("D1", "D2", "D3").index(d_hi)] += 1.0
        if d_lo != "D0":
            cv[1 + ("D1", "D2", "D3").index(d_lo)] -= 1.0
        diff_raw = float(np.mean([float(r["macro_f1"]) for r in off_rows if r["train_data_level"] == d_hi])) - float(np.mean([float(r["macro_f1"]) for r in off_rows if r["train_data_level"] == d_lo]))
        diff_em = float(cv @ beta)
        se = float(math.sqrt(cv @ cov_b @ cv))
        t_c = float(stats.t.ppf(0.975, df=6))
        t_val = diff_em / se if se > 0 else 0.0
        p_t6 = float(2.0 * stats.t.sf(abs(t_val), df=6))
        c_pvals.append(p_t6)
        out_rows.append({
            "type": "offdiag_contrast_testD_adjusted",
            "label": cname,
            "full_incl_diag_n48_mean": "",
            "full_incl_diag_sd": "",
            "offdiag_only_n36_mean": round(diff_raw, 6),
            "offdiag_only_sd": "",
            "lmm_testD_adjusted_emmean": round(diff_em, 6),
            "lmm_se": round(se, 6),
            "lmm_ci95_df6_low": round(diff_em - t_c * se, 6),
            "lmm_ci95_df6_high": round(diff_em + t_c * se, 6),
            "wald_z_p": float(f"{p_t6:.6g}"),
            "holm_p": 0.0,
            "sigma_seed": round(math.sqrt(best["s2_s"]), 6),
            "sigma_traj": round(math.sqrt(best["s2_t"]), 6),
            "sigma_ckpt": round(math.sqrt(best["s2_c"]), 6),
            "sigma_resid": round(math.sqrt(best["s2_e"]), 6),
        })
    h_cp = holm_bonferroni_adjust(c_pvals)
    for i, hp in enumerate(h_cp):
        out_rows[c_start + i]["holm_p"] = float(f"{hp:.6g}")

    # Direct paired comparison: D2 -> D3 (12 ckpts) minus D3 -> D3 (12 ckpts)
    d2_to_d3 = {(r["model_level"], int(r["seed"])): float(r["macro_f1"]) for r in rows_all if r["train_data_level"] == "D2" and r["test_data_level"] == "D3"}
    d3_to_d3 = {(r["model_level"], int(r["seed"])): float(r["macro_f1"]) for r in rows_all if r["train_data_level"] == "D3" and r["test_data_level"] == "D3"}
    pair_diffs = np.asarray([d2_to_d3[k] - d3_to_d3[k] for k in sorted(d2_to_d3.keys())], dtype=np.float64)
    pm, psd = float(np.mean(pair_diffs)), float(np.std(pair_diffs, ddof=1))
    pse = psd / math.sqrt(len(pair_diffs))
    pt_c = float(stats.t.ppf(0.975, df=len(pair_diffs) - 1))
    _, pp = stats.ttest_1samp(pair_diffs, 0.0)
    out_rows.append({
        "type": "paired_D2_to_D3_vs_D3_to_D3",
        "label": "D2_to_D3_minus_D3_to_D3",
        "full_incl_diag_n48_mean": round(float(np.mean(list(d2_to_d3.values()))), 6),
        "full_incl_diag_sd": round(float(np.std(list(d2_to_d3.values()), ddof=1)), 6),
        "offdiag_only_n36_mean": round(float(np.mean(list(d3_to_d3.values()))), 6),
        "offdiag_only_sd": round(float(np.std(list(d3_to_d3.values()), ddof=1)), 6),
        "lmm_testD_adjusted_emmean": round(pm, 6),
        "lmm_se": round(pse, 6),
        "lmm_ci95_df6_low": round(pm - pt_c * pse, 6),
        "lmm_ci95_df6_high": round(pm + pt_c * pse, 6),
        "wald_z_p": float(f"{float(pp):.6g}"),
        "holm_p": "",
        "sigma_seed": "",
        "sigma_traj": "",
        "sigma_ckpt": "",
        "sigma_resid": "",
    })

    write_csv_rows(out_root / "v3_cross_density_offdiag_ci.csv", out_rows)
    return out_rows


def _load_stats_cache_fast(
    cache_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    splits_dir: Union[str, Path] = "data/splits",
    data_dir: Union[str, Path] = "data/processed",
) -> Dict[str, Any]:
    """
    Fast stats loader: loads `predictions_cache.npz` + `test.txt` metadata without
    reading 7,196 `.npy` point clouds or building unused test FPS variants, and loads
    only the 2,468 `val.txt` point clouds + FPS variants needed for validation NLL.
    """
    from src.data.split import load_split
    from src.evaluation.reviewer_upgrades.common import build_fps_variants
    from src.evaluation.zero_training_upgrades import CLASS_NAMES_TITLE, normalize_unit_sphere

    cache_path = Path(cache_dir) / "cache" / "predictions_cache.npz"
    if not cache_path.is_file():
        return load_or_build_prediction_cache(output_dir=cache_dir)

    test_samples = load_split(str(Path(splits_dir) / "test.txt"))
    test_meta: List[Dict[str, Any]] = []
    test_labels: List[int] = []
    for rel, lbl in test_samples:
        stem = Path(rel).stem
        sid, oid = stem.rsplit("_", 1)
        test_labels.append(int(lbl))
        test_meta.append({"scene_id": sid, "obj_idx": int(oid), "class_name": CLASS_NAMES_TITLE[int(lbl)]})

    val_samples = load_split(str(Path(splits_dir) / "val.txt"))
    val_pts: List[np.ndarray] = []
    val_labels: List[int] = []
    data_root = Path(data_dir)
    for rel, lbl in val_samples:
        arr = np.load(data_root / rel).astype(np.float32)
        val_pts.append(normalize_unit_sphere(arr))
        val_labels.append(int(lbl))
    val_variants = build_fps_variants(val_pts)

    matched_preds: Dict[Tuple[str, str, int], np.ndarray] = {}
    val_log_probs: Dict[Tuple[str, str, str, int], np.ndarray] = {}
    with np.load(cache_path, allow_pickle=False) as zf:
        for k in zf.files:
            if k.startswith("matched__"):
                _, d_lvl, m_lvl, s_str = k.split("__")
                matched_preds[(d_lvl, m_lvl, int(s_str))] = zf[k].astype(np.int64)
            elif k.startswith("vallp__"):
                _, tr, te, m_lvl, s_str = k.split("__")
                val_log_probs[(tr, te, m_lvl, int(s_str))] = zf[k].astype(np.float32)

    return {
        "test_meta": test_meta,
        "test_labels": np.asarray(test_labels, dtype=np.int64),
        "matched_preds": matched_preds,
        "val_labels": np.asarray(val_labels, dtype=np.int64),
        "val_variants": val_variants,
        "val_log_probs": val_log_probs,
    }


def run_all_v3_stats(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    cache_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
) -> Dict[str, Any]:
    """Run all statistical, leakage, storage, LMM, W0, and cross-density v3 audits."""
    print("[v3 Stats] Loading fast stats cache + val variants...", flush=True)
    cache = _load_stats_cache_fast(cache_dir=cache_dir)
    storage_csv = Path(output_dir) / "v3_storage_comparators.csv"
    if storage_csv.is_file():
        with open(storage_csv, "r", encoding="utf-8") as f:
            storage = list(csv.DictReader(f))
        print("[v3 Stats] Reused existing v3_storage_comparators.csv", flush=True)
    else:
        storage = run_v3_storage_comparators(output_dir=output_dir)
        print("[v3 Stats] Storage comparators done", flush=True)

    leak_bins, leak_disj = run_v3_split_leakage(cache, output_dir=output_dir)
    print("[v3 Stats] Leakage gap bins done", flush=True)
    lmm, paired, stop = run_v3_hierarchical_lmm_and_protocol(cache, output_dir=output_dir)
    print("[v3 Stats] Hierarchical LMM + stopping val-NLL done", flush=True)
    table3 = run_v3_table3_consistency(cache, output_dir=output_dir)
    print("[v3 Stats] Table 3 consistency done", flush=True)
    w0_check, w0_sum = run_v3_layer_survival_w0_audit(output_dir=output_dir)
    print("[v3 Stats] Within-seed W0 mask overlap done", flush=True)
    cross_ci = run_v3_cross_density_offdiag_ci(output_dir=output_dir)
    print("[v3 Stats] Cross-density mixed-model CI done", flush=True)
    return {
        "storage": storage,
        "leak_bins": leak_bins,
        "leak_disj": leak_disj,
        "lmm": lmm,
        "paired": paired,
        "stop": stop,
        "table3": table3,
        "w0_check": w0_check,
        "w0_sum": w0_sum,
        "cross_ci": cross_ci,
    }


if __name__ == "__main__":
    res = run_all_v3_stats()
    print("[v3 Stats] Completed all statistical audits.", flush=True)
