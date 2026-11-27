"""
Upgrade 1: Rigorous Statistical Re-Analysis.

Implements:
  1a. Scene-level cluster bootstrap CIs (B=2000 resampled KITTI scenes) and paired
      difference CIs against baseline `D0_M0`.
  1b. Paired McNemar tests against `D0_M0` (per-seed, 3-seed majority vote, and VRU subset)
      plus scene-clustered paired accuracy tests and Holm-Bonferroni correction.
  1c. Linear mixed-effects model with Seed as random intercept (exact REML & ML via
      Cholesky + scipy.optimize, plus Likelihood Ratio Tests and block F-tests).
  1d. Holm-Bonferroni corrected TOST (equivalence margins 0.010 and 0.015) alongside
      90% and 95% CIs on the difference (`best_round` and `epoch100`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize, stats

from src.evaluation.stats import compute_tost_equivalence
from src.evaluation.zero_training_upgrades import (
    DATA_LEVEL_ORDER,
    MODEL_LEVEL_ORDER,
    SEEDS,
    load_clean_epoch100_rows,
)

from .common import compute_full_metrics, ensure_dir, write_csv_rows


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Return Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: float(kv[1]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, float(p_val) * float(m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def _confusion_metrics_batch(conf_batch: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Vectorized multi-class classification + VRU metrics from confusion tensor `(B, 3, 3)`
    where axis 1 is true class and axis 2 is predicted class.
    """
    c = conf_batch.astype(np.float64, copy=False)
    total = np.maximum(c.sum(axis=(1, 2)), 1.0)
    correct = c[:, 0, 0] + c[:, 1, 1] + c[:, 2, 2]
    acc = correct / total

    f1_list = []
    recalls = []
    for cls_idx in range(3):
        tp = c[:, cls_idx, cls_idx]
        support = c[:, cls_idx, :].sum(axis=1)
        pred_pos = c[:, :, cls_idx].sum(axis=1)
        prec = np.where(pred_pos > 0, tp / np.maximum(pred_pos, 1.0), 0.0)
        rec = np.where(support > 0, tp / np.maximum(support, 1.0), 0.0)
        denom = prec + rec
        f1 = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-12), 0.0)
        f1_list.append(f1)
        recalls.append(rec)

    macro_f1 = (f1_list[0] + f1_list[1] + f1_list[2]) / 3.0
    ped_sup = c[:, 1, :].sum(axis=1)
    cyc_sup = c[:, 2, :].sum(axis=1)
    r_ped_to_cyc = np.where(ped_sup > 0, c[:, 1, 2] / np.maximum(ped_sup, 1.0), 0.0)
    r_cyc_to_ped = np.where(cyc_sup > 0, c[:, 2, 1] / np.maximum(cyc_sup, 1.0), 0.0)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "recall_car": recalls[0],
        "recall_pedestrian": recalls[1],
        "recall_cyclist": recalls[2],
        "r_ped_to_cyc": r_ped_to_cyc,
        "r_cyc_to_ped": r_cyc_to_ped,
    }


def _scene_confusion_tensor(
    scene_indices: np.ndarray,
    n_scenes: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Build `(n_scenes, 3, 3)` per-scene integer confusion counts."""
    flat_idx = scene_indices * 9 + y_true * 3 + y_pred
    counts = np.bincount(flat_idx, minlength=n_scenes * 9)
    return counts.reshape(n_scenes, 3, 3).astype(np.float64)


def run_scene_cluster_bootstrap(
    matched_preds: Dict[Tuple[str, str, int], np.ndarray],
    labels: np.ndarray,
    metadata_list: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Compute scene-level cluster bootstrap CIs (B=2000 resampled KITTI scenes)
    for all 16 `(data_level, model_level)` cells and paired differences vs `D0_M0`.
    """
    scene_ids = [m["scene_id"] for m in metadata_list]
    unique_scenes = sorted(set(scene_ids))
    scene_to_idx = {sid: i for i, sid in enumerate(unique_scenes)}
    scene_indices = np.asarray([scene_to_idx[sid] for sid in scene_ids], dtype=np.int64)
    n_scenes = len(unique_scenes)

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_scenes, np.full(n_scenes, 1.0 / n_scenes), size=n_boot).astype(np.float64)

    # First compute baseline D0_M0 bootstrap replicates averaged across the 3 seeds
    boot_by_cell: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    point_by_cell: Dict[Tuple[str, str], Dict[str, float]] = {}

    metric_names = [
        "accuracy",
        "macro_f1",
        "recall_car",
        "recall_pedestrian",
        "recall_cyclist",
        "r_ped_to_cyc",
        "r_cyc_to_ped",
    ]

    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            seed_accum = {k: np.zeros(n_boot, dtype=np.float64) for k in metric_names}
            seed_point = {k: 0.0 for k in metric_names}
            for s in SEEDS:
                y_pred = matched_preds[(d_lvl, m_lvl, s)]
                c_scene = _scene_confusion_tensor(scene_indices, n_scenes, labels, y_pred)
                c_total = c_scene.sum(axis=0, keepdims=True)
                pt_m = _confusion_metrics_batch(c_total)
                for k in metric_names:
                    seed_point[k] += float(pt_m[k][0]) / float(len(SEEDS))

                c_boot = (weights @ c_scene.reshape(n_scenes, 9)).reshape(n_boot, 3, 3)
                bm = _confusion_metrics_batch(c_boot)
                for k in metric_names:
                    seed_accum[k] += bm[k] / float(len(SEEDS))

            boot_by_cell[(d_lvl, m_lvl)] = seed_accum
            point_by_cell[(d_lvl, m_lvl)] = seed_point

    base_boot = boot_by_cell[("D0", "M0")]
    base_pt = point_by_cell[("D0", "M0")]

    rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            pt = point_by_cell[(d_lvl, m_lvl)]
            bm = boot_by_cell[(d_lvl, m_lvl)]
            diff_f1 = bm["macro_f1"] - base_boot["macro_f1"]
            diff_acc = bm["accuracy"] - base_boot["accuracy"]
            diff_c2p = bm["r_cyc_to_ped"] - base_boot["r_cyc_to_ped"]

            diff_f1_pt = pt["macro_f1"] - base_pt["macro_f1"]
            ci90_f1 = np.percentile(diff_f1, [5.0, 95.0])
            ci95_f1 = np.percentile(diff_f1, [2.5, 97.5])
            ci90_acc = np.percentile(diff_acc, [5.0, 95.0])
            ci95_acc = np.percentile(diff_acc, [2.5, 97.5])
            ci95_cell_f1 = np.percentile(bm["macro_f1"], [2.5, 97.5])
            ci95_cell_acc = np.percentile(bm["accuracy"], [2.5, 97.5])
            ci95_cell_cyc = np.percentile(bm["recall_cyclist"], [2.5, 97.5])
            ci95_diff_c2p = np.percentile(diff_c2p, [2.5, 97.5])

            # Two-sided paired bootstrap p-value against zero difference (no shift)
            p_f1_boot = 2.0 * min(
                float(np.mean(diff_f1 >= 0.0)),
                float(np.mean(diff_f1 <= 0.0)),
            ) if (d_lvl, m_lvl) != ("D0", "M0") else 1.0

            rows.append({
                "cell": f"{d_lvl}_{m_lvl}",
                "data_level": d_lvl,
                "model_level": m_lvl,
                "n_scenes": n_scenes,
                "n_objects": len(labels),
                "n_boot": n_boot,
                "macro_f1_mean": round(pt["macro_f1"], 6),
                "macro_f1_boot_se": round(float(np.std(bm["macro_f1"], ddof=1)), 6),
                "macro_f1_ci95_low": round(float(ci95_cell_f1[0]), 6),
                "macro_f1_ci95_high": round(float(ci95_cell_f1[1]), 6),
                "accuracy_mean": round(pt["accuracy"], 6),
                "accuracy_boot_se": round(float(np.std(bm["accuracy"], ddof=1)), 6),
                "accuracy_ci95_low": round(float(ci95_cell_acc[0]), 6),
                "accuracy_ci95_high": round(float(ci95_cell_acc[1]), 6),
                "recall_cyclist_mean": round(pt["recall_cyclist"], 6),
                "recall_cyclist_ci95_low": round(float(ci95_cell_cyc[0]), 6),
                "recall_cyclist_ci95_high": round(float(ci95_cell_cyc[1]), 6),
                "diff_macro_f1_vs_d0m0": round(diff_f1_pt, 6),
                "diff_macro_f1_boot_se": round(float(np.std(diff_f1, ddof=1)), 6),
                "diff_macro_f1_ci90_low": round(float(ci90_f1[0]), 6),
                "diff_macro_f1_ci90_high": round(float(ci90_f1[1]), 6),
                "diff_macro_f1_ci95_low": round(float(ci95_f1[0]), 6),
                "diff_macro_f1_ci95_high": round(float(ci95_f1[1]), 6),
                "boot_equiv_delta_010_at_90ci": int(ci90_f1[0] >= -0.01 and ci90_f1[1] <= 0.01),
                "boot_equiv_delta_015_at_90ci": int(ci90_f1[0] >= -0.015 and ci90_f1[1] <= 0.015),
                "boot_p_diff_f1": round(min(1.0, p_f1_boot), 6),
                "diff_accuracy_vs_d0m0": round(pt["accuracy"] - base_pt["accuracy"], 6),
                "diff_accuracy_ci90_low": round(float(ci90_acc[0]), 6),
                "diff_accuracy_ci90_high": round(float(ci90_acc[1]), 6),
                "diff_accuracy_ci95_low": round(float(ci95_acc[0]), 6),
                "diff_accuracy_ci95_high": round(float(ci95_acc[1]), 6),
                "diff_r_cyc_to_ped_vs_d0m0": round(pt["r_cyc_to_ped"] - base_pt["r_cyc_to_ped"], 6),
                "diff_r_cyc_to_ped_ci95_low": round(float(ci95_diff_c2p[0]), 6),
                "diff_r_cyc_to_ped_ci95_high": round(float(ci95_diff_c2p[1]), 6),
            })

    return rows


def _mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, Any]:
    """Compute paired McNemar discordant counts, continuity-corrected chi2, and exact p."""
    a = correct_a.astype(bool)
    b = correct_b.astype(bool)
    n01 = int(np.sum(a & (~b)))  # baseline correct, candidate wrong
    n10 = int(np.sum((~a) & b))  # baseline wrong, candidate correct
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n_base_right_cand_wrong": 0, "n_base_wrong_cand_right": 0, "chi2_cc": 0.0, "p_exact": 1.0, "p_chi2": 1.0}
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2) / float(n_disc) if abs(n01 - n10) >= 1 else 0.0
    p_chi2 = float(stats.chi2.sf(chi2_cc, df=1))
    p_exact = float(stats.binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_base_right_cand_wrong": n01,
        "n_base_wrong_cand_right": n10,
        "chi2_cc": round(chi2_cc, 4),
        "p_exact": p_exact,
        "p_chi2": p_chi2,
    }


def _majority_vote_preds(preds_list: Sequence[np.ndarray]) -> np.ndarray:
    """Majority vote over 3-seed predictions (tie breaks toward first seed / lower class)."""
    stacked = np.stack(preds_list, axis=0)  # (S, N)
    n_obj = stacked.shape[1]
    votes = np.zeros((n_obj, 3), dtype=np.int32)
    for c in range(3):
        votes[:, c] = (stacked == c).sum(axis=0)
    return np.argmax(votes, axis=1)


def run_paired_mcnemar_suite(
    matched_preds: Dict[Tuple[str, str, int], np.ndarray],
    labels: np.ndarray,
    metadata_list: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Run paired McNemar tests (15 non-baseline cells vs `D0_M0`) on:
      - Majority vote across the 3 seeds (`n=7,196` and `vru n=1,801`)
      - Individual paired seeds (`seed=42, 1337, 2026`)
      - Scene-level paired accuracy t-test across the `S` scenes (accounting for intra-scene correlation)
    """
    scene_ids = [m["scene_id"] for m in metadata_list]
    unique_scenes = sorted(set(scene_ids))
    scene_to_idx = {sid: i for i, sid in enumerate(unique_scenes)}
    scene_indices = np.asarray([scene_to_idx[sid] for sid in scene_ids], dtype=np.int64)
    n_scenes = len(unique_scenes)
    scene_counts = np.bincount(scene_indices, minlength=n_scenes).astype(np.float64)

    vru_mask = (labels == 1) | (labels == 2)
    base_vote = _majority_vote_preds([matched_preds[("D0", "M0", s)] for s in SEEDS])
    base_vote_ok = (base_vote == labels)
    base_seed_ok = {s: (matched_preds[("D0", "M0", s)] == labels) for s in SEEDS}

    raw_rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            if (d_lvl, m_lvl) == ("D0", "M0"):
                continue

            cand_vote = _majority_vote_preds([matched_preds[(d_lvl, m_lvl, s)] for s in SEEDS])
            cand_vote_ok = (cand_vote == labels)

            mc_all = _mcnemar_exact(base_vote_ok, cand_vote_ok)
            mc_vru = _mcnemar_exact(base_vote_ok[vru_mask], cand_vote_ok[vru_mask])

            # Per-seed exact McNemar + scene-clustered paired accuracy difference
            seed_ps = []
            scene_diffs = []
            for s in SEEDS:
                cand_ok = (matched_preds[(d_lvl, m_lvl, s)] == labels)
                mc_s = _mcnemar_exact(base_seed_ok[s], cand_ok)
                seed_ps.append(mc_s["p_exact"])
                diff_obj = cand_ok.astype(np.float64) - base_seed_ok[s].astype(np.float64)
                diff_per_scene = np.bincount(scene_indices, weights=diff_obj, minlength=n_scenes) / scene_counts
                scene_diffs.append(diff_per_scene)

            mean_scene_diff = np.mean(np.stack(scene_diffs, axis=0), axis=0)
            t_scene, p_scene = stats.ttest_1samp(mean_scene_diff, popmean=0.0)
            # Also object-level scene-weighted paired test via vote difference
            vote_diff_scene = (
                np.bincount(
                    scene_indices,
                    weights=(cand_vote_ok.astype(np.float64) - base_vote_ok.astype(np.float64)),
                    minlength=n_scenes,
                )
                / scene_counts
            )
            t_vote_scene, p_vote_scene = stats.ttest_1samp(vote_diff_scene, popmean=0.0)

            raw_rows.append({
                "cell": f"{d_lvl}_{m_lvl}",
                "data_level": d_lvl,
                "model_level": m_lvl,
                "vote_acc_base": round(float(np.mean(base_vote_ok)), 6),
                "vote_acc_cand": round(float(np.mean(cand_vote_ok)), 6),
                "vote_acc_diff": round(float(np.mean(cand_vote_ok) - np.mean(base_vote_ok)), 6),
                "all_b_base1_cand0": mc_all["n_base_right_cand_wrong"],
                "all_c_base0_cand1": mc_all["n_base_wrong_cand_right"],
                "all_mcnemar_chi2": mc_all["chi2_cc"],
                "all_p_exact": mc_all["p_exact"],
                "vru_b_base1_cand0": mc_vru["n_base_right_cand_wrong"],
                "vru_c_base0_cand1": mc_vru["n_base_wrong_cand_right"],
                "vru_p_exact": mc_vru["p_exact"],
                "seed42_p_exact": seed_ps[0],
                "seed1337_p_exact": seed_ps[1],
                "seed2026_p_exact": seed_ps[2],
                "median_seed_p_exact": float(np.median(seed_ps)),
                "scene_paired_t_seedmean": round(float(t_scene), 4),
                "scene_paired_p_seedmean": float(p_scene),
                "scene_paired_p_vote": float(p_vote_scene),
            })

    # Apply Holm-Bonferroni correction across the 15 tests
    adj_all = holm_bonferroni_adjust([r["all_p_exact"] for r in raw_rows])
    adj_vru = holm_bonferroni_adjust([r["vru_p_exact"] for r in raw_rows])
    adj_seed_med = holm_bonferroni_adjust([r["median_seed_p_exact"] for r in raw_rows])
    adj_scene = holm_bonferroni_adjust([r["scene_paired_p_seedmean"] for r in raw_rows])

    for i, r in enumerate(raw_rows):
        r["all_p_exact_holm"] = adj_all[i]
        r["vru_p_exact_holm"] = adj_vru[i]
        r["median_seed_p_exact_holm"] = adj_seed_med[i]
        r["scene_paired_p_seedmean_holm"] = adj_scene[i]
        r["all_p_exact"] = float(f"{r['all_p_exact']:.6g}")
        r["vru_p_exact"] = float(f"{r['vru_p_exact']:.6g}")
        r["all_p_exact_holm"] = float(f"{r['all_p_exact_holm']:.6g}")
        r["vru_p_exact_holm"] = float(f"{r['vru_p_exact_holm']:.6g}")

    return raw_rows


def _build_fixed_design(
    data_levels: Sequence[str],
    model_levels: Sequence[str],
    mode: str,
) -> np.ndarray:
    """Build full-rank fixed-effect design matrix `X` using sum-to-zero coding."""
    n = len(data_levels)
    d_names = DATA_LEVEL_ORDER  # 4 levels -> 3 contrasts (D1-D0, D2-D0, D3-D0)
    m_names = MODEL_LEVEL_ORDER  # 4 levels -> 3 contrasts (M1-M0, M2-M0, M3-M0)

    def _effect_code(val: str, levels: Sequence[str]) -> np.ndarray:
        row = np.zeros(len(levels) - 1, dtype=np.float64)
        idx = levels.index(val)
        if idx < len(levels) - 1:
            row[idx] = 1.0
        else:
            row[:] = -1.0
        return row

    d_mat = np.vstack([_effect_code(d, d_names) for d in data_levels])  # (n, 3)
    m_mat = np.vstack([_effect_code(m, m_names) for m in model_levels])  # (n, 3)
    ones = np.ones((n, 1), dtype=np.float64)

    if mode == "null":
        return ones
    if mode == "data_only":
        return np.hstack([ones, d_mat])
    if mode == "model_only":
        return np.hstack([ones, m_mat])
    if mode == "additive":
        return np.hstack([ones, d_mat, m_mat])
    if mode == "full":
        inter = np.einsum("ni,nj->nij", d_mat, m_mat).reshape(n, -1)
        return np.hstack([ones, d_mat, m_mat, inter])
    raise ValueError(f"Unknown design mode: {mode}")


def _eval_lmm_criterion(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    lam: float,
    reml: bool,
) -> Dict[str, Any]:
    """
    Evaluate profiled Gaussian REML or ML criterion for `y = X beta + Z u + eps`
    with `Var(y) = sigma_e^2 * (I + lam * Z Z^T)`.
    """
    n, p = X.shape
    lam = max(0.0, float(lam))
    V = np.eye(n, dtype=np.float64) + lam * (Z @ Z.T)
    L = np.linalg.cholesky(V)
    logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))

    # Solve V^{-1} X and V^{-1} y via Cholesky
    Linv_X = np.linalg.solve(L, X)
    Linv_y = np.linalg.solve(L, y)

    XtVinvX = Linv_X.T @ Linv_X
    L_x = np.linalg.cholesky(XtVinvX)
    logdet_x = 2.0 * float(np.sum(np.log(np.diag(L_x))))
    beta = np.linalg.solve(XtVinvX, Linv_X.T @ Linv_y)
    resid_w = Linv_y - Linv_X @ beta
    rss_w = float(resid_w @ resid_w)

    denom = float(n - p) if reml else float(n)
    sigma2_e = max(rss_w / denom, 1e-18)
    sigma2_u = lam * sigma2_e

    if reml:
        neg2ll = denom * math.log(sigma2_e) + logdet_V + logdet_x + denom * (1.0 + math.log(2.0 * math.pi))
    else:
        neg2ll = denom * math.log(sigma2_e) + logdet_V + denom * (1.0 + math.log(2.0 * math.pi))

    return {
        "lam": lam,
        "neg2ll": neg2ll,
        "sigma2_e": sigma2_e,
        "sigma2_u": sigma2_u,
        "beta": beta,
        "cov_beta": sigma2_e * np.linalg.inv(XtVinvX),
    }


def fit_random_seed_lmm(
    records: Sequence[Dict[str, Any]],
    target_metric: str = "macro_f1",
    mode: str = "full",
    reml: bool = True,
) -> Dict[str, Any]:
    """Fit `y = X beta + u_seed + eps` via exact bounded scalar optimization over `lam >= 0`."""
    y = np.asarray([float(r[target_metric]) for r in records], dtype=np.float64)
    d_lvls = [str(r["data_level"]) for r in records]
    m_lvls = [str(r["model_level"]) for r in records]
    seeds = [int(r["seed"]) for r in records]
    uniq_seeds = sorted(set(seeds))

    X = _build_fixed_design(d_lvls, m_lvls, mode=mode)
    Z = np.zeros((len(records), len(uniq_seeds)), dtype=np.float64)
    for i, s in enumerate(seeds):
        Z[i, uniq_seeds.index(s)] = 1.0

    # Check boundary lam=0 explicitly and optimize on [0, 1e5] in log1p space
    res_zero = _eval_lmm_criterion(y, X, Z, 0.0, reml=reml)
    opt = optimize.minimize_scalar(
        lambda t: _eval_lmm_criterion(y, X, Z, math.expm1(t), reml=reml)["neg2ll"],
        bounds=(0.0, math.log1p(1e4)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    lam_opt = math.expm1(float(opt.x))
    res_opt = _eval_lmm_criterion(y, X, Z, lam_opt, reml=reml)
    best = res_zero if res_zero["neg2ll"] <= res_opt["neg2ll"] else res_opt
    tot_var = best["sigma2_u"] + best["sigma2_e"]
    icc = best["sigma2_u"] / tot_var if tot_var > 0 else 0.0
    return {**best, "icc": icc, "res_zero": res_zero, "n": len(y), "p": X.shape[1], "k_seeds": len(uniq_seeds)}


def run_mixed_effects_suite(
    clean_best_rows: Sequence[Dict[str, Any]],
    clean_epoch100_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Fit linear mixed-effects models with Seed random intercept across both `best_round`
    and `epoch100` datasets for `macro_f1` and `accuracy`.
    Reports REML variance components, ICC, seed-effect LRT, ML nested LRTs, and block F-tests.
    """
    out_rows: List[Dict[str, Any]] = []
    datasets = [("best_round", clean_best_rows), ("epoch100", clean_epoch100_rows)]

    for ds_name, rows in datasets:
        for metric in ("macro_f1", "accuracy"):
            reml_full = fit_random_seed_lmm(rows, target_metric=metric, mode="full", reml=True)
            reml_zero = reml_full["res_zero"]
            lrt_seed_reml = max(0.0, reml_zero["neg2ll"] - reml_full["neg2ll"])
            # Boundary chi2 mixture: 0.5*chi2_0 + 0.5*chi2_1
            p_seed_reml = 0.5 * float(stats.chi2.sf(lrt_seed_reml, df=1)) if lrt_seed_reml > 1e-10 else 1.0

            ml_full = fit_random_seed_lmm(rows, target_metric=metric, mode="full", reml=False)
            ml_add = fit_random_seed_lmm(rows, target_metric=metric, mode="additive", reml=False)
            ml_data = fit_random_seed_lmm(rows, target_metric=metric, mode="data_only", reml=False)
            ml_model = fit_random_seed_lmm(rows, target_metric=metric, mode="model_only", reml=False)

            # ML nested LRTs
            lrt_inter = max(0.0, ml_add["neg2ll"] - ml_full["neg2ll"])
            lrt_data = max(0.0, ml_model["neg2ll"] - ml_add["neg2ll"])
            lrt_model = max(0.0, ml_data["neg2ll"] - ml_add["neg2ll"])

            # Exact Wald F-tests under REML cov_beta with randomized-block residual df (48 - 16 - 2 = 30)
            beta = reml_full["beta"]
            cov_b = reml_full["cov_beta"]
            df_resid_block = len(rows) - 16 - (reml_full["k_seeds"] - 1)

            def _wald_f(idxs: List[int]) -> Tuple[float, int, int, float]:
                b_sub = beta[idxs]
                c_sub = cov_b[np.ix_(idxs, idxs)]
                f_val = float(b_sub.T @ np.linalg.inv(c_sub) @ b_sub) / float(len(idxs))
                p_val = float(stats.f.sf(f_val, len(idxs), df_resid_block))
                return f_val, len(idxs), df_resid_block, p_val

            f_data, df1_d, df2, p_f_data = _wald_f([1, 2, 3])
            f_model, df1_m, _, p_f_model = _wald_f([4, 5, 6])
            f_inter, df1_i, _, p_f_inter = _wald_f(list(range(7, 16)))

            # Random-block ANOVA SS for Seed F-statistic (exact decomposition for balanced blocks)
            y = np.asarray([float(r[metric]) for r in rows], dtype=np.float64)
            grand = float(np.mean(y))
            seed_vals = {s: [float(r[metric]) for r in rows if int(r["seed"]) == s] for s in SEEDS}
            ss_seed = sum(len(v) * (np.mean(v) - grand) ** 2 for v in seed_vals.values())
            df_seed = len(SEEDS) - 1
            # Compute residual SS after removing both cell means and seed effects
            cell_means = {
                (d, m): float(np.mean([float(r[metric]) for r in rows if r["data_level"] == d and r["model_level"] == m]))
                for d in DATA_LEVEL_ORDER
                for m in MODEL_LEVEL_ORDER
            }
            seed_effs = {s: float(np.mean(v) - grand) for s, v in seed_vals.items()}
            ss_resid_block = sum(
                (float(r[metric]) - cell_means[(r["data_level"], r["model_level"])] - seed_effs[int(r["seed"])]) ** 2
                for r in rows
            )
            ms_seed = ss_seed / float(df_seed)
            ms_resid_block = ss_resid_block / float(df_resid_block)
            f_seed_block = ms_seed / max(ms_resid_block, 1e-18)
            p_seed_block = float(stats.f.sf(f_seed_block, df_seed, df_resid_block))

            effects = [
                ("Random_Seed_REML", lrt_seed_reml, 1, p_seed_reml, f_seed_block, df_seed, df_resid_block, p_seed_block),
                ("Fixed_Data_Sparsity", lrt_data, 3, float(stats.chi2.sf(lrt_data, 3)), f_data, df1_d, df2, p_f_data),
                ("Fixed_Model_Sparsity", lrt_model, 3, float(stats.chi2.sf(lrt_model, 3)), f_model, df1_m, df2, p_f_model),
                ("Fixed_Data_x_Model", lrt_inter, 9, float(stats.chi2.sf(lrt_inter, 9)), f_inter, df1_i, df2, p_f_inter),
            ]
            for term, lrt_val, df_lrt, p_lrt, f_val, df_n, df_d, p_f in effects:
                out_rows.append({
                    "dataset": ds_name,
                    "metric": metric,
                    "term": term,
                    "sigma_seed": round(math.sqrt(reml_full["sigma2_u"]), 6),
                    "sigma_resid": round(math.sqrt(reml_full["sigma2_e"]), 6),
                    "icc_seed": round(reml_full["icc"], 4),
                    "reml_neg2ll_full": round(reml_full["neg2ll"], 4),
                    "ml_lrt_chi2": round(lrt_val, 4),
                    "ml_lrt_df": df_lrt,
                    "ml_lrt_p": float(f"{p_lrt:.6g}"),
                    "block_wald_F": round(f_val, 4),
                    "df_num": df_n,
                    "df_den": df_d,
                    "block_wald_p": float(f"{p_f:.6g}"),
                    "significant_at_05": int(p_f < 0.05),
                })

    return out_rows


def _paired_tost(
    base_vals: Sequence[float],
    cand_vals: Sequence[float],
    delta: float,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired two one-sided tests and exact 90%/95% CI on mean difference (df = n - 1)."""
    diffs = np.asarray(cand_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = sd_diff / math.sqrt(n)
    df = n - 1

    t90 = float(stats.t.ppf(1.0 - alpha, df))
    t95 = float(stats.t.ppf(1.0 - alpha / 2.0, df))

    if se == 0.0:
        p_tost = 0.0 if abs(mean_diff) < delta else 1.0
    else:
        t_low = (mean_diff + delta) / se
        t_high = (mean_diff - delta) / se
        p_low = float(stats.t.sf(t_low, df))
        p_high = float(stats.t.cdf(t_high, df))
        p_tost = max(p_low, p_high)

    ci90_low, ci90_high = mean_diff - t90 * se, mean_diff + t90 * se
    ci95_low, ci95_high = mean_diff - t95 * se, mean_diff + t95 * se
    return {
        "mean_diff": round(mean_diff, 6),
        "se_paired": round(se, 6),
        "p_tost_paired": p_tost,
        "ci90_paired_low": round(ci90_low, 6),
        "ci90_paired_high": round(ci90_high, 6),
        "ci95_paired_low": round(ci95_low, 6),
        "ci95_paired_high": round(ci95_high, 6),
        "equiv_paired": int(p_tost < alpha),
    }


def run_tost_holm_and_diff_ci(
    clean_best_rows: Sequence[Dict[str, Any]],
    clean_epoch100_rows: Sequence[Dict[str, Any]],
    boot_rows: Sequence[Dict[str, Any]],
    deltas: Sequence[float] = (0.01, 0.015),
) -> List[Dict[str, Any]]:
    """
    Compute Welch TOST + Paired TOST across the 15 non-baseline cells vs `D0_M0`,
    apply Holm-Bonferroni correction across the 15 tests, and attach 90%/95% CIs
    on the difference (seed-level t-CI + scene-level cluster bootstrap CI).
    """
    boot_map = {r["cell"]: r for r in boot_rows}
    out_rows: List[Dict[str, Any]] = []

    for ds_name, rows in [("best_round", clean_best_rows), ("epoch100", clean_epoch100_rows)]:
        # Preserve seed ordering [42, 1337, 2026]
        by_cell_seed = {(r["data_level"], r["model_level"], int(r["seed"])): float(r["macro_f1"]) for r in rows}
        base_vals = [by_cell_seed[("D0", "M0", s)] for s in SEEDS]

        for delta in deltas:
            block_rows: List[Dict[str, Any]] = []
            for d_lvl in DATA_LEVEL_ORDER:
                for m_lvl in MODEL_LEVEL_ORDER:
                    if (d_lvl, m_lvl) == ("D0", "M0"):
                        continue
                    cell = f"{d_lvl}_{m_lvl}"
                    cand_vals = [by_cell_seed[(d_lvl, m_lvl, s)] for s in SEEDS]
                    welch = compute_tost_equivalence(base_vals, cand_vals, delta=delta, alpha=0.05)
                    # Also compute Welch 90% CI on difference for direct visual inspection
                    t90_w = float(stats.t.ppf(0.95, float(welch["df"])))
                    w_diff = float(np.mean(cand_vals) - np.mean(base_vals))
                    w_se = float(welch["pooled_se"]) if welch.get("pooled_se", 0) else 0.0

                    paired = _paired_tost(base_vals, cand_vals, delta=delta, alpha=0.05)
                    br = boot_map.get(cell, {})
                    block_rows.append({
                        "dataset": ds_name,
                        "cell": cell,
                        "delta": delta,
                        "mean_base": round(float(np.mean(base_vals)), 6),
                        "mean_cand": round(float(np.mean(cand_vals)), 6),
                        "mean_diff": round(w_diff, 6),
                        "welch_se": round(w_se, 6),
                        "welch_df": welch.get("df", 4.0),
                        "welch_ci90_low": round(w_diff - t90_w * w_se, 6),
                        "welch_ci90_high": round(w_diff + t90_w * w_se, 6),
                        "welch_p_tost": float(welch["p_value_tost"]),
                        "welch_equiv_uncorrected": int(bool(welch["equivalent"])),
                        "paired_p_tost": paired["p_tost_paired"],
                        "paired_ci90_low": paired["ci90_paired_low"],
                        "paired_ci90_high": paired["ci90_paired_high"],
                        "paired_ci95_low": paired["ci95_paired_low"],
                        "paired_ci95_high": paired["ci95_paired_high"],
                        "paired_equiv_uncorrected": paired["equiv_paired"],
                        "boot_scene_ci90_low": br.get("diff_macro_f1_ci90_low", ""),
                        "boot_scene_ci90_high": br.get("diff_macro_f1_ci90_high", ""),
                        "boot_scene_ci95_low": br.get("diff_macro_f1_ci95_low", ""),
                        "boot_scene_ci95_high": br.get("diff_macro_f1_ci95_high", ""),
                        "boot_equiv_at_90ci": int(
                            br.get("diff_macro_f1_ci90_low", -999) >= -delta
                            and br.get("diff_macro_f1_ci90_high", 999) <= delta
                        ) if br else 0,
                    })

            adj_welch = holm_bonferroni_adjust([r["welch_p_tost"] for r in block_rows])
            adj_paired = holm_bonferroni_adjust([r["paired_p_tost"] for r in block_rows])
            for i, r in enumerate(block_rows):
                r["welch_p_tost_holm"] = round(adj_welch[i], 6)
                r["welch_equiv_holm"] = int(adj_welch[i] < 0.05)
                r["paired_p_tost_holm"] = round(adj_paired[i], 6)
                r["paired_equiv_holm"] = int(adj_paired[i] < 0.05)
                r["welch_p_tost"] = round(r["welch_p_tost"], 6)
                r["paired_p_tost"] = round(r["paired_p_tost"], 6)
            out_rows.extend(block_rows)

    return out_rows


def run_upgrade1_statistics(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    results_csv: Union[str, Path] = "outputs/results.csv",
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Execute full Upgrade 1 statistical re-analysis and save 4 CSVs."""
    out_root = ensure_dir(output_dir)
    matched_preds = cache["matched_preds"]
    labels = cache["test_labels"]
    meta = cache["test_meta"]

    # Build clean_best_round records matching load_clean_epoch100_rows schema
    clean_best_rows: List[Dict[str, Any]] = []
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                y_pred = matched_preds[(d_lvl, m_lvl, seed)]
                metrics = compute_full_metrics(labels, y_pred)
                clean_best_rows.append({
                    "data_level": d_lvl,
                    "model_level": m_lvl,
                    "seed": seed,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                })
    clean_ep100_rows = load_clean_epoch100_rows(results_csv)

    boot_rows = run_scene_cluster_bootstrap(matched_preds, labels, meta, n_boot=n_boot, seed=42)
    mcnemar_rows = run_paired_mcnemar_suite(matched_preds, labels, meta)
    lmm_rows = run_mixed_effects_suite(clean_best_rows, clean_ep100_rows)
    tost_rows = run_tost_holm_and_diff_ci(clean_best_rows, clean_ep100_rows, boot_rows)

    write_csv_rows(out_root / "upgrade1_scene_bootstrap_ci.csv", boot_rows)
    write_csv_rows(out_root / "upgrade1_mcnemar_tests.csv", mcnemar_rows)
    write_csv_rows(out_root / "upgrade1_mixed_effects.csv", lmm_rows)
    write_csv_rows(out_root / "upgrade1_tost_holm_and_diff_ci.csv", tost_rows)

    return {
        "bootstrap_rows": boot_rows,
        "mcnemar_rows": mcnemar_rows,
        "mixed_effects_rows": lmm_rows,
        "tost_holm_rows": tost_rows,
    }
