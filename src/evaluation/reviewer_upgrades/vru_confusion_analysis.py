"""
Upgrade 7: Quantify Geometric Mechanism of Pedestrian <-> Cyclist Confusion.

Stratifies `R_{P->C}` (true Pedestrians) and `R_{C->P}` (true Cyclists) against 3D range
(`distance_m`), raw Velodyne point count (`raw_num_points`), and occlusion across matched and
cross-density regimes (`D0->D0`, `D2->D2`, `D3->D3`, `D0->D3`, `D3->D0`), and fits multivariate
logistic regressions predicting `is_ped_to_cyc` / `is_cyc_to_ped` from `distance_m/10`,
`log2(raw_num_points)`, and `is_occluded`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score

from src.evaluation.zero_training_upgrades import DATA_LEVEL_ORDER, MODEL_LEVEL_ORDER, SEEDS

from .common import ensure_dir, write_csv_rows


def fit_fractional_logistic_clustered(
    X_features: np.ndarray,
    y_prop: np.ndarray,
    cluster_ids: Sequence[Any],
    feature_names: Sequence[str],
    l2_reg: float = 1e-6,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Fit object-level fractional logit (Papke-Wooldridge Bernoulli QPMLE) for y in [0, 1]
    with Liang-Zeger scene-cluster-robust sandwich standard errors:
        V_cl = (G / (G - 1)) * H^{-1} (sum_g u_g u_g^T) H^{-1}.
    """
    n = len(y_prop)
    X = np.column_stack([np.ones(n, dtype=np.float64), X_features.astype(np.float64)])
    yf = np.clip(np.asarray(y_prop, dtype=np.float64), 0.0, 1.0)
    k = X.shape[1]

    def nll(beta: np.ndarray) -> float:
        z = np.clip(X @ beta, -30.0, 30.0)
        pen = 0.5 * l2_reg * float(np.sum(beta[1:] ** 2))
        return float(np.sum(np.logaddexp(0.0, z) - yf * z)) + pen

    def grad(beta: np.ndarray) -> np.ndarray:
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - yf)
        g[1:] += l2_reg * beta[1:]
        return g

    res = optimize.minimize(nll, np.zeros(k, dtype=np.float64), jac=grad, method="BFGS")
    beta = res.x
    z = np.clip(X @ beta, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-z))
    w = np.maximum(probs * (1.0 - probs), 1e-12)
    info = (X * w[:, None]).T @ X + np.diag([0.0] + [l2_reg] * (k - 1))
    h_inv = np.linalg.inv(info)

    # Cluster-level scores u_g = sum_{i in g} (p_i - y_i) * x_i
    uniq_clusters, cl_inv = np.unique(np.asarray(list(cluster_ids)), return_inverse=True)
    n_clusters = len(uniq_clusters)
    scores = X * (probs - yf)[:, None]
    cluster_scores = np.zeros((n_clusters, k), dtype=np.float64)
    np.add.at(cluster_scores, cl_inv, scores)
    meat = cluster_scores.T @ cluster_scores
    dof_adj = float(n_clusters) / float(max(n_clusters - 1, 1)) if n_clusters > 1 else 1.0
    cov_cl = dof_adj * (h_inv @ meat @ h_inv)
    se_cl = np.sqrt(np.maximum(np.diag(cov_cl), 1e-15))

    p_bar = float(np.mean(yf))
    ll_model = -float(np.sum(np.logaddexp(0.0, z) - yf * z))
    ll_null = n * (p_bar * math.log(max(p_bar, 1e-12)) + (1.0 - p_bar) * math.log(max(1.0 - p_bar, 1e-12))) if 0.0 < p_bar < 1.0 else -1.0
    mcfadden_r2 = 1.0 - (ll_model / ll_null) if ll_null < 0 else 0.0
    y_bin = (yf > 0.0).astype(np.int64)
    auc = float(roc_auc_score(y_bin, probs)) if len(np.unique(y_bin)) == 2 else float("nan")

    names = ["intercept"] + list(feature_names)
    coef_rows: List[Dict[str, Any]] = []
    for idx, fname in enumerate(names):
        b = float(beta[idx])
        s = float(se_cl[idx])
        z_val = b / s if s > 0 else 0.0
        p_val = float(2.0 * stats.norm.sf(abs(z_val)))
        or_val = float(math.exp(min(30.0, max(-30.0, b))))
        or_lo = float(math.exp(min(30.0, max(-30.0, b - 1.95996 * s))))
        or_hi = float(math.exp(min(30.0, max(-30.0, b + 1.95996 * s))))
        coef_rows.append({
            "feature": fname,
            "coef_log_odds": round(b, 6),
            "se_cluster": round(s, 6),
            "odds_ratio": round(or_val, 4),
            "or_ci95_low": round(or_lo, 4),
            "or_ci95_high": round(or_hi, 4),
            "wald_z": round(z_val, 4),
            "p_value": float(f"{p_val:.6g}"),
        })

    model_stats = {
        "n_obs": int(n),
        "n_clusters": int(n_clusters),
        "mean_error_rate": round(p_bar, 6),
        "mcfadden_r2": round(mcfadden_r2, 4),
        "roc_auc_any_err": round(auc, 4) if not math.isnan(auc) else "",
    }
    return coef_rows, model_stats


def fit_multivariate_logistic(
    X_features: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    l2_reg: float = 1e-6,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Fit multivariate logistic regression via BFGS with tiny ridge for numerical safety,
    returning coefficient odds ratios, 95% CIs, Wald p-values, McFadden R^2, and AUC.
    """
    n = len(y)
    X = np.column_stack([np.ones(n, dtype=np.float64), X_features.astype(np.float64)])
    yf = y.astype(np.float64)
    k = X.shape[1]

    def nll(beta: np.ndarray) -> float:
        z = np.clip(X @ beta, -30.0, 30.0)
        pen = 0.5 * l2_reg * float(np.sum(beta[1:] ** 2))
        return float(np.sum(np.logaddexp(0.0, z) - yf * z)) + pen

    def grad(beta: np.ndarray) -> np.ndarray:
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - yf)
        g[1:] += l2_reg * beta[1:]
        return g

    res = optimize.minimize(nll, np.zeros(k, dtype=np.float64), jac=grad, method="BFGS")
    beta = res.x
    z = np.clip(X @ beta, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-z))
    w = np.maximum(probs * (1.0 - probs), 1e-12)
    info = (X * w[:, None]).T @ X + np.diag([0.0] + [l2_reg] * (k - 1))
    cov = np.linalg.inv(info)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-15))

    p_bar = float(np.mean(yf))
    ll_model = -float(np.sum(np.logaddexp(0.0, z) - yf * z))
    ll_null = n * (p_bar * math.log(max(p_bar, 1e-12)) + (1.0 - p_bar) * math.log(max(1.0 - p_bar, 1e-12))) if 0.0 < p_bar < 1.0 else -1.0
    mcfadden_r2 = 1.0 - (ll_model / ll_null) if ll_null < 0 else 0.0
    auc = float(roc_auc_score(yf, probs)) if len(np.unique(yf)) == 2 else float("nan")

    names = ["intercept"] + list(feature_names)
    coef_rows: List[Dict[str, Any]] = []
    for idx, fname in enumerate(names):
        b = float(beta[idx])
        s = float(se[idx])
        z_val = b / s if s > 0 else 0.0
        p_val = float(2.0 * stats.norm.sf(abs(z_val)))
        or_val = float(math.exp(min(30.0, max(-30.0, b))))
        or_lo = float(math.exp(min(30.0, max(-30.0, b - 1.95996 * s))))
        or_hi = float(math.exp(min(30.0, max(-30.0, b + 1.95996 * s))))
        coef_rows.append({
            "feature": fname,
            "coef_log_odds": round(b, 6),
            "se": round(s, 6),
            "odds_ratio": round(or_val, 4),
            "or_ci95_low": round(or_lo, 4),
            "or_ci95_high": round(or_hi, 4),
            "wald_z": round(z_val, 4),
            "p_value": float(f"{p_val:.6g}"),
        })

    model_stats = {
        "n_obs": int(n),
        "n_events": int(np.sum(yf)),
        "event_rate": round(p_bar, 6),
        "mcfadden_r2": round(mcfadden_r2, 4),
        "roc_auc": round(auc, 4) if not math.isnan(auc) else "",
    }
    return coef_rows, model_stats


def run_upgrade7_vru_confusion(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
) -> Dict[str, Any]:
    """Execute Upgrade 7 VRU confusion stratification and multivariate logistic regression."""
    out_root = ensure_dir(output_dir)
    labels = cache["test_labels"]
    meta = cache["test_meta"]
    cross_preds = cache["cross_preds"]

    dist = np.asarray([float(m["distance_m"]) for m in meta], dtype=np.float64)
    n_raw = np.asarray([float(m["raw_num_points"]) for m in meta], dtype=np.float64)
    occ = np.asarray([1.0 if int(m["occluded"]) > 0 else 0.0 for m in meta], dtype=np.float64)

    ped_idx = np.where(labels == 1)[0]
    cyc_idx = np.where(labels == 2)[0]

    dist_bins = [
        ("00_10m", (0.0, 10.0)),
        ("10_15m", (10.0, 15.0)),
        ("15_20m", (15.0, 20.0)),
        ("20_30m", (20.0, 30.0)),
        ("30m_plus", (30.0, 1e9)),
    ]
    pts_bins = [
        ("16_31pts", (16, 32)),
        ("32_63pts", (32, 64)),
        ("64_127pts", (64, 128)),
        ("128_255pts", (128, 256)),
        ("256plus_pts", (256, 10**9)),
    ]

    regimes = [
        ("D0_to_D0", "D0", "D0", "M0"),
        ("D0_to_D0", "D0", "D0", "M3"),
        ("D2_to_D2", "D2", "D2", "M0"),
        ("D2_to_D2", "D2", "D2", "M3"),
        ("D3_to_D3", "D3", "D3", "M0"),
        ("D3_to_D3", "D3", "D3", "M3"),
        ("D0_to_D3", "D0", "D3", "M0"),
        ("D0_to_D3", "D0", "D3", "M3"),
        ("D3_to_D0", "D3", "D0", "M0"),
        ("D3_to_D0", "D3", "D0", "M3"),
    ]

    strat_rows: List[Dict[str, Any]] = []
    logit_rows: List[Dict[str, Any]] = []

    for reg_name, tr_lvl, te_lvl, m_lvl in regimes:
        preds_seeds = [cross_preds[(tr_lvl, te_lvl, m_lvl, s)] for s in SEEDS]

        # 7a. Stratification by distance, raw points, and 2D (range3 x pts2)
        strata_defs: List[Tuple[str, str, np.ndarray]] = [("overall", "all", np.ones(len(labels), dtype=bool))]
        for bname, (lo, hi) in dist_bins:
            strata_defs.append(("distance_m", bname, (dist >= lo) & (dist < hi)))
        for bname, (lo, hi) in pts_bins:
            strata_defs.append(("raw_points", bname, (n_raw >= lo) & (n_raw < hi)))
        for db_name, d_lo, d_hi in [("near_<15m", 0.0, 15.0), ("mid_15_30m", 15.0, 30.0), ("far_>=30m", 30.0, 1e9)]:
            for pb_name, p_lo, p_hi in [("pts_<64", 16, 64), ("pts_>=64", 64, 10**9)]:
                strata_defs.append(
                    ("dist_x_pts", f"{db_name}|{pb_name}", (dist >= d_lo) & (dist < d_hi) & (n_raw >= p_lo) & (n_raw < p_hi))
                )

        for grp, sbin, bmask in strata_defs:
            p_sub = np.where(bmask & (labels == 1))[0]
            c_sub = np.where(bmask & (labels == 2))[0]

            r_p2c_s = [float(np.mean(ps[p_sub] == 2)) if len(p_sub) > 0 else float("nan") for ps in preds_seeds]
            r_c2p_s = [float(np.mean(ps[c_sub] == 1)) if len(c_sub) > 0 else float("nan") for ps in preds_seeds]
            rec_p_s = [float(np.mean(ps[p_sub] == 1)) if len(p_sub) > 0 else float("nan") for ps in preds_seeds]
            rec_c_s = [float(np.mean(ps[c_sub] == 2)) if len(c_sub) > 0 else float("nan") for ps in preds_seeds]

            strat_rows.append({
                "regime": reg_name,
                "train_data_level": tr_lvl,
                "test_data_level": te_lvl,
                "model_level": m_lvl,
                "stratum_group": grp,
                "stratum_bin": sbin,
                "n_pedestrian": int(len(p_sub)),
                "n_cyclist": int(len(c_sub)),
                "ped_recall_mean": round(float(np.mean(rec_p_s)), 6) if len(p_sub) > 0 else "",
                "r_ped_to_cyc_mean": round(float(np.mean(r_p2c_s)), 6) if len(p_sub) > 0 else "",
                "r_ped_to_cyc_std": round(float(np.std(r_p2c_s, ddof=1)), 6) if len(p_sub) > 0 else "",
                "cyc_recall_mean": round(float(np.mean(rec_c_s)), 6) if len(c_sub) > 0 else "",
                "r_cyc_to_ped_mean": round(float(np.mean(r_c2p_s)), 6) if len(c_sub) > 0 else "",
                "r_cyc_to_ped_std": round(float(np.std(r_c2p_s, ddof=1)), 6) if len(c_sub) > 0 else "",
            })

        # 7b. Logistic regression predicting object-level confusion probability across the 3 seeds
        # Stack 3 seeds per object (note: standard errors reflect 3x repeated seed observations OR use any-seed / seed42 / fractional mean -> let's use seed-averaged fractional outcome y_frac in [0,1] on N unique objects via IRLS/MLE OR fit on majority event + report seed-mean!)
        # Actually fitting on unique objects using soft response y_bar in [0, 1] (mean error rate across the 3 seeds per object) avoids inflating N by 3x while preserving N=1383 / N=418 exact sample size!
        for target_name, sub_idx, wrong_cls in [
            ("ped_to_cyc", ped_idx, 2),
            ("cyc_to_ped", cyc_idx, 1),
        ]:
            y_frac = np.mean(np.stack([(ps[sub_idx] == wrong_cls).astype(np.float64) for ps in preds_seeds], axis=0), axis=0)
            y_maj = (y_frac >= 0.5).astype(np.float64)
            X_feat = np.column_stack([
                dist[sub_idx] / 10.0,      # per +10m range increase
                np.log2(n_raw[sub_idx]),   # per doubling of raw points
                occ[sub_idx],              # occluded > 0
            ])
            f_names = ["distance_per_10m", "log2_raw_points", "occluded_gt0"]
            coefs, mstats = fit_multivariate_logistic(X_feat, y_maj, f_names)
            for c_row in coefs:
                logit_rows.append({
                    "regime": reg_name,
                    "model_level": m_lvl,
                    "confusion_direction": target_name,
                    **mstats,
                    **c_row,
                })

    # Also fit pooled shift logistic model comparing D0_to_D0, D0_to_D3, D3_to_D3, D3_to_D0 for M0 & M3
    for m_lvl in ("M0", "M3"):
        for target_name, sub_idx, wrong_cls in [("ped_to_cyc", ped_idx, 2), ("cyc_to_ped", cyc_idx, 1)]:
            xs, ys = [], []
            for tr_lvl, te_lvl in [("D0", "D0"), ("D0", "D3"), ("D3", "D3"), ("D3", "D0")]:
                preds_seeds = [cross_preds[(tr_lvl, te_lvl, m_lvl, s)] for s in SEEDS]
                y_maj = (np.mean([(ps[sub_idx] == wrong_cls).astype(np.float64) for ps in preds_seeds], axis=0) >= 0.5).astype(np.float64)
                shift_sparse = 1.0 if (tr_lvl == "D0" and te_lvl == "D3") else 0.0
                shift_dense = 1.0 if (tr_lvl == "D3" and te_lvl == "D0") else 0.0
                test_sparse = 1.0 if te_lvl == "D3" else 0.0
                X_blk = np.column_stack([
                    dist[sub_idx] / 10.0,
                    np.log2(n_raw[sub_idx]),
                    np.full(len(sub_idx), test_sparse),
                    np.full(len(sub_idx), shift_sparse),
                    np.full(len(sub_idx), shift_dense),
                ])
                xs.append(X_blk)
                ys.append(y_maj)

            coefs, mstats = fit_multivariate_logistic(
                np.vstack(xs),
                np.concatenate(ys),
                ["distance_per_10m", "log2_raw_points", "test_is_D3", "shift_D0_to_D3", "shift_D3_to_D0"],
            )
            for c_row in coefs:
                logit_rows.append({
                    "regime": "POOLED_SHIFT_MODEL",
                    "model_level": m_lvl,
                    "confusion_direction": target_name,
                    **mstats,
                    **c_row,
                })

    write_csv_rows(out_root / "upgrade7_vru_stratified.csv", strat_rows)
    write_csv_rows(out_root / "upgrade7_vru_logistic_regression.csv", logit_rows)

    # 7c. Object-level & scene-cluster-robust stability comparison across specifications
    stability_rows: List[Dict[str, Any]] = []
    matched_preds = cache.get("matched_preds", {})
    scene_ids_arr = np.asarray([str(m["scene_id"]) for m in meta])

    if len(matched_preds) == 48:
        all48_keys = [(d, m, s) for d in DATA_LEVEL_ORDER for m in MODEL_LEVEL_ORDER for s in SEEDS]
        d0_12_keys = [("D0", m, s) for m in MODEL_LEVEL_ORDER for s in SEEDS]

        for target_name, sub_idx, wrong_cls in [("ped_to_cyc", ped_idx, 2), ("cyc_to_ped", cyc_idx, 1)]:
            sc_sub = scene_ids_arr[sub_idx]
            y_all48 = np.mean(
                np.stack([(matched_preds[k][sub_idx] == wrong_cls).astype(np.float64) for k in all48_keys], axis=0),
                axis=0,
            )
            y_d0_12 = np.mean(
                np.stack([(matched_preds[k][sub_idx] == wrong_cls).astype(np.float64) for k in d0_12_keys], axis=0),
                axis=0,
            )

            x_multi = np.column_stack([dist[sub_idx] / 10.0, np.log2(n_raw[sub_idx]), occ[sub_idx]])
            x_pts = np.log2(n_raw[sub_idx])[:, None]
            x_dist = (dist[sub_idx] / 10.0)[:, None]

            specs = [
                ("all48_matched_frac_multivar", x_multi, y_all48, sc_sub, ["distance_per_10m", "log2_raw_points", "occluded_gt0"]),
                ("all48_matched_frac_univar_pts", x_pts, y_all48, sc_sub, ["log2_raw_points"]),
                ("all48_matched_frac_univar_dist", x_dist, y_all48, sc_sub, ["distance_per_10m"]),
                ("d0_12_matched_frac_multivar", x_multi, y_d0_12, sc_sub, ["distance_per_10m", "log2_raw_points", "occluded_gt0"]),
            ]
            for spec_name, xf, yf, cl, fnames in specs:
                coefs, mstats = fit_fractional_logistic_clustered(xf, yf, cl, fnames)
                for c_row in coefs:
                    stability_rows.append({
                        "specification": spec_name,
                        "confusion_direction": target_name,
                        **mstats,
                        **c_row,
                    })

            # Pooled shift model (M0, 3-seed fractional mean per object-regime, clustered by scene_id)
            xs_p, ys_p, cl_p = [], [], []
            for tr_lvl, te_lvl in [("D0", "D0"), ("D0", "D3"), ("D3", "D3"), ("D3", "D0")]:
                preds_seeds = [cross_preds[(tr_lvl, te_lvl, "M0", s)] for s in SEEDS]
                y_frac_r = np.mean(
                    np.stack([(ps[sub_idx] == wrong_cls).astype(np.float64) for ps in preds_seeds], axis=0),
                    axis=0,
                )
                shift_sparse = 1.0 if (tr_lvl == "D0" and te_lvl == "D3") else 0.0
                shift_dense = 1.0 if (tr_lvl == "D3" and te_lvl == "D0") else 0.0
                test_sparse = 1.0 if te_lvl == "D3" else 0.0
                xs_p.append(np.column_stack([
                    dist[sub_idx] / 10.0,
                    np.log2(n_raw[sub_idx]),
                    np.full(len(sub_idx), test_sparse),
                    np.full(len(sub_idx), shift_sparse),
                    np.full(len(sub_idx), shift_dense),
                ]))
                ys_p.append(y_frac_r)
                cl_p.append(sc_sub)

            coefs, mstats = fit_fractional_logistic_clustered(
                np.vstack(xs_p),
                np.concatenate(ys_p),
                np.concatenate(cl_p),
                ["distance_per_10m", "log2_raw_points", "test_is_D3", "shift_D0_to_D3", "shift_D3_to_D0"],
            )
            for c_row in coefs:
                stability_rows.append({
                    "specification": "pooled_shift_m0_scene_clustered",
                    "confusion_direction": target_name,
                    **mstats,
                    **c_row,
                })

        write_csv_rows(out_root / "upgrade7_vru_stability_check.csv", stability_rows)

    return {
        "stratified_rows": strat_rows,
        "logistic_rows": logit_rows,
        "stability_rows": stability_rows,
    }


DATA_LEVEL_RATIO: Dict[str, float] = {
    "D0": 1.0,
    "D1": 0.5,
    "D2": 0.25,
    "D3": 0.125,
}
