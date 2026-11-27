"""
Upgrade 8: Mixed-Density Test-Time Proxy (`D0` + `D2` Routing & Ensemble).

Tunes point-count threshold `tau` strictly on `val.txt` (pooled across `D0..D3` FPS)
and evaluates zero-retraining proxy policies (`D0_only`, `D2_only`, `Routed_Hard`,
`Ensemble_50_50`, `Soft_Routed_Ensemble`) on `test.txt` (`D0..D3` FPS) and under
realistic perturbations (`beam_16`, `beam_8`, `viewpoint_occ_50`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.evaluation.zero_training_upgrades import (
    DATA_LEVEL_ORDER,
    SEEDS,
    PackedPointNetEvaluator,
    get_checkpoint_path,
)

from .common import compute_full_metrics, ensure_dir, predict_log_probs, write_csv_rows

ROUTING_THRESHOLD_GRID: Tuple[int, ...] = (24, 32, 48, 64, 80, 96, 128, 160, 192, 256)


def _softmax_from_log_probs(log_probs: np.ndarray) -> np.ndarray:
    shifted = log_probs - np.max(log_probs, axis=1, keepdims=True)
    probs = np.exp(shifted)
    return probs / np.sum(probs, axis=1, keepdims=True)


def combine_proxy_predictions(
    lp_d0: np.ndarray,
    lp_d2: np.ndarray,
    obs_counts: np.ndarray,
    policy: str,
    tau: int = 64,
    soft_width: float = 0.75,
) -> np.ndarray:
    """Compute discrete predictions `(N,)` under a given dual-checkpoint proxy policy."""
    if policy == "D0_only":
        return np.argmax(lp_d0, axis=1).astype(np.int64)
    if policy == "D2_only":
        return np.argmax(lp_d2, axis=1).astype(np.int64)

    p0 = _softmax_from_log_probs(lp_d0)
    p2 = _softmax_from_log_probs(lp_d2)

    if policy == "Routed_Hard":
        use_d0 = (obs_counts >= float(tau))[:, None]
        p_comb = np.where(use_d0, p0, p2)
        return np.argmax(p_comb, axis=1).astype(np.int64)

    if policy == "Ensemble_50_50":
        return np.argmax(0.5 * p0 + 0.5 * p2, axis=1).astype(np.int64)

    if policy == "Soft_Routed_Ensemble":
        log_diff = (np.log2(np.maximum(obs_counts.astype(np.float64), 1.0)) - math.log2(float(tau))) / float(soft_width)
        w0 = (1.0 / (1.0 + np.exp(-np.clip(log_diff, -20.0, 20.0))))[:, None]
        return np.argmax(w0 * p0 + (1.0 - w0) * p2, axis=1).astype(np.int64)

    raise ValueError(f"Unknown proxy policy: {policy}")


def run_upgrade8_mixed_density_proxy(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    checkpoints_dir: Union[str, Path] = "checkpoints",
    perturb_conditions: Optional[Dict[str, Tuple[List[np.ndarray], np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Execute Upgrade 8 validation threshold selection and test-set proxy evaluation."""
    out_root = ensure_dir(output_dir)

    val_labels = cache["val_labels"]
    test_labels = cache["test_labels"]
    val_variants = cache["val_variants"]
    test_variants = cache["test_variants"]
    val_lps = cache["val_log_probs"]
    test_lps = cache["test_log_probs"]

    val_counts = {
        lvl: np.asarray([arr.shape[0] for arr in val_variants[lvl]], dtype=np.int64)
        for lvl in DATA_LEVEL_ORDER
    }
    test_counts = {
        lvl: np.asarray([arr.shape[0] for arr in test_variants[lvl]], dtype=np.int64)
        for lvl in DATA_LEVEL_ORDER
    }

    sweep_rows: List[Dict[str, Any]] = []
    proxy_rows: List[Dict[str, Any]] = []
    best_tau_by_model: Dict[str, int] = {}

    policies = ["D0_only", "D2_only", "Routed_Hard", "Ensemble_50_50", "Soft_Routed_Ensemble"]

    for m_lvl in ("M0", "M3"):
        # 1. Validation sweep over point-count threshold tau (mean Macro F1 across D0..D3 val)
        tau_scores: List[Tuple[int, float]] = []
        for tau in ROUTING_THRESHOLD_GRID:
            f1_per_lvl = []
            acc_per_lvl = []
            for te_lvl in DATA_LEVEL_ORDER:
                for seed in SEEDS:
                    preds = combine_proxy_predictions(
                        val_lps[("D0", te_lvl, m_lvl, seed)],
                        val_lps[("D2", te_lvl, m_lvl, seed)],
                        val_counts[te_lvl],
                        policy="Routed_Hard",
                        tau=tau,
                    )
                    m = compute_full_metrics(val_labels, preds)
                    f1_per_lvl.append(float(m["macro_f1"]))
                    acc_per_lvl.append(float(m["accuracy"]))
            mean_f1 = float(np.mean(f1_per_lvl))
            mean_acc = float(np.mean(acc_per_lvl))
            tau_scores.append((tau, mean_f1))
            sweep_rows.append({
                "model_level": m_lvl,
                "tau_points": tau,
                "val_mean_macro_f1": round(mean_f1, 6),
                "val_mean_accuracy": round(mean_acc, 6),
            })

        best_tau = max(tau_scores, key=lambda kv: kv[1])[0]
        best_tau_by_model[m_lvl] = best_tau

        # 2. Evaluate all 5 policies on test.txt D0..D3 FPS
        for pol in policies:
            per_seed_lvl: Dict[Tuple[int, str], Dict[str, Any]] = {}
            for te_lvl in DATA_LEVEL_ORDER:
                f1s, accs, cycs, peds, p2cs, c2ps = [], [], [], [], [], []
                for seed in SEEDS:
                    preds = combine_proxy_predictions(
                        test_lps[("D0", te_lvl, m_lvl, seed)],
                        test_lps[("D2", te_lvl, m_lvl, seed)],
                        test_counts[te_lvl],
                        policy=pol,
                        tau=best_tau,
                    )
                    m = compute_full_metrics(test_labels, preds)
                    per_seed_lvl[(seed, te_lvl)] = m
                    f1s.append(float(m["macro_f1"]))
                    accs.append(float(m["accuracy"]))
                    cycs.append(float(m["recall_cyclist"]))
                    peds.append(float(m["recall_pedestrian"]))
                    p2cs.append(float(m["r_ped_to_cyc"]))
                    c2ps.append(float(m["r_cyc_to_ped"]))

                proxy_rows.append({
                    "model_level": m_lvl,
                    "policy": pol,
                    "val_tuned_tau": best_tau,
                    "eval_condition": f"fps_{te_lvl}",
                    "accuracy_mean": round(float(np.mean(accs)), 6),
                    "accuracy_std": round(float(np.std(accs, ddof=1)), 6),
                    "macro_f1_mean": round(float(np.mean(f1s)), 6),
                    "macro_f1_std": round(float(np.std(f1s, ddof=1)), 6),
                    "recall_pedestrian_mean": round(float(np.mean(peds)), 6),
                    "recall_cyclist_mean": round(float(np.mean(cycs)), 6),
                    "r_ped_to_cyc_mean": round(float(np.mean(p2cs)), 6),
                    "r_cyc_to_ped_mean": round(float(np.mean(c2ps)), 6),
                })

            # Aggregate Mean across D0..D3 and Worst-Case across D0..D3 (seed-wise then mean)
            seed_mean_f1 = [float(np.mean([per_seed_lvl[(s, d)]["macro_f1"] for d in DATA_LEVEL_ORDER])) for s in SEEDS]
            seed_min_f1 = [float(np.min([per_seed_lvl[(s, d)]["macro_f1"] for d in DATA_LEVEL_ORDER])) for s in SEEDS]
            seed_mean_acc = [float(np.mean([per_seed_lvl[(s, d)]["accuracy"] for d in DATA_LEVEL_ORDER])) for s in SEEDS]
            seed_min_acc = [float(np.min([per_seed_lvl[(s, d)]["accuracy"] for d in DATA_LEVEL_ORDER])) for s in SEEDS]
            seed_mean_cyc = [float(np.mean([per_seed_lvl[(s, d)]["recall_cyclist"] for d in DATA_LEVEL_ORDER])) for s in SEEDS]
            seed_min_cyc = [float(np.min([per_seed_lvl[(s, d)]["recall_cyclist"] for d in DATA_LEVEL_ORDER])) for s in SEEDS]

            for agg_label, a_vals, f_vals, c_vals in [
                ("MEAN_D0_D3", seed_mean_acc, seed_mean_f1, seed_mean_cyc),
                ("WORST_D0_D3", seed_min_acc, seed_min_f1, seed_min_cyc),
            ]:
                proxy_rows.append({
                    "model_level": m_lvl,
                    "policy": pol,
                    "val_tuned_tau": best_tau,
                    "eval_condition": agg_label,
                    "accuracy_mean": round(float(np.mean(a_vals)), 6),
                    "accuracy_std": round(float(np.std(a_vals, ddof=1)), 6),
                    "macro_f1_mean": round(float(np.mean(f_vals)), 6),
                    "macro_f1_std": round(float(np.std(f_vals, ddof=1)), 6),
                    "recall_pedestrian_mean": "",
                    "recall_cyclist_mean": round(float(np.mean(c_vals)), 6),
                    "r_ped_to_cyc_mean": "",
                    "r_cyc_to_ped_mean": "",
                })

        # 3. Also evaluate on realistic perturbations if passed from Upgrade 4
        if perturb_conditions is not None:
            for p_name in ("beam_16", "beam_8", "viewpoint_occ_50"):
                if p_name not in perturb_conditions:
                    continue
                norm_nonempty, nonempty_mask, counts_all = perturb_conditions[p_name]
                y_surv = test_labels[nonempty_mask]
                c_surv = counts_all[nonempty_mask]

                lps_d0: Dict[int, np.ndarray] = {}
                lps_d2: Dict[int, np.ndarray] = {}
                for seed in SEEDS:
                    ev0 = PackedPointNetEvaluator.from_checkpoint(get_checkpoint_path(checkpoints_dir, "D0", m_lvl, seed))
                    ev2 = PackedPointNetEvaluator.from_checkpoint(get_checkpoint_path(checkpoints_dir, "D2", m_lvl, seed))
                    lps_d0[seed] = predict_log_probs(ev0, norm_nonempty)
                    lps_d2[seed] = predict_log_probs(ev2, norm_nonempty)

                for pol in policies:
                    f1s, accs, cycs, peds, p2cs, c2ps = [], [], [], [], [], []
                    for seed in SEEDS:
                        preds = combine_proxy_predictions(
                            lps_d0[seed], lps_d2[seed], c_surv, policy=pol, tau=best_tau
                        )
                        m = compute_full_metrics(y_surv, preds)
                        f1s.append(float(m["macro_f1"]))
                        accs.append(float(m["accuracy"]))
                        cycs.append(float(m["recall_cyclist"]))
                        peds.append(float(m["recall_pedestrian"]))
                        p2cs.append(float(m["r_ped_to_cyc"]))
                        c2ps.append(float(m["r_cyc_to_ped"]))

                    proxy_rows.append({
                        "model_level": m_lvl,
                        "policy": pol,
                        "val_tuned_tau": best_tau,
                        "eval_condition": f"cond_{p_name}",
                        "accuracy_mean": round(float(np.mean(accs)), 6),
                        "accuracy_std": round(float(np.std(accs, ddof=1)), 6),
                        "macro_f1_mean": round(float(np.mean(f1s)), 6),
                        "macro_f1_std": round(float(np.std(f1s, ddof=1)), 6),
                        "recall_pedestrian_mean": round(float(np.mean(peds)), 6),
                        "recall_cyclist_mean": round(float(np.mean(cycs)), 6),
                        "r_ped_to_cyc_mean": round(float(np.mean(p2cs)), 6),
                        "r_cyc_to_ped_mean": round(float(np.mean(c2ps)), 6),
                    })

    write_csv_rows(out_root / "upgrade8_routing_val_sweep.csv", sweep_rows)
    write_csv_rows(out_root / "upgrade8_mixed_density_proxy.csv", proxy_rows)

    return {
        "best_tau_by_model": best_tau_by_model,
        "val_sweep": sweep_rows,
        "proxy_rows": proxy_rows,
    }
