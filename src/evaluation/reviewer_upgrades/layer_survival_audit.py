"""
Upgrade 5: Test the "Layer Survival" Claim.

Audits whether PointNetMinimal's IMP layer survival profile (`conv1 > conv2 > fc3 > fc2 > conv3 > fc1`)
is a learned task structure or an initialization-scale artifact of global magnitude pruning on
Xavier-uniform weights:
  5a. Closed-form analytical survival under Xavier uniform initialization + Monte Carlo verification,
      correlated against all 48 empirical IMP checkpoints.
  5b. Cross-seed (within density) and cross-density (within seed/init) mask Jaccard overlap vs.
      layer-matched random independence expectation `s / (2 - s)`.
  5c. Dead-neuron / zeroed output and input channel counts per layer across all 48 checkpoints.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from scipy import optimize, stats

from src.deployment.loading import load_pointnet_checkpoint
from src.evaluation.zero_training_upgrades import (
    DATA_LEVEL_ORDER,
    MODEL_LEVELS,
    MODEL_LEVEL_ORDER,
    PRUNABLE_LAYER_NAMES,
    SEEDS,
    get_checkpoint_path,
)
from src.models.pointnet import PointNetMinimal

from .common import ensure_dir, write_csv_rows

POINTNET_LAYER_DIMS: List[Dict[str, Any]] = [
    {"layer_name": "conv1", "fan_in": 3, "fan_out": 64, "n_weights": 3 * 64},
    {"layer_name": "conv2", "fan_in": 64, "fan_out": 128, "n_weights": 64 * 128},
    {"layer_name": "conv3", "fan_in": 128, "fan_out": 1024, "n_weights": 128 * 1024},
    {"layer_name": "fc1", "fan_in": 1024, "fan_out": 512, "n_weights": 1024 * 512},
    {"layer_name": "fc2", "fan_in": 512, "fan_out": 256, "n_weights": 512 * 256},
    {"layer_name": "fc3", "fan_in": 256, "fan_out": 3, "n_weights": 256 * 3},
]


def solve_xavier_global_pruning_threshold(remaining_ratio: float) -> Tuple[float, Dict[str, float]]:
    """
    Solve exact global threshold `tau` such that:
        sum_l N_l * max(0, 1 - tau / a_l) / sum_l N_l = remaining_ratio,
    where `a_l = sqrt(6 / (fan_in_l + fan_out_l))` is the Xavier-uniform half-width.
    """
    r = float(remaining_ratio)
    if r >= 1.0:
        return 0.0, {d["layer_name"]: 1.0 for d in POINTNET_LAYER_DIMS}
    if r <= 0.0:
        a_max = max(math.sqrt(6.0 / (d["fan_in"] + d["fan_out"])) for d in POINTNET_LAYER_DIMS)
        return a_max, {d["layer_name"]: 0.0 for d in POINTNET_LAYER_DIMS}

    bounds = {
        d["layer_name"]: math.sqrt(6.0 / float(d["fan_in"] + d["fan_out"]))
        for d in POINTNET_LAYER_DIMS
    }
    total_w = float(sum(d["n_weights"] for d in POINTNET_LAYER_DIMS))

    def _surv_diff(tau: float) -> float:
        kept = sum(d["n_weights"] * max(0.0, 1.0 - tau / bounds[d["layer_name"]]) for d in POINTNET_LAYER_DIMS)
        return (kept / total_w) - r

    tau_star = float(optimize.brentq(_surv_diff, 0.0, max(bounds.values()), xtol=1e-12))
    layer_surv = {
        d["layer_name"]: max(0.0, 1.0 - tau_star / bounds[d["layer_name"]])
        for d in POINTNET_LAYER_DIMS
    }
    return tau_star, layer_surv


def monte_carlo_xavier_survival(
    remaining_ratio: float,
    n_trials: int = 30,
    seed: int = 123,
) -> Dict[str, Tuple[float, float]]:
    """Verify closed-form analytical Xavier survival against PyTorch global L1 pruning."""
    if remaining_ratio >= 1.0:
        return {name: (1.0, 0.0) for name in PRUNABLE_LAYER_NAMES}

    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)
    per_layer: Dict[str, List[float]] = {name: [] for name in PRUNABLE_LAYER_NAMES}
    prune_amount = 1.0 - float(remaining_ratio)

    try:
        for _ in range(n_trials):
            m = PointNetMinimal(num_classes=3)
            params = [(getattr(m, ln), "weight") for ln in PRUNABLE_LAYER_NAMES]
            prune.global_unstructured(
                params,
                pruning_method=prune.L1Unstructured,
                amount=prune_amount,
            )
            for ln in PRUNABLE_LAYER_NAMES:
                mask = getattr(m, ln).weight_mask
                per_layer[ln].append(float(mask.mean().item()))
    finally:
        torch.set_rng_state(rng_state)

    return {
        ln: (float(np.mean(vals)), float(np.std(vals, ddof=1)))
        for ln, vals in per_layer.items()
    }


def _extract_masks_and_dead_channels(model: PointNetMinimal) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Extract binary `(nonzero)` weight masks and exact dead-channel counts per layer."""
    weights: Dict[str, np.ndarray] = {}
    masks: Dict[str, np.ndarray] = {}
    for ln in PRUNABLE_LAYER_NAMES:
        w = getattr(model, ln).weight.detach().cpu().numpy()
        if w.ndim == 3:
            w = w[:, :, 0]
        weights[ln] = w
        masks[ln] = (w != 0.0)

    dead_rows: List[Dict[str, Any]] = []
    # Check hidden output channels for conv1->conv2, conv2->conv3, conv3->fc1, fc1->fc2, fc2->fc3
    pairs = [
        ("conv1", "conv2"),
        ("conv2", "conv3"),
        ("conv3", "fc1"),
        ("fc1", "fc2"),
        ("fc2", "fc3"),
    ]
    for cur_ln, next_ln in pairs:
        w_cur = weights[cur_ln]    # (C_out, C_in)
        w_nxt = weights[next_ln]   # (C_next, C_out)
        n_ch = w_cur.shape[0]
        zero_in = np.all(w_cur == 0.0, axis=1)
        zero_out = np.all(w_nxt == 0.0, axis=0)
        either = zero_in | zero_out
        both = zero_in & zero_out
        dead_rows.append({
            "layer_name": cur_ln,
            "next_layer": next_ln,
            "total_channels": int(n_ch),
            "zero_incoming_row": int(np.sum(zero_in)),
            "zero_outgoing_col": int(np.sum(zero_out)),
            "dead_either": int(np.sum(either)),
            "dead_both": int(np.sum(both)),
            "live_channels": int(n_ch - np.sum(either)),
            "dead_pct": round(100.0 * float(np.mean(either)), 2),
        })
    return masks, dead_rows


def _jaccard_and_dice(m1: np.ndarray, m2: np.ndarray) -> Tuple[float, float]:
    inter = int(np.count_nonzero(m1 & m2))
    union = int(np.count_nonzero(m1 | m2))
    tot = int(np.count_nonzero(m1) + np.count_nonzero(m2))
    jacc = float(inter) / float(union) if union > 0 else 1.0
    dice = (2.0 * float(inter)) / float(tot) if tot > 0 else 1.0
    return jacc, dice


def run_upgrade5_layer_survival_audit(
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    checkpoints_dir: Union[str, Path] = "checkpoints",
) -> Dict[str, Any]:
    """Execute Upgrade 5 analytical Xavier comparison, mask overlap, and dead-neuron audit."""
    out_root = ensure_dir(output_dir)

    # Load masks & dead-neuron stats across all 48 checkpoints
    all_masks: Dict[Tuple[str, str, int], Dict[str, np.ndarray]] = {}
    emp_surv: Dict[Tuple[str, str, int], Dict[str, float]] = {}
    dead_rows: List[Dict[str, Any]] = []

    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                ckpt = get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed)
                model = load_pointnet_checkpoint(ckpt)
                masks, d_list = _extract_masks_and_dead_channels(model)
                all_masks[(d_lvl, m_lvl, seed)] = masks
                emp_surv[(d_lvl, m_lvl, seed)] = {
                    ln: float(np.mean(masks[ln])) for ln in PRUNABLE_LAYER_NAMES
                }
                for dr in d_list:
                    dead_rows.append({
                        "data_level": d_lvl,
                        "model_level": m_lvl,
                        "remaining_ratio": MODEL_LEVELS[m_lvl]["remaining_ratio"],
                        "seed": int(seed),
                        **dr,
                    })

    # 5a. Analytical Xavier vs Empirical survival
    xavier_comp_rows: List[Dict[str, Any]] = []
    corr_summary_rows: List[Dict[str, Any]] = []

    for m_lvl in ("M1", "M2", "M3"):
        rem_ratio = MODEL_LEVELS[m_lvl]["remaining_ratio"]
        tau_star, xav_surv = solve_xavier_global_pruning_threshold(rem_ratio)
        mc_surv = monte_carlo_xavier_survival(rem_ratio, n_trials=30, seed=123)

        xav_vec = np.asarray([xav_surv[ln] for ln in PRUNABLE_LAYER_NAMES], dtype=np.float64)

        # Across D0..D3 and overall mean (all 12 runs at level m_lvl)
        for scope_name, d_list in [("ALL_D0_D3", DATA_LEVEL_ORDER)] + [(d, [d]) for d in DATA_LEVEL_ORDER]:
            emp_vec = []
            for d_info in POINTNET_LAYER_DIMS:
                ln = d_info["layer_name"]
                vals = [emp_surv[(d, m_lvl, s)][ln] for d in d_list for s in SEEDS]
                mean_emp = float(np.mean(vals))
                std_emp = float(np.std(vals, ddof=1))
                emp_vec.append(mean_emp)
                mc_mean, mc_sd = mc_surv[ln]
                if scope_name == "ALL_D0_D3" or d_list[0] == "D0":
                    xavier_comp_rows.append({
                        "scope": scope_name,
                        "model_level": m_lvl,
                        "remaining_ratio": rem_ratio,
                        "layer_name": ln,
                        "fan_in": d_info["fan_in"],
                        "fan_out": d_info["fan_out"],
                        "n_weights": d_info["n_weights"],
                        "xavier_bound_a": round(math.sqrt(6.0 / (d_info["fan_in"] + d_info["fan_out"])), 6),
                        "analytical_tau": round(tau_star, 6),
                        "xavier_analytical_survival": round(xav_surv[ln], 6),
                        "xavier_mc_mean": round(mc_mean, 6),
                        "xavier_mc_std": round(mc_sd, 6),
                        "empirical_imp_mean": round(mean_emp, 6),
                        "empirical_imp_std": round(std_emp, 6),
                        "diff_imp_minus_xavier_pp": round(100.0 * (mean_emp - xav_surv[ln]), 3),
                    })

            emp_arr = np.asarray(emp_vec, dtype=np.float64)
            r_pearson, p_pearson = stats.pearsonr(xav_vec, emp_arr)
            rho_spearman, p_spearman = stats.spearmanr(xav_vec, emp_arr)
            mae_pp = 100.0 * float(np.mean(np.abs(emp_arr - xav_vec)))
            rmse_pp = 100.0 * float(np.sqrt(np.mean((emp_arr - xav_vec) ** 2)))
            corr_summary_rows.append({
                "scope": scope_name,
                "model_level": m_lvl,
                "remaining_ratio": rem_ratio,
                "analytical_tau": round(tau_star, 6),
                "pearson_r": round(float(r_pearson), 6),
                "pearson_p": round(float(p_pearson), 6),
                "spearman_rho": round(float(rho_spearman), 6),
                "mae_pp": round(mae_pp, 3),
                "rmse_pp": round(rmse_pp, 3),
                "max_abs_diff_pp": round(100.0 * float(np.max(np.abs(emp_arr - xav_vec))), 3),
            })

    # 5b. Mask overlap: cross-seed within density AND cross-density within seed
    overlap_rows: List[Dict[str, Any]] = []
    seed_pairs = list(itertools.combinations(SEEDS, 2))
    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in ("M1", "M2", "M3"):
            for ln in PRUNABLE_LAYER_NAMES + ["GLOBAL_ALL"]:
                jaccs = []
                dices = []
                surv_vals = []
                for s1, s2 in seed_pairs:
                    if ln == "GLOBAL_ALL":
                        m1 = np.concatenate([all_masks[(d_lvl, m_lvl, s1)][k].ravel() for k in PRUNABLE_LAYER_NAMES])
                        m2 = np.concatenate([all_masks[(d_lvl, m_lvl, s2)][k].ravel() for k in PRUNABLE_LAYER_NAMES])
                    else:
                        m1 = all_masks[(d_lvl, m_lvl, s1)][ln]
                        m2 = all_masks[(d_lvl, m_lvl, s2)][ln]
                    j, dc = _jaccard_and_dice(m1, m2)
                    jaccs.append(j)
                    dices.append(dc)
                    surv_vals.append(0.5 * (float(np.mean(m1)) + float(np.mean(m2))))
                s_mean = float(np.mean(surv_vals))
                expected_rand_jacc = s_mean / (2.0 - s_mean) if s_mean < 2.0 else 1.0
                obs_j = float(np.mean(jaccs))
                overlap_rows.append({
                    "comparison_type": "cross_seed_same_density",
                    "group": d_lvl,
                    "model_level": m_lvl,
                    "layer_name": ln,
                    "mean_survival": round(s_mean, 6),
                    "random_baseline_jaccard": round(expected_rand_jacc, 6),
                    "observed_jaccard_mean": round(obs_j, 6),
                    "observed_jaccard_std": round(float(np.std(jaccs, ddof=1)), 6),
                    "observed_dice_mean": round(float(np.mean(dices)), 6),
                    "excess_over_random_pp": round(100.0 * (obs_j - expected_rand_jacc), 3),
                })

    # Same-seed cross-density comparison (D0 vs D1, D2, D3 — tests shared initialization alignment)
    for tgt_d in ("D1", "D2", "D3"):
        for m_lvl in ("M1", "M2", "M3"):
            for ln in PRUNABLE_LAYER_NAMES + ["GLOBAL_ALL"]:
                jaccs = []
                dices = []
                surv_vals = []
                for seed in SEEDS:
                    if ln == "GLOBAL_ALL":
                        m1 = np.concatenate([all_masks[("D0", m_lvl, seed)][k].ravel() for k in PRUNABLE_LAYER_NAMES])
                        m2 = np.concatenate([all_masks[(tgt_d, m_lvl, seed)][k].ravel() for k in PRUNABLE_LAYER_NAMES])
                    else:
                        m1 = all_masks[("D0", m_lvl, seed)][ln]
                        m2 = all_masks[(tgt_d, m_lvl, seed)][ln]
                    j, dc = _jaccard_and_dice(m1, m2)
                    jaccs.append(j)
                    dices.append(dc)
                    surv_vals.append(0.5 * (float(np.mean(m1)) + float(np.mean(m2))))
                s_mean = float(np.mean(surv_vals))
                expected_rand_jacc = s_mean / (2.0 - s_mean) if s_mean < 2.0 else 1.0
                obs_j = float(np.mean(jaccs))
                overlap_rows.append({
                    "comparison_type": "cross_density_same_seed",
                    "group": f"D0_vs_{tgt_d}",
                    "model_level": m_lvl,
                    "layer_name": ln,
                    "mean_survival": round(s_mean, 6),
                    "random_baseline_jaccard": round(expected_rand_jacc, 6),
                    "observed_jaccard_mean": round(obs_j, 6),
                    "observed_jaccard_std": round(float(np.std(jaccs, ddof=1)), 6),
                    "observed_dice_mean": round(float(np.mean(dices)), 6),
                    "excess_over_random_pp": round(100.0 * (obs_j - expected_rand_jacc), 3),
                })

    write_csv_rows(out_root / "upgrade5_xavier_vs_empirical_survival.csv", xavier_comp_rows)
    write_csv_rows(out_root / "upgrade5_xavier_correlation_summary.csv", corr_summary_rows)
    write_csv_rows(out_root / "upgrade5_mask_overlap.csv", overlap_rows)
    write_csv_rows(out_root / "upgrade5_dead_neurons.csv", dead_rows)

    return {
        "xavier_vs_empirical": xavier_comp_rows,
        "xavier_correlations": corr_summary_rows,
        "mask_overlap": overlap_rows,
        "dead_neurons": dead_rows,
    }
