"""
CLI Runner for All 9 Reviewer Upgrades (Zero Retraining).

Usage examples:
  venv\\Scripts\\python.exe scripts/run_reviewer_upgrades.py --all
  venv\\Scripts\\python.exe scripts/run_reviewer_upgrades.py --only 1 5 6
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.reviewer_upgrades.common import ensure_dir, load_or_build_prediction_cache  # noqa: E402
from src.evaluation.reviewer_upgrades.filter_audit import run_upgrade3_filter_audit  # noqa: E402
from src.evaluation.reviewer_upgrades.layer_survival_audit import run_upgrade5_layer_survival_audit  # noqa: E402
from src.evaluation.reviewer_upgrades.mixed_density_proxy import run_upgrade8_mixed_density_proxy  # noqa: E402
from src.evaluation.reviewer_upgrades.padding_bn_check import run_upgrade9_padding_bn_check  # noqa: E402
from src.evaluation.reviewer_upgrades.realistic_perturbations import run_upgrade4_realistic_perturbations  # noqa: E402
from src.evaluation.reviewer_upgrades.runtime_quantization import run_upgrade6_runtime_and_quantization  # noqa: E402
from src.evaluation.reviewer_upgrades.split_leakage import run_upgrade2_split_leakage  # noqa: E402
from src.evaluation.reviewer_upgrades.statistics_audit import run_upgrade1_statistics  # noqa: E402
from src.evaluation.reviewer_upgrades.vru_confusion_analysis import run_upgrade7_vru_confusion  # noqa: E402


def _read_csv_if_exists(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_consolidated_report(out_root: Path, timings: Dict[str, float]) -> str:
    """Build consolidated Markdown report summarizing all executed CSV artifacts under `out_root`."""
    lines: List[str] = [
        "# Reviewer Upgrades v2 — Complete Empirical Results",
        "",
        "Generated without retraining from the 48 saved checkpoints (`checkpoints/traj_*/best_round_{0..3}.pt`) on KITTI.",
        "",
        "## Execution Timings",
        "",
        "| Module | Wall Time (s) |",
        "| :--- | :---: |",
    ]
    for name, sec in timings.items():
        lines.append(f"| {name} | {sec:.2f} |")

    # Upgrade 1
    lmm = _read_csv_if_exists(out_root / "upgrade1_mixed_effects.csv")
    boot = _read_csv_if_exists(out_root / "upgrade1_scene_bootstrap_ci.csv")
    mcn = _read_csv_if_exists(out_root / "upgrade1_mcnemar_tests.csv")
    tost = _read_csv_if_exists(out_root / "upgrade1_tost_holm_and_diff_ci.csv")
    if lmm and boot and tost:
        lines += [
            "",
            "## Upgrade 1: Statistics Audit (Scene Bootstrap, McNemar, Seed Mixed-Effects, Holm TOST)",
            "",
            "### 1a. Mixed-Effects Model with Seed Random Intercept (`best_round`, N=48)",
            "| Metric | Term | sigma_seed | sigma_resid | ICC | ML LRT chi2 (df) | LRT p | Block Wald F (df1, df2) | Wald p |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in lmm:
            if r["dataset"] == "best_round":
                lines.append(
                    f"| {r['metric']} | {r['term']} | {r['sigma_seed']} | {r['sigma_resid']} | {r['icc_seed']} | "
                    f"{r['ml_lrt_chi2']} ({r['ml_lrt_df']}) | {r['ml_lrt_p']} | "
                    f"{r['block_wald_F']} ({r['df_num']},{r['df_den']}) | {r['block_wald_p']} |"
                )

        lines += [
            "",
            "### 1b. Scene-Cluster Bootstrap (B=2000), McNemar Vote & Holm TOST vs `D0_M0` (`best_round`, delta=0.01)",
            "| Cell | Macro F1 [95% Scene Boot CI] | Diff vs D0_M0 [90% Boot CI] | McNemar Vote p (Holm) | Paired TOST p (Holm) | Welch TOST p (Holm) | Boot 90% CI in +-1%? |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        mcn_map = {r["cell"]: r for r in mcn}
        tost_map = {r["cell"]: r for r in tost if r["dataset"] == "best_round" and float(r["delta"]) == 0.01}
        for r in boot:
            cell = r["cell"]
            mc = mcn_map.get(cell, {})
            ts = tost_map.get(cell, {})
            mc_s = f"{mc.get('all_p_exact', '—')} ({mc.get('all_p_exact_holm', '—')})" if mc else "—"
            pt_s = f"{ts.get('paired_p_tost', '—')} ({ts.get('paired_p_tost_holm', '—')})" if ts else "—"
            wt_s = f"{ts.get('welch_p_tost', '—')} ({ts.get('welch_p_tost_holm', '—')})" if ts else "—"
            eq_s = "YES" if r["boot_equiv_delta_010_at_90ci"] == "1" else "NO"
            lines.append(
                f"| {cell} | {float(r['macro_f1_mean']):.4f} [{float(r['macro_f1_ci95_low']):.4f}, {float(r['macro_f1_ci95_high']):.4f}] | "
                f"{float(r['diff_macro_f1_vs_d0m0']):+.4f} [{float(r['diff_macro_f1_ci90_low']):+.4f}, {float(r['diff_macro_f1_ci90_high']):+.4f}] | "
                f"{mc_s} | {pt_s} | {wt_s} | {eq_s} |"
            )

    # Upgrade 2
    drv_sum = _read_csv_if_exists(out_root / "upgrade2_drive_overlap_summary.csv")
    u2_dist = _read_csv_if_exists(out_root / "upgrade2_split_leakage_by_distance.csv")
    u2_trend = _read_csv_if_exists(out_root / "upgrade2_split_leakage_trend.csv")
    if drv_sum and u2_dist and u2_trend:
        ds = drv_sum[0]
        lines += [
            "",
            "## Upgrade 2: Split Leakage Audit (KITTI Drive & Frame Distance)",
            f"- Unique drives across splits: train={ds['train_drives']}, val={ds['val_drives']}, test={ds['test_drives']} "
            f"(shared test/train drives={ds['test_drives_shared_with_train']}, disjoint test drives={ds['test_drives_disjoint_from_train']}).",
            f"- Test objects in same drive as >=1 train frame: {ds['test_objects_same_drive']} "
            f"(median nearest train distance={ds['same_drive_dist_median_frames']} frames); disjoint drive test objects: {ds['test_objects_disjoint_drive']}.",
            "",
            "### Accuracy & Macro F1 vs Nearest Train Frame Distance (`D0_M0`, `D2_M3`, `D3_M3`)",
            "| Cell | d<=5 Acc (F1) | far >50 / disjoint Acc (F1) | Disjoint Drive Acc | Same-Drive Acc | Obj Spearman rho | Scene Spearman rho (p) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in u2_trend:
            lines.append(
                f"| {r['cell']} | {float(r['near_le5_acc']):.4f} ({float(r['near_le5_macro_f1']):.4f}) | "
                f"{float(r['far_gt50_or_disjoint_acc']):.4f} ({float(r['far_gt50_or_disjoint_macro_f1']):.4f}) | "
                f"{r['disjoint_drive_acc_mean']} | {r['same_drive_acc_mean']} | "
                f"{r['obj_spearman_rho_mean']} | {r['scene_level_spearman_rho']} ({r['scene_level_spearman_p']}) |"
            )

    # Upgrade 3
    u3 = _read_csv_if_exists(out_root / "upgrade3_dropped_objects_summary.csv")
    if u3:
        lines += [
            "",
            "## Upgrade 3: Raw `N_raw >= 16` Filter Audit (All 7,481 KITTI Scenes)",
            "",
            "| Stratum Type | Stratum | Total | Kept (>=16) | Dropped (<16) | 0-pt | 1-15pt | Drop Rate (%) | Mean Dist Kept / Drop (m) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in u3:
            if r["stratum_type"] in ("overall", "by_class", "by_distance_3bin", "by_class_x_dist3"):
                lines.append(
                    f"| {r['stratum_type']} | {r['stratum']} | {r['total_annotated']} | {r['kept_ge16']} | "
                    f"{r['dropped_lt16']} | {r['dropped_0pts']} | {r['dropped_1_to_15pts']} | {r['drop_rate_pct']}% | "
                    f"{r['mean_dist_kept_m']} / {r['mean_dist_dropped_m']} |"
                )

    # Upgrade 4
    u4 = _read_csv_if_exists(out_root / "upgrade4_realistic_perturbations.csv")
    if u4:
        lines += [
            "",
            "## Upgrade 4: Realistic Test-Time Perturbations (Per-Beam Ring, Viewpoint Occlusion, Yaw Noise)",
            "",
            "| Condition | Survival (>=1 pt) | `D0_M0` Cond F1 (Uncond Acc) | `D2_M0` Cond F1 (Uncond Acc) | `D2_M3` Cond F1 (Uncond Acc) | `D3_M3` Cond F1 (Uncond Acc) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        cond_order = []
        for r in u4:
            if r["condition"] not in cond_order:
                cond_order.append(r["condition"])
        for cond in cond_order:
            def _agg(tr: str, ml: str) -> str:
                sub = [r for r in u4 if r["condition"] == cond and r["train_data_level"] == tr and r["model_level"] == ml]
                f1 = float(np.mean([float(x["cond_macro_f1"]) for x in sub]))
                ua = float(np.mean([float(x["uncond_accuracy"]) for x in sub]))
                return f"{f1:.4f} ({ua:.4f})"
            sample = next(r for r in u4 if r["condition"] == cond)
            lines.append(
                f"| {cond} | {sample['n_surviving_ge1']}/{sample['n_total']} | "
                f"{_agg('D0','M0')} | {_agg('D2','M0')} | {_agg('D2','M3')} | {_agg('D3','M3')} |"
            )

    # Upgrade 5
    u5_xav = _read_csv_if_exists(out_root / "upgrade5_xavier_vs_empirical_survival.csv")
    u5_cor = _read_csv_if_exists(out_root / "upgrade5_xavier_correlation_summary.csv")
    u5_ov = _read_csv_if_exists(out_root / "upgrade5_mask_overlap.csv")
    u5_dead = _read_csv_if_exists(out_root / "upgrade5_dead_neurons.csv")
    if u5_xav and u5_cor and u5_ov:
        lines += [
            "",
            "## Upgrade 5: Analytical Xavier Scale Artifact, Mask Overlap & Dead Neurons",
            "",
            "### 5a. Analytical Xavier vs. Empirical IMP (`ALL_D0_D3` mean over 12 runs per level)",
            "| Level | Layer | Xavier Bound `a_l` | Analytical Tau | Analytical Xavier (%) | MC Xavier (%) | Empirical IMP (%) | Diff (pp) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in u5_xav:
            if r["scope"] == "ALL_D0_D3":
                lines.append(
                    f"| {r['model_level']} | {r['layer_name']} | {r['xavier_bound_a']} | {r['analytical_tau']} | "
                    f"{100*float(r['xavier_analytical_survival']):.2f}% | {100*float(r['xavier_mc_mean']):.2f}% | "
                    f"{100*float(r['empirical_imp_mean']):.2f}% | {float(r['diff_imp_minus_xavier_pp']):+.2f} |"
                )

        lines += [
            "",
            "### 5b. Xavier vs. Empirical Correlation Summary (`ALL_D0_D3`)",
            "| Level | Pearson `r` | Spearman `rho` | MAE (pp) | RMSE (pp) | Max |Diff| (pp) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in u5_cor:
            if r["scope"] == "ALL_D0_D3":
                lines.append(
                    f"| {r['model_level']} | {r['pearson_r']} | {r['spearman_rho']} | {r['mae_pp']} | {r['rmse_pp']} | {r['max_abs_diff_pp']} |"
                )

        lines += [
            "",
            "### 5c. Global Mask Jaccard Overlap (Cross-Seed Diff Init vs. Cross-Density Same Init, `D0` / `D0_vs_D2`)",
            "| Type | Group | Model Level | Mean Survival | Random `s/(2-s)` | Observed Jaccard | Excess (pp) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in u5_ov:
            if r["layer_name"] == "GLOBAL_ALL" and r["group"] in ("D0", "D2", "D3", "D0_vs_D2", "D0_vs_D3"):
                lines.append(
                    f"| {r['comparison_type']} | {r['group']} | {r['model_level']} | {r['mean_survival']} | "
                    f"{r['random_baseline_jaccard']} | {r['observed_jaccard_mean']} | {r['excess_over_random_pp']} |"
                )

    if u5_dead:
        lines += [
            "",
            "### 5d. Dead Channels (`D0` Mean Across 3 Seeds)",
            "| Model Level | `conv1` (64) | `conv2` (128) | `conv3` (1024) | `fc1` (512) | `fc2` (256) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ml in ("M0", "M1", "M2", "M3"):
            cells = []
            for ln in ("conv1", "conv2", "conv3", "fc1", "fc2"):
                sub = [r for r in u5_dead if r["data_level"] == "D0" and r["model_level"] == ml and r["layer_name"] == ln]
                dm = float(np.mean([float(x["dead_either"]) for x in sub]))
                lm = float(np.mean([float(x["live_channels"]) for x in sub]))
                cells.append(f"{dm:.1f} dead ({lm:.1f} live)")
            lines.append(f"| {ml} | " + " | ".join(cells) + " |")

    # Upgrade 6
    u6_lat = _read_csv_if_exists(out_root / "upgrade6_compaction_latency.csv")
    u6_csr = _read_csv_if_exists(out_root / "upgrade6_scipy_csr_fc1_latency.csv")
    u6_q = _read_csv_if_exists(out_root / "upgrade6_quantization_accuracy.csv")
    u6_st = _read_csv_if_exists(out_root / "upgrade6_storage_baselines.csv")
    if u6_st:
        lines += [
            "",
            "## Upgrade 6: Storage Baselines, Structural Compaction, CSR & Quantization",
            "",
            "### 6a. Fair Storage Comparison (`D0` Mean Across 3 Seeds, MB)",
            "| Model | Compacted Widths | Dense FP32 .pt | Dense FP16 + gzip | Dense FP16 .npz | Dense INT8 .npz | Compacted FP16+gz | Sparse FP16 .npz | Sparse INT8 .npz | Sparse FP16 vs Dense FP16+gz |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in u6_st:
            lines.append(
                f"| {r['model_level']} | `{r['compacted_widths_seed42']}` | {r['dense_fp32_pt_mb']} | "
                f"{r['dense_fp16_gzip_mb']} | {r['dense_fp16_npz_mb']} | {r['dense_int8_npz_mb']} | "
                f"{r['compacted_fp16_gzip_mb']} | {r['sparse_fp16_npz_mb']} | {r['sparse_int8_npz_mb']} | "
                f"{r['sparse_fp16_vs_m0_fp16_gzip_x']}x |"
            )

    if u6_lat:
        lines += [
            "",
            "### 6b. Compaction & Execution Backend CPU Latency (`N=121` points, ms/object)",
            "| Model | Batch | Raw PyTorch BN | Folded Dense PyTorch | Compacted PyTorch | Folded Dense NumPy | Compacted NumPy | Folded CSR fc1 NumPy | PyTorch Dyn INT8 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ml in ("M0", "M1", "M2", "M3"):
            for bs in ("1", "32"):
                bmap = {
                    r["backend"]: r["ms_per_object_mean"]
                    for r in u6_lat
                    if r["model_level"] == ml and r["batch_size"] == bs and r["n_points"] == "121"
                }
                lines.append(
                    f"| {ml} | {bs} | {bmap.get('pytorch_raw_bn','—')} | {bmap.get('pytorch_folded_dense','—')} | "
                    f"{bmap.get('pytorch_folded_compacted','—')} | {bmap.get('numpy_folded_dense','—')} | "
                    f"{bmap.get('numpy_folded_compacted','—')} | {bmap.get('numpy_folded_csr_fc1','—')} | "
                    f"{bmap.get('pytorch_compacted_dyn_int8','—')} |"
                )

    if u6_csr:
        lines += [
            "",
            "### 6c. Standalone `fc1` (512x1024) Dense NumPy vs `scipy.sparse.csr_matrix`",
            "| Model | `fc1` Active (%) | Batch | Dense `fc1` (ms/obj) | `scipy.sparse` CSR (ms/obj) | CSR Speedup (>1 faster) | Max Diff |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in u6_csr:
            lines.append(
                f"| {r['model_level']} | {r['fc1_active_pct']}% | {r['batch_size']} | "
                f"{r['dense_fc1_ms_per_obj']} | {r['scipy_csr_fc1_ms_per_obj']} | {r['speedup_csr_over_dense']}x | {r['max_abs_diff']} |"
            )

    if u6_q:
        lines += [
            "",
            "### 6d. Post-Training Quantization Accuracy on `test.txt` (Mean over 3 Seeds)",
            "| Cell | Mode | Accuracy | Macro F1 | Cyclist Recall | `r_cyc->ped` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for dl in ("D0", "D2", "D3"):
            for ml in ("M0", "M3"):
                for mode in ("fp32", "fp16", "int8_ptq_minmax", "int8_ptq_p9999", "pytorch_dyn_int8_fc"):
                    sub = [r for r in u6_q if r["data_level"] == dl and r["model_level"] == ml and r["quant_mode"] == mode]
                    if sub:
                        lines.append(
                            f"| {dl}_{ml} | {mode} | "
                            f"{float(np.mean([float(x['accuracy']) for x in sub])):.4f} | "
                            f"{float(np.mean([float(x['macro_f1']) for x in sub])):.4f} | "
                            f"{float(np.mean([float(x['recall_cyclist']) for x in sub])):.4f} | "
                            f"{float(np.mean([float(x['r_cyc_to_ped']) for x in sub])):.4f} |"
                        )

    # Upgrade 7
    u7_s = _read_csv_if_exists(out_root / "upgrade7_vru_stratified.csv")
    u7_l = _read_csv_if_exists(out_root / "upgrade7_vru_logistic_regression.csv")
    if u7_l:
        lines += [
            "",
            "## Upgrade 7: Geometric Regression & Stratification of `Ped <-> Cyc` Confusion",
            "",
            "### 7a. Multivariate Logistic Regression Odds Ratios (`M0`, Majority Across 3 Seeds)",
            "| Regime | Direction | ROC AUC | McFadden R2 | Feature | Odds Ratio [95% CI] | `p`-Value |",
            "| :--- | :--- | :---: | :---: | :--- | :---: | :---: |",
        ]
        for r in u7_l:
            if r["model_level"] == "M0" and r["feature"] != "intercept" and r["regime"] in ("D0_to_D0", "D0_to_D3", "D3_to_D0", "POOLED_SHIFT_MODEL"):
                lines.append(
                    f"| {r['regime']} | {r['confusion_direction']} | {r['roc_auc']} | {r['mcfadden_r2']} | "
                    f"`{r['feature']}` | {r['odds_ratio']} [{r['or_ci95_low']}, {r['or_ci95_high']}] | {r['p_value']} |"
                )

    if u7_s:
        lines += [
            "",
            "### 7b. Raw-Point & Distance Stratification (`M0`, Mean Across 3 Seeds)",
            "| Regime | Group | Bin | `n_ped` / `n_cyc` | `r_ped->cyc` | `r_cyc->ped` |",
            "| :--- | :--- | :--- | :---: | :---: | :---: |",
        ]
        for r in u7_s:
            if r["model_level"] == "M0" and r["regime"] in ("D0_to_D0", "D0_to_D3", "D3_to_D0") and r["stratum_group"] in ("distance_m", "raw_points"):
                lines.append(
                    f"| {r['regime']} | {r['stratum_group']} | {r['stratum_bin']} | {r['n_pedestrian']}/{r['n_cyclist']} | "
                    f"{r['r_ped_to_cyc_mean']} | {r['r_cyc_to_ped_mean']} |"
                )

    # Upgrade 8
    u8 = _read_csv_if_exists(out_root / "upgrade8_mixed_density_proxy.csv")
    if u8:
        lines += [
            "",
            "## Upgrade 8: Mixed-Density `D0` + `D2` Proxy Routing & Ensembling",
            "",
            "| Model | Policy (val tau) | `fps_D0` F1 | `fps_D1` F1 | `fps_D2` F1 | `fps_D3` F1 | `MEAN_D0_D3` F1 | `WORST_D0_D3` F1 | `beam_16` F1 | `viewpoint_occ_50` F1 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ml in ("M0", "M3"):
            for pol in ("D0_only", "D2_only", "Routed_Hard", "Ensemble_50_50", "Soft_Routed_Ensemble"):
                cmap = {r["eval_condition"]: r["macro_f1_mean"] for r in u8 if r["model_level"] == ml and r["policy"] == pol}
                tau_v = next((r["val_tuned_tau"] for r in u8 if r["model_level"] == ml and r["policy"] == pol), "—")
                if cmap:
                    lines.append(
                        f"| {ml} | {pol} (tau={tau_v}) | "
                        f"{cmap.get('fps_D0','—')} | {cmap.get('fps_D1','—')} | {cmap.get('fps_D2','—')} | {cmap.get('fps_D3','—')} | "
                        f"{cmap.get('MEAN_D0_D3','—')} | {cmap.get('WORST_D0_D3','—')} | "
                        f"{cmap.get('cond_beam_16','—')} | {cmap.get('cond_viewpoint_occ_50','—')} |"
                    )

    # Upgrade 9
    u9 = _read_csv_if_exists(out_root / "upgrade9_padding_bn_check.csv")
    if u9:
        lines += [
            "",
            "## Upgrade 9: Padding & BatchNorm Invariance Check (`n=256` Heterogeneous Objects)",
            "",
            "| Checkpoint | Mode vs `bs=1` | Max |Diff| | Mean |Diff| | P99 |Diff| | Argmax Match (%) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for r in u9:
            lines.append(
                f"| {r['checkpoint']} | {r['comparison_vs_bs1']} | {r['max_abs_diff']} | "
                f"{r['mean_abs_diff']} | {r['p99_abs_diff']} | {r['argmax_agreement_pct']}% |"
            )

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run zero-retraining reviewer upgrades (1..9).")
    parser.add_argument("--only", nargs="+", type=int, choices=list(range(1, 10)), help="Run selected upgrade numbers.")
    parser.add_argument("--all", action="store_true", help="Run all 9 upgrades (default if --only omitted).")
    parser.add_argument("--output-dir", default="outputs/tjee_upgrades_v2", help="Directory for CSVs and report.")
    parser.add_argument("--checkpoints-dir", default="checkpoints", help="Checkpoint root directory.")
    parser.add_argument("--data-dir", default="data/processed", help="Processed object .npy root.")
    parser.add_argument("--base-data-dir", default="data", help="Raw KITTI data root.")
    parser.add_argument("--results-csv", default="outputs/results.csv", help="Epoch-100 baseline results.csv.")
    parser.add_argument("--force-rebuild-cache", action="store_true", help="Rebuild prediction cache even if present.")
    args = parser.parse_args(argv)

    selected = sorted(set(args.only)) if args.only else list(range(1, 10))
    out_root = ensure_dir(args.output_dir)
    timings_path = out_root / "timings.json"
    timings: Dict[str, float] = {}
    if timings_path.is_file():
        try:
            timings = json.loads(timings_path.read_text(encoding="utf-8"))
        except Exception:
            timings = {}

    needs_cache = any(u in selected for u in (1, 2, 4, 6, 7, 8, 9))
    cache: Dict[str, Any] = {}
    if needs_cache:
        t0 = time.perf_counter()
        print("[Cache] Loading / building prediction cache...", flush=True)
        cache = load_or_build_prediction_cache(
            output_dir=out_root,
            checkpoints_dir=args.checkpoints_dir,
            data_dir=args.data_dir,
            base_data_dir=args.base_data_dir,
            force_rebuild=args.force_rebuild_cache,
        )
        timings["prediction_cache"] = time.perf_counter() - t0
        print(f"[Cache] Ready in {timings['prediction_cache']:.2f}s", flush=True)

    res4: Dict[str, Any] = {}

    if 1 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 1] Running statistical re-analysis...", flush=True)
        run_upgrade1_statistics(cache, output_dir=out_root, results_csv=args.results_csv)
        timings["upgrade_1_statistics"] = time.perf_counter() - t0
        print(f"[Upgrade 1] Done in {timings['upgrade_1_statistics']:.2f}s", flush=True)

    if 2 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 2] Auditing split leakage via KITTI mapping...", flush=True)
        run_upgrade2_split_leakage(cache, output_dir=out_root, base_data_dir=args.base_data_dir)
        timings["upgrade_2_split_leakage"] = time.perf_counter() - t0
        print(f"[Upgrade 2] Done in {timings['upgrade_2_split_leakage']:.2f}s", flush=True)

    if 3 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 3] Auditing <16-point dropped objects across all 7,481 KITTI scenes...", flush=True)
        run_upgrade3_filter_audit(output_dir=out_root, base_data_dir=args.base_data_dir)
        timings["upgrade_3_filter_audit"] = time.perf_counter() - t0
        print(f"[Upgrade 3] Done in {timings['upgrade_3_filter_audit']:.2f}s", flush=True)

    if 4 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 4] Evaluating realistic LiDAR beam, viewpoint & yaw perturbations...", flush=True)
        res4 = run_upgrade4_realistic_perturbations(
            cache,
            output_dir=out_root,
            checkpoints_dir=args.checkpoints_dir,
            base_data_dir=args.base_data_dir,
        )
        timings["upgrade_4_realistic_perturbations"] = time.perf_counter() - t0
        print(f"[Upgrade 4] Done in {timings['upgrade_4_realistic_perturbations']:.2f}s", flush=True)

    if 5 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 5] Auditing Xavier initialization scale vs IMP & mask overlap...", flush=True)
        run_upgrade5_layer_survival_audit(output_dir=out_root, checkpoints_dir=args.checkpoints_dir)
        timings["upgrade_5_layer_survival"] = time.perf_counter() - t0
        print(f"[Upgrade 5] Done in {timings['upgrade_5_layer_survival']:.2f}s", flush=True)

    if 6 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 6] Running compaction, scipy CSR fc1, PTQ INT8/FP16 & storage baselines...", flush=True)
        run_upgrade6_runtime_and_quantization(cache, output_dir=out_root, checkpoints_dir=args.checkpoints_dir)
        timings["upgrade_6_runtime_quantization"] = time.perf_counter() - t0
        print(f"[Upgrade 6] Done in {timings['upgrade_6_runtime_quantization']:.2f}s", flush=True)

    if 7 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 7] Running VRU confusion logistic regression & stratification...", flush=True)
        run_upgrade7_vru_confusion(cache, output_dir=out_root)
        timings["upgrade_7_vru_confusion"] = time.perf_counter() - t0
        print(f"[Upgrade 7] Done in {timings['upgrade_7_vru_confusion']:.2f}s", flush=True)

    if 8 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 8] Evaluating mixed-density D0+D2 routing & ensembling proxy...", flush=True)
        run_upgrade8_mixed_density_proxy(
            cache,
            output_dir=out_root,
            checkpoints_dir=args.checkpoints_dir,
            perturb_conditions=res4.get("conditions"),
        )
        timings["upgrade_8_mixed_density_proxy"] = time.perf_counter() - t0
        print(f"[Upgrade 8] Done in {timings['upgrade_8_mixed_density_proxy']:.2f}s", flush=True)

    if 9 in selected:
        t0 = time.perf_counter()
        print("[Upgrade 9] Verifying padding and BatchNorm composition invariance...", flush=True)
        run_upgrade9_padding_bn_check(cache, output_dir=out_root, checkpoints_dir=args.checkpoints_dir)
        timings["upgrade_9_padding_bn_check"] = time.perf_counter() - t0
        print(f"[Upgrade 9] Done in {timings['upgrade_9_padding_bn_check']:.2f}s", flush=True)

    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    report_md = build_consolidated_report(out_root, timings)
    report_path = out_root / "reviewer_upgrades_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[Complete] Consolidated report written to {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
