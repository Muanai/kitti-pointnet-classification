"""
Orchestrator for the v3 Empirical Audit Suite (High Priority Items 1-7 & Smaller Fixes).

Runs:
  1. `audit_v3_timing.py` in isolated subprocesses with thread env vars pinned BEFORE
     importing NumPy/Torch (`threads=1`, `threads=6`, and `threads=default` diagnostic).
  2. `audit_v3_stats.py` (Fair storage comparators, split leakage gap bins & disjoint
     class breakdown, hierarchical trajectory LMM + paired checkpoint audit + early-stopping
     & val Car-NLL check, Table 3 consistency, within-seed W0 mask overlap, off-diagonal
     cross-density mixed-model CIs).
  3. `audit_v3_lidar.py` (Physical 64-ring Velodyne HDL-64E decimation across all phases +
     unconditional primary metrics + true +20 deg systematic yaw + raw vs. filtered ratios).
  4. Summarizes all verified results into `outputs/tjee_upgrades_v3/audit_v3_summary.md`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.reviewer_upgrades.audit_v3_lidar import run_all_v3_lidar  # noqa: E402
from src.evaluation.reviewer_upgrades.audit_v3_stats import run_all_v3_stats  # noqa: E402
from src.evaluation.reviewer_upgrades.common import ensure_dir  # noqa: E402


def _run_timing_subprocess(threads_arg: str, out_dir: Path) -> None:
    env = os.environ.copy()
    if threads_arg != "default":
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[var] = threads_arg
    else:
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env.pop(var, None)

    cmd = [
        sys.executable,
        "-m",
        "src.evaluation.reviewer_upgrades.audit_v3_timing",
        "--threads",
        threads_arg,
        "--out",
        str(out_dir),
    ]
    print(f"[v3 Orchestrator] Launching timing subprocess: threads={threads_arg}", flush=True)
    res = subprocess.run(cmd, env=env, cwd=str(_REPO_ROOT), check=True)
    if res.returncode != 0:
        raise RuntimeError(f"Timing subprocess failed for threads={threads_arg}")


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_summary_md(out_dir: Path, timings_s: Dict[str, float]) -> Path:
    lines: List[str] = []
    lines.append("# v3 Empirical Re-Analysis Summary (Pre-Writing Gate)\n")
    lines.append(f"Generated under `{out_dir.as_posix()}`. Runtime: " + ", ".join(f"{k}={v:.1f}s" for k, v in timings_s.items()) + ".\n")

    # 1. Subnormals & Timing
    lines.append("## 1. High Priority #1 — Table 5 Timing, Subnormals & Cache Audit\n")
    sub_rows = _read_csv(out_dir / "v3_timing_subnormals_check.csv")
    tot_sub = sum(int(r["n_subnormal_f32"]) for r in sub_rows)
    lines.append(f"- **Float32 subnormals across all D0 M0..M3 layers**: `{tot_sub}` total subnormals.\n")
    for r in sub_rows:
        if int(r["n_subnormal_f32"]) > 0 or r["layer_name"] == "fc1":
            lines.append(f"  - `{r['model_level']} {r['layer_name']}`: active={r['active_pct']}%, subnormals={r['n_subnormal_f32']}, min|w|={r['min_nonzero_abs']}")
    lines.append("")

    for thr_tag in ("threads1", "threads6", "threadsdefault"):
        fc1_p = out_dir / f"v3_timing_fc1_{thr_tag}.csv"
        if not fc1_p.is_file():
            continue
        fc1_rows = _read_csv(fc1_p)
        lines.append(f"### Isolated `fc1` ({thr_tag}) — bs=32 & bs=256")
        lines.append("| Variant | M | bs | Dense Med (IQR) ms | CSR Med (IQR) ms | CSR vs Dense |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in fc1_rows:
            if r["batch_size"] in ("1", "32", "256"):
                lines.append(
                    f"| {r['weight_variant']} | {r['model_level']} | {r['batch_size']} | "
                    f"{float(r['dense_median_ms']):.5f} ({float(r['dense_iqr_ms']):.5f}) | "
                    f"{float(r['csr_median_ms']):.5f} ({float(r['csr_iqr_ms']):.5f}) | {r['speedup_csr_over_dense_med']}x |"
                )
        lines.append("")

        full_p = out_dir / f"v3_timing_full_{thr_tag}.csv"
        if full_p.is_file():
            full_rows = _read_csv(full_p)
            lines.append(f"### Full Pipeline ({thr_tag}) — N=235 & N=35")
            lines.append("| M | N | bs | Backend | Median (IQR) ms | Mean ± SD ms | Med obj/s |")
            lines.append("|---|---:|---:|---|---:|---:|---:|")
            for r in full_rows:
                lines.append(
                    f"| {r['model_level']} | {r['n_points']} | {r['batch_size']} | {r['backend']} | "
                    f"{float(r['median_ms']):.4f} ({float(r['iqr_ms']):.4f}) | "
                    f"{float(r['mean_ms']):.4f} ± {float(r['std_ms']):.4f} | {r['throughput_med_obj_s']} |"
                )
            lines.append("")

        cache_p = out_dir / f"v3_timing_cache_scaling_{thr_tag}.csv"
        if cache_p.is_file() and thr_tag in ("threads1", "threads6"):
            c_rows = _read_csv(cache_p)
            lines.append(f"### Cache Scaling ({thr_tag}, D0 M0, bs=1 vs bs=32)")
            lines.append("| Backend | Stage | bs | N | Act MB | Med ms/obj | us/point |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for r in c_rows:
                lines.append(
                    f"| {r['backend']} | {r['stage']} | {r['batch_size']} | {r['n_points']} | "
                    f"{r['activation_tensor_mb']} | {r['median_ms_per_obj']} | {r['us_per_point_median']} |"
                )
            lines.append("")

    # 2. Storage Comparators
    lines.append("## 2. High Priority #2 — Fair Storage Comparators\n")
    st_rows = _read_csv(out_dir / "v3_storage_comparators.csv")
    lines.append("| M | Active | Dense FP16+gz (MB) | Dense INT8 .npz (MB) | Sparse FP16 unfolded/folded (MB) | Sparse INT8 (MB) | Sp16 vs M0 FP32 | Sp16 vs M0 FP16 | Sp16 vs same-M FP16+gz | Sp8 vs same-M FP16+gz |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in st_rows:
        lines.append(
            f"| {r['model_level']} | {r['remaining_ratio']} | {r['dense_fp16_gzip_mb_all12']} | "
            f"{r['dense_int8_npz_mb_all12']} | {r['sparse_fp16_unfolded_npz_mb_all12']} / {r['sparse_fp16_npz_mb_all12']} | "
            f"{r['sparse_int8_npz_mb_all12']} | {r['sp16_unfolded_vs_m0_fp32_x']}x | {r['sp16_unfolded_vs_m0_fp16_x']}x | "
            f"{r['sp16_unfolded_vs_sameM_fp16_gzip_x']}x / {r['sp16_folded_vs_sameM_fp16_gzip_x']}x | {r['sp8_vs_sameM_fp16_gzip_x']}x |"
        )
    lines.append("")

    # 3. Split Leakage
    lines.append("## 3. High Priority #3 — Split Leakage Gap Bins & Drive-Disjoint Details\n")
    lb_rows = _read_csv(out_dir / "v3_leakage_gap_bins.csv")
    lines.append("### Primary 4-Bin (`<=2`, `3-10`, `>10`, `disjoint`) — Focal Cells")
    lines.append("| Bin | Cell | Scenes / Obj | Car/Ped/Cyc | Acc (95% Boot CI) | Macro F1 (95% Boot CI) |")
    lines.append("|---|---|---:|---|---:|---:|")
    for r in lb_rows:
        if r["scheme"] == "primary_4bin" and r["cell"] in ("D0_M0", "D0_M3", "D2_M0", "D3_M0", "D3_M3"):
            lines.append(
                f"| {r['gap_bin']} | {r['cell']} | {r['n_scenes']} / {r['n_objects']} | "
                f"{r['n_car']}/{r['n_pedestrian']}/{r['n_cyclist']} | "
                f"{r['accuracy_mean']} [{r['accuracy_ci95_low']}, {r['accuracy_ci95_high']}] | "
                f"{r['macro_f1_mean']} [{r['macro_f1_ci95_low']}, {r['macro_f1_ci95_high']}] |"
            )
    lines.append("\n### Drive-Disjoint (`n=22` objects across 6 drives / 10 scenes)")
    ld_rows = _read_csv(out_dir / "v3_leakage_disjoint_details.csv")
    lines.append("| Cell | Obj (Car/Ped/Cyc) | Total Errs (by seed) | Mean Acc | Car OK (by seed) | Ped OK (by seed) | Cyc OK (by seed) |")
    lines.append("|---|---|---|---:|---|---|---|")
    for r in ld_rows:
        lines.append(
            f"| {r['cell']} | {r['n_objects']} ({r['n_car']}/{r['n_pedestrian']}/{r['n_cyclist']}) | "
            f"{r['total_errors_by_seed']} | {r['accuracy_mean']} | "
            f"{r['car_correct_by_seed']} | {r['ped_correct_by_seed']} | {r['cyc_correct_by_seed']} |"
        )
    lines.append("")

    # 4. Hierarchical LMM + Paired + Stop Epoch
    lines.append("## 4. High Priority #4 — Hierarchical Trajectory LMM, Paired Protocol & Stopping Audit\n")
    lmm_rows = _read_csv(out_dir / "v3_hierarchical_lmm.csv")
    lines.append("| Dataset | Metric | Term | sigma_seed | sigma_traj | sigma_resid | Singular | ML LRT p | Split-Plot F (df1,df2) | F p |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
    for r in lmm_rows:
        if r["metric"] == "macro_f1":
            lines.append(
                f"| {r['dataset']} | {r['metric']} | {r['term']} | {r['sigma_seed']} | {r['sigma_traj']} | "
                f"{r['sigma_resid']} | {r['is_singular']} (s={r['seed_at_boundary']},t={r['traj_at_boundary']}) | "
                f"{r['ml_lrt_p']} | {r['F_val']} ({r['df_num']},{r['df_den']}) | {r['F_p']} |"
            )
    lines.append("")

    pr_rows = _read_csv(out_dir / "v3_checkpoint_paired_diff.csv")
    lines.append("### Paired Protocol Differences (`Val-selected - Final-epoch`)")
    lines.append("| Scope | Group | Best F1 | Ep100 F1 | Diff (95% CI) | dz | paired p | wilcoxon p |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in pr_rows:
        if r["scope"] != "cell" or r["group"] in ("D0_M0", "D1_M2", "D3_M0", "D3_M3"):
            lines.append(
                f"| {r['scope']} | {r['group']} | {r['best_macro_f1_mean']} | {r['ep100_macro_f1_mean']} | "
                f"{r['diff_macro_f1_mean']} [{r['diff_macro_f1_ci95_low']}, {r['diff_macro_f1_ci95_high']}] | "
                f"{r['cohens_dz']} | {r['paired_t_p']} | {r['wilcoxon_p']} |"
            )
    lines.append("")

    st_ep_rows = _read_csv(out_dir / "v3_stopping_epoch_val_nll.csv")
    lines.append("### Early Stopping Epoch & Validation Loss Breakdown (`val.txt` 2,468 obj: 76.62% Car)")
    by_dm = defaultdict(list)
    for r in st_ep_rows:
        by_dm[(r["data_level"], r["model_level"])].append(r)
    lines.append("| Cell | Stop Epochs (by seed) | Val Unwtd NLL | Car NLL | Ped NLL | Cyc NLL | Car Share of Total NLL % | Test Best-Ep100 dF1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for (dl, ml), grp in by_dm.items():
        eps = "/".join(x["in_round_stop_epoch"] for x in grp)
        lines.append(
            f"| {dl}_{ml} | {eps} | {np.mean([float(x['val_unweighted_nll']) for x in grp]):.4f} | "
            f"{np.mean([float(x['val_nll_car_mean']) for x in grp]):.4f} | "
            f"{np.mean([float(x['val_nll_ped_mean']) for x in grp]):.4f} | "
            f"{np.mean([float(x['val_nll_cyc_mean']) for x in grp]):.4f} | "
            f"{np.mean([float(x['val_car_share_of_total_nll_pct']) for x in grp]):.2f}% | "
            f"{np.mean([float(x['test_best_minus_ep100_f1']) for x in grp]):+.4f} |"
        )
    lines.append("")

    # 5. Table 3 Consistency
    lines.append("## 5. High Priority #5 — Table 3 Consistency (Simultaneous Boot CIs + VRU McNemar + R_Car)\n")
    t3_rows = _read_csv(out_dir / "v3_table3_consistency.csv")
    lines.append("| Cell | Macro F1 | R_Car | 95% Boot dF1 CI | 99.67% Bonf dF1 CI | Boot Holm p | All McNemar p_Holm | VRU McNemar p_Holm |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in t3_rows:
        lines.append(
            f"| {r['cell']} | {r['macro_f1_mean']}±{r['macro_f1_sd']} | {r['recall_car_mean']} | "
            f"[{r['diff_f1_ci95_low']}, {r['diff_f1_ci95_high']}] | "
            f"[{r['diff_f1_ci9967_low']}, {r['diff_f1_ci9967_high']}] | "
            f"{r['p_boot_f1_holm']} | {r['all_mcnemar_p_holm']} | {r['vru_mcnemar_p_holm']} |"
        )
    lines.append("")

    # 6. Within-seed W0 Layer Survival Audit
    lines.append("## 6. High Priority #6 — Within-Seed W0 & Cross-D Mask Overlap\n")
    w0_chk = _read_csv(out_dir / "v3_w0_identity_check.csv")
    for r in w0_chk:
        lines.append(f"- `{r['check']}`: max|diff| = `{r['max_abs_diff']}`")
    lines.append("")
    w0_sum = _read_csv(out_dir / "v3_layer_survival_w0_summary.csv")
    lines.append("| Comparison | M | Layer | Surv1 | Exp Rand J | Obs Jacc Mean±SD | Excess (pp) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for r in w0_sum:
        if r["layer_name"] in ("GLOBAL_ALL", "fc1", "conv3", "conv1"):
            lines.append(
                f"| {r['comparison_type']} | {r['model_level']} | {r['layer_name']} | "
                f"{r['surv1_mean']} | {r['random_expected_jaccard']} | {r['observed_jaccard_mean']}±{r['observed_jaccard_sd']} | {r['excess_over_random_pp_mean']} |"
            )
    lines.append("")

    # 7. Cross-Density Off-Diagonal
    lines.append("## 7. High Priority #7 — Cross-Density Off-Diagonal Transfer Mixed-Model CIs\n")
    cd_rows = _read_csv(out_dir / "v3_cross_density_offdiag_ci.csv")
    lines.append("| Type | Label | Full Incl Diag | Off-Diag Only | LMM EMMean / Diff (95% CI, df=6) | p | Holm p |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in cd_rows:
        lines.append(
            f"| {r['type']} | {r['label']} | {r['full_incl_diag_n48_mean']} | {r['offdiag_only_n36_mean']} | "
            f"{r['lmm_testD_adjusted_emmean']} [{r['lmm_ci95_df6_low']}, {r['lmm_ci95_df6_high']}] | "
            f"{r['wald_z_p']} | {r['holm_p']} |"
        )
    lines.append("")

    # 8. Physical LiDAR & Raw Ratios
    lines.append("## 8. Smaller Fixes — Raw Dataset Ratios, Physical HDL-64E Ring Decimation & True +20 deg Yaw\n")
    rat_rows = _read_csv(out_dir / "v3_raw_vs_filtered_ratios.csv")
    for r in rat_rows:
        lines.append(
            f"- `{r['scope']}`: total={r['total']} (Car={r['car']}, Ped={r['pedestrian']}, Cyc={r['cyclist']}), "
            f"Car:Cyc={r['car_to_cyclist_ratio']}:1, <1024={r['lt_1024_pct']}% ({r['lt_1024_count']}/{r['total']})"
        )
    lines.append("")
    cal_rows = _read_csv(out_dir / "v3_hdl64e_ring_calibration.csv")
    up_steps = [float(r["step_from_prev_ring_deg"]) for r in cal_rows if 1 <= int(r["ring_id"]) < 32]
    lo_steps = [float(r["step_from_prev_ring_deg"]) for r in cal_rows if int(r["ring_id"]) >= 32]
    lines.append(
        f"- **HDL-64E Ring Check**: `{cal_rows[0]['n_scenes_exact64']}/{cal_rows[0]['n_total_test_scenes']}` test scans recovered exact 64 rings; "
        f"elev span `[{cal_rows[0]['median_elev_deg']}, {cal_rows[-1]['median_elev_deg']}]` deg; "
        f"mean step Upper-32 = `{np.mean(up_steps):.3f}` deg vs Lower-32 = `{np.mean(lo_steps):.3f}` deg.\n"
    )

    bd_rows = _read_csv(out_dir / "v3_beam_decimation_summary.csv")
    lines.append("| Train D | Family | Empty (All-phase / P0) | Uncond Macro F1 (SD) | Uncond F1 P0 | Cond Macro F1 | Uncond R_Ped | Uncond R_Cyc | Uncond R_C->P |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in bd_rows:
        lines.append(
            f"| {r['train_data_level']} | {r['family']} | {r['empty_clouds_allphase_mean']} / {r['empty_clouds_phase0']} | "
            f"{r['uncond_macro_f1_mean']} ({r['uncond_macro_f1_sd']}) | {r['uncond_macro_f1_phase0_mean']} | "
            f"{r['cond_macro_f1_mean']} | {r['uncond_recall_ped_mean']} | {r['uncond_recall_cyc_mean']} | {r['uncond_r_cyc_to_ped_mean']} |"
        )
    lines.append("")

    md_path = out_dir / "audit_v3_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute full v3 empirical audit suite")
    parser.add_argument("--out", type=str, default="outputs/tjee_upgrades_v3")
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["all", "timing1", "timing6", "timingdefault", "stats", "lidar", "summary", "stats_lidar_summary"],
    )
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--skip-lidar", action="store_true")
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    timings_path = out_dir / "timings_v3.json"
    timings: Dict[str, float] = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.is_file() else {}

    step = args.step
    if step in ("all", "timing1") and not args.skip_timing:
        t0 = time.perf_counter()
        _run_timing_subprocess("1", out_dir)
        timings["timing_threads1"] = time.perf_counter() - t0

    if step in ("all", "timing6") and not args.skip_timing:
        t0 = time.perf_counter()
        _run_timing_subprocess("6", out_dir)
        timings["timing_threads6"] = time.perf_counter() - t0

    if step in ("all", "timingdefault") and not args.skip_timing:
        t0 = time.perf_counter()
        _run_timing_subprocess("default", out_dir)
        timings["timing_threadsdefault"] = time.perf_counter() - t0

    if step in ("all", "stats", "stats_lidar_summary"):
        t0 = time.perf_counter()
        run_all_v3_stats(output_dir=out_dir)
        timings["stats_suite"] = time.perf_counter() - t0

    if step in ("all", "lidar", "stats_lidar_summary") and not args.skip_lidar:
        t0 = time.perf_counter()
        run_all_v3_lidar(output_dir=out_dir)
        timings["lidar_suite"] = time.perf_counter() - t0

    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    if step in ("all", "summary", "stats_lidar_summary"):
        md_path = _write_summary_md(out_dir, timings)
        print(f"[v3 Orchestrator] Complete! Summary saved to: {md_path}", flush=True)
    else:
        print(f"[v3 Orchestrator] Step '{step}' complete. Updated {timings_path}", flush=True)


if __name__ == "__main__":
    main()
