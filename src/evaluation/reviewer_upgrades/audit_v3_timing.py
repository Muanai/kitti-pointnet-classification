"""
v3 Re-Analysis Module 1: Pinned CPU Timing, Subnormal Audit, and Cache-Scaling Analysis.

Addresses High Priority Item 1:
  - Inspects M0..M3 folded weights for IEEE-754 float32 subnormals.
  - Re-benchmarks isolated `fc1` (512 x 1024) using actual M0..M3 weights AND the exact
    same M0 weight matrix with zeros inserted at the pruned coordinates, with pinned
    CPU threads (`1`, `6`, or `default`) and generous warmups.
  - Benchmarks full forward pipelines at BOTH `N = 235` (D0 mean) and `N = 35` (D3 mean),
    `bs = 1` and `bs = 32`, reporting median and IQR (plus mean and SD) everywhere.
  - Profiles per-layer scaling across `N in {35, 62, 119, 235}` and intermediate tensor
    memory vs. CPU L1/L2/L3 cache hierarchy to test the cache-spilling explanation for
    why batched `N = 235 -> 35` throughput gain (> 7x) exceeds `235 / 35 = 6.71x`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def _configure_thread_env(threads_arg: str) -> Optional[int]:
    """Configure BLAS/OpenMP environment variables BEFORE importing NumPy/Torch."""
    if threads_arg == "default":
        return None
    n_thr = int(threads_arg)
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(n_thr)
    return n_thr


def _benchmark_stats_ms(
    fn,
    batch_size: int,
    warmup: int,
    repeats: int,
) -> Dict[str, float]:
    """Benchmark `fn()` with warmups and return per-object median, IQR, q25, q75, mean, std."""
    import numpy as np

    for _ in range(warmup):
        fn()
    times_ms: List[float] = []
    inv_bs = 1.0 / float(batch_size)
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        dt_ms = (time.perf_counter_ns() - t0) * 1e-6 * inv_bs
        times_ms.append(dt_ms)

    arr = np.asarray(times_ms, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_ms": float(med),
        "iqr_ms": float(q75 - q25),
        "q25_ms": float(q25),
        "q75_ms": float(q75),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def inspect_subnormals(
    checkpoints_dir: Union[str, Path] = "checkpoints",
    data_level: str = "D0",
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Audit folded weight tensors across M0..M3 for exact zeros and float32 subnormals."""
    import numpy as np
    from src.deployment.loading import load_pointnet_checkpoint
    from src.evaluation.reviewer_upgrades.runtime_quantization import extract_bn_folded_params
    from src.evaluation.zero_training_upgrades import (
        MODEL_LEVEL_ORDER,
        PRUNABLE_LAYER_NAMES,
        get_checkpoint_path,
    )

    f32_tiny = float(np.finfo(np.float32).tiny)  # ~1.175494e-38
    rows: List[Dict[str, Any]] = []
    for m_lvl in MODEL_LEVEL_ORDER:
        ckpt = get_checkpoint_path(checkpoints_dir, data_level, m_lvl, seed)
        model = load_pointnet_checkpoint(ckpt)
        weights, _ = extract_bn_folded_params(model)
        for ln, w in zip(PRUNABLE_LAYER_NAMES, weights):
            abs_w = np.abs(w)
            nz_mask = abs_w > 0.0
            sub_mask = nz_mask & (abs_w < f32_tiny)
            rows.append({
                "model_level": m_lvl,
                "layer_name": ln,
                "shape": f"{w.shape[0]}x{w.shape[1]}",
                "n_total": int(w.size),
                "n_zero": int(w.size - np.count_nonzero(nz_mask)),
                "n_nonzero": int(np.count_nonzero(nz_mask)),
                "active_pct": round(100.0 * float(np.mean(nz_mask)), 3),
                "n_subnormal_f32": int(np.count_nonzero(sub_mask)),
                "min_nonzero_abs": float(f"{float(np.min(abs_w[nz_mask])):.4e}") if np.any(nz_mask) else 0.0,
                "max_abs": float(f"{float(np.max(abs_w)):.4e}"),
                "c_contiguous": bool(w.flags["C_CONTIGUOUS"]),
            })
    return rows


def query_cpu_cache_info() -> Dict[str, Any]:
    """Query CPU processor name, cores, and L1/L2/L3 cache sizes cleanly."""
    import numpy as np
    import torch

    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "os_cpu_count": os.cpu_count(),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "omp_env": os.environ.get("OMP_NUM_THREADS", "unset"),
        "mkl_env": os.environ.get("MKL_NUM_THREADS", "unset"),
        "openblas_env": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
    }
    if platform.system() == "Windows":
        try:
            ps_cmd = (
                "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,L2CacheSize,L3CacheSize | ConvertTo-Json; "
                "Get-CimInstance Win32_CacheMemory | Select-Object Purpose,Level,InstalledSize | ConvertTo-Json"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            info["windows_cim_raw"] = res.stdout.strip()
        except Exception as exc:
            info["windows_cim_error"] = str(exc)
    return info


def run_timing_suite(
    threads_arg: str = "1",
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v3",
    checkpoints_dir: Union[str, Path] = "checkpoints",
) -> Dict[str, Any]:
    """Execute pinned timing + cache analysis suite and save CSVs + metadata."""
    n_thr = _configure_thread_env(threads_arg)

    import numpy as np
    import torch
    from scipy import sparse

    if n_thr is not None:
        torch.set_num_threads(n_thr)

    from src.deployment.loading import load_pointnet_checkpoint
    from src.evaluation.reviewer_upgrades.common import ensure_dir, write_csv_rows
    from src.evaluation.reviewer_upgrades.runtime_quantization import (
        CompactedPointNetPyTorch,
        NumpyFoldedPipeline,
        compact_bn_folded_params,
        extract_bn_folded_params,
    )
    from src.evaluation.zero_training_upgrades import (
        MODEL_LEVELS,
        MODEL_LEVEL_ORDER,
        get_checkpoint_path,
    )

    out_root = ensure_dir(output_dir)
    tag = f"threads{threads_arg}"
    actual_torch_thr = int(torch.get_num_threads())

    # 1. Subnormal inspection (only needed once, always fast)
    subnormal_rows = inspect_subnormals(checkpoints_dir=checkpoints_dir)
    write_csv_rows(out_root / "v3_timing_subnormals_check.csv", subnormal_rows)

    # Load D0 M0..M3 (seed=42) folded params
    folded_by_m: Dict[str, Tuple[Any, List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]] = {}
    for m_lvl in MODEL_LEVEL_ORDER:
        ckpt = get_checkpoint_path(checkpoints_dir, "D0", m_lvl, 42)
        model = load_pointnet_checkpoint(ckpt)
        weights, biases = extract_bn_folded_params(model)
        w_comp, b_comp, widths = compact_bn_folded_params(weights, biases)
        folded_by_m[m_lvl] = (model, weights, biases, w_comp, b_comp, widths)

    # 2. Isolated fc1 (512 x 1024) micro-benchmark:
    #    actual M0..M3 vs. identical M0 array with pruning mask zeros inserted
    w4_base, b4_base = folded_by_m["M0"][1][3], folded_by_m["M0"][2][3]
    fc1_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)

    for m_lvl in MODEL_LEVEL_ORDER:
        _, weights, biases, _, _, _ = folded_by_m[m_lvl]
        w4_act, b4_act = weights[3], biases[3]
        mask_m = (w4_act != 0.0)
        # Same M0 base weights with exact 0.0 inserted at pruned coordinates
        w4_m0_masked = np.ascontiguousarray(np.where(mask_m, w4_base, 0.0), dtype=np.float32)

        w4_act_T = np.ascontiguousarray(w4_act.T, dtype=np.float32)
        w4_m0m_T = np.ascontiguousarray(w4_m0_masked.T, dtype=np.float32)

        w4_act_csr = sparse.csr_matrix(w4_act)
        w4_act_csr_T = w4_act_csr.T.tocsr()
        w4_m0m_csr = sparse.csr_matrix(w4_m0_masked)
        w4_m0m_csr_T = w4_m0m_csr.T.tocsr()

        fc1_nnz = int(w4_act_csr.nnz)
        fc1_active_pct = round(100.0 * fc1_nnz / float(w4_act.size), 2)

        for bs, warmup, repeats in [(1, 150, 400), (32, 60, 200), (256, 40, 100)]:
            inp = np.maximum(0.0, rng.standard_normal((bs, 1024)).astype(np.float32))
            ref_act = inp @ w4_act_T + b4_act
            csr_act_out = (w4_act_csr @ inp[0]).reshape(1, -1) + b4_act if bs == 1 else (inp @ w4_act_csr_T) + b4_act
            diff_act = float(np.max(np.abs(ref_act - csr_act_out)))

            fn_dense_act = lambda: inp @ w4_act_T + b4_act
            fn_dense_m0m = lambda: inp @ w4_m0m_T + b4_base
            fn_csr_act = (
                (lambda: (w4_act_csr @ inp[0]).reshape(1, -1) + b4_act)
                if bs == 1
                else (lambda: (inp @ w4_act_csr_T) + b4_act)
            )
            fn_csr_m0m = (
                (lambda: (w4_m0m_csr @ inp[0]).reshape(1, -1) + b4_base)
                if bs == 1
                else (lambda: (inp @ w4_m0m_csr_T) + b4_base)
            )

            st_da = _benchmark_stats_ms(fn_dense_act, bs, warmup, repeats)
            st_dm = _benchmark_stats_ms(fn_dense_m0m, bs, warmup, repeats)
            st_ca = _benchmark_stats_ms(fn_csr_act, bs, warmup, repeats)
            st_cm = _benchmark_stats_ms(fn_csr_m0m, bs, warmup, repeats)

            for variant, d_st, c_st, diff_val in [
                ("actual_weights", st_da, st_ca, diff_act),
                ("m0_same_array_masked", st_dm, st_cm, float(np.max(np.abs((inp @ w4_m0m_T + b4_base) - ((w4_m0m_csr @ inp[0]).reshape(1, -1) + b4_base if bs == 1 else (inp @ w4_m0m_csr_T) + b4_base))))),
            ]:
                fc1_rows.append({
                    "threads_setting": threads_arg,
                    "torch_num_threads": actual_torch_thr,
                    "weight_variant": variant,
                    "model_level": m_lvl,
                    "remaining_ratio": MODEL_LEVELS[m_lvl]["remaining_ratio"],
                    "fc1_nnz": fc1_nnz,
                    "fc1_active_pct": fc1_active_pct,
                    "batch_size": bs,
                    "warmup": warmup,
                    "repeats": repeats,
                    "dense_median_ms": round(d_st["median_ms"], 6),
                    "dense_iqr_ms": round(d_st["iqr_ms"], 6),
                    "dense_mean_ms": round(d_st["mean_ms"], 6),
                    "dense_std_ms": round(d_st["std_ms"], 6),
                    "csr_median_ms": round(c_st["median_ms"], 6),
                    "csr_iqr_ms": round(c_st["iqr_ms"], 6),
                    "csr_mean_ms": round(c_st["mean_ms"], 6),
                    "csr_std_ms": round(c_st["std_ms"], 6),
                    "speedup_csr_over_dense_med": round(d_st["median_ms"] / c_st["median_ms"], 3) if c_st["median_ms"] > 0 else 0.0,
                    "max_abs_diff": float(f"{diff_val:.3e}"),
                })

    write_csv_rows(out_root / f"v3_timing_fc1_{tag}.csv", fc1_rows)

    # 3. Full-pipeline timing across M0..M3 at EXACT N=235 (D0 mean) and N=35 (D3 mean), bs=1 and bs=32
    full_rows: List[Dict[str, Any]] = []
    for m_lvl in MODEL_LEVEL_ORDER:
        model, weights, biases, w_comp, b_comp, widths = folded_by_m[m_lvl]
        pt_folded_dense = CompactedPointNetPyTorch(weights, biases)
        pt_folded_comp = CompactedPointNetPyTorch(w_comp, b_comp)
        np_dense = NumpyFoldedPipeline(weights, biases, use_csr_fc1=False)
        np_comp = NumpyFoldedPipeline(w_comp, b_comp, use_csr_fc1=False)
        np_csr = NumpyFoldedPipeline(weights, biases, use_csr_fc1=True)

        for bs, warmup, repeats in [(1, 40, 120), (32, 15, 40)]:
            for n_pts in [235, 35]:
                xt = torch.randn((bs, 3, n_pts), dtype=torch.float32)
                mt = torch.ones((bs, n_pts), dtype=torch.bool)
                xnp = np.ascontiguousarray(xt.permute(0, 2, 1).numpy(), dtype=np.float32)

                backends = [
                    ("pytorch_raw_bn", lambda: model(xt, mask=mt)),
                    ("pytorch_folded_dense", lambda: pt_folded_dense(xt, mask=mt)),
                    ("pytorch_folded_compacted", lambda: pt_folded_comp(xt, mask=mt)),
                    ("numpy_folded_dense", lambda: np_dense.forward_batch(xnp)),
                    ("numpy_folded_compacted", lambda: np_comp.forward_batch(xnp)),
                    ("numpy_folded_csr_fc1", lambda: np_csr.forward_batch(xnp)),
                ]
                with torch.no_grad():
                    for bname, fn in backends:
                        st = _benchmark_stats_ms(fn, bs, warmup, repeats)
                        full_rows.append({
                            "threads_setting": threads_arg,
                            "torch_num_threads": actual_torch_thr,
                            "model_level": m_lvl,
                            "remaining_ratio": MODEL_LEVELS[m_lvl]["remaining_ratio"],
                            "compacted_widths": "-".join(str(w) for w in widths),
                            "backend": bname,
                            "batch_size": bs,
                            "n_points": n_pts,
                            "warmup": warmup,
                            "repeats": repeats,
                            "median_ms": round(st["median_ms"], 5),
                            "iqr_ms": round(st["iqr_ms"], 5),
                            "q25_ms": round(st["q25_ms"], 5),
                            "q75_ms": round(st["q75_ms"], 5),
                            "mean_ms": round(st["mean_ms"], 5),
                            "std_ms": round(st["std_ms"], 5),
                            "throughput_med_obj_s": round(1000.0 / st["median_ms"], 1) if st["median_ms"] > 0 else 0.0,
                        })
        print(f"[v3 Timing threads={threads_arg}] full_pipeline {m_lvl} done", flush=True)

    write_csv_rows(out_root / f"v3_timing_full_{tag}.csv", full_rows)

    # 4. Per-layer scaling & cache-footprint diagnostic on D0_M0 across N in {35, 62, 119, 235}
    model0, w0, b0, _, _, _ = folded_by_m["M0"]
    pt0_dense = CompactedPointNetPyTorch(w0, b0)
    np0_dense = NumpyFoldedPipeline(w0, b0, use_csr_fc1=False)
    cache_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for bs, warmup, repeats in [(1, 40, 120), (32, 15, 40)]:
            for n_pts in [35, 62, 119, 235]:
                xt = torch.randn((bs, 3, n_pts), dtype=torch.float32)
                mt = torch.ones((bs, n_pts), dtype=torch.bool)
                xnp = np.ascontiguousarray(xt.permute(0, 2, 1).numpy(), dtype=np.float32)

                # Precomputed stage inputs for exact stage isolation
                pt_h1 = torch.relu(pt0_dense.conv1(xt))
                pt_h2 = torch.relu(pt0_dense.conv2(pt_h1))
                pt_h3 = torch.relu(pt0_dense.conv3(pt_h2))
                pt_pool = torch.max(pt_h3, dim=2)[0]

                np_pts = xnp.reshape(bs * n_pts, 3)
                np_h1 = np.maximum(0.0, np_pts @ np0_dense.weights_T[0] + np0_dense.biases[0])
                np_h2 = np.maximum(0.0, np_h1 @ np0_dense.weights_T[1] + np0_dense.biases[1])
                np_h3 = np.maximum(0.0, np_h2 @ np0_dense.weights_T[2] + np0_dense.biases[2])
                np_pool = np.max(np_h3.reshape(bs, n_pts, 1024), axis=1)

                stages = [
                    ("pytorch_raw_bn", "full_forward", float(bs * n_pts * 1024 * 4) / (1024.0 ** 2), lambda: model0(xt, mask=mt)),
                    ("pytorch_folded_dense", "full_forward", float(bs * n_pts * 1024 * 4) / (1024.0 ** 2), lambda: pt0_dense(xt, mask=mt)),
                    ("pytorch_folded_dense", "conv1_3_to_64", float(bs * n_pts * 64 * 4) / (1024.0 ** 2), lambda: torch.relu(pt0_dense.conv1(xt))),
                    ("pytorch_folded_dense", "conv2_64_to_128", float(bs * n_pts * 128 * 4) / (1024.0 ** 2), lambda: torch.relu(pt0_dense.conv2(pt_h1))),
                    ("pytorch_folded_dense", "conv3_128_to_1024", float(bs * n_pts * 1024 * 4) / (1024.0 ** 2), lambda: torch.relu(pt0_dense.conv3(pt_h2))),
                    ("pytorch_folded_dense", "maxpool_1024", float(bs * n_pts * 1024 * 4) / (1024.0 ** 2), lambda: torch.max(pt_h3, dim=2)[0]),
                    ("pytorch_folded_dense", "fc_head_1024_to_3", float(bs * 512 * 4) / (1024.0 ** 2), lambda: pt0_dense.fc3(torch.relu(pt0_dense.fc2(torch.relu(pt0_dense.fc1(pt_pool)))))),
                    ("numpy_folded_dense", "full_forward", float(bs * n_pts * 1024 * 4) / (1024.0 ** 2), lambda: np0_dense.forward_batch(xnp)),
                    ("numpy_folded_dense", "conv1_3_to_64", float(bs * n_pts * 64 * 4) / (1024.0 ** 2), lambda: np.maximum(0.0, np_pts @ np0_dense.weights_T[0] + np0_dense.biases[0])),
                    ("numpy_folded_dense", "conv2_64_to_128", float(bs * n_pts * 128 * 4) / (1024.0 ** 2), lambda: np.maximum(0.0, np_h1 @ np0_dense.weights_T[1] + np0_dense.biases[1])),
                    ("numpy_folded_dense", "conv3_128_to_1024", float(bs * n_pts * 1024 * 4) / (1024.0 ** 2), lambda: np.maximum(0.0, np_h2 @ np0_dense.weights_T[2] + np0_dense.biases[2])),
                    ("numpy_folded_dense", "maxpool_1024", float(bs * n_pts * 1024 * 4) / (1024.0 ** 2), lambda: np.max(np_h3.reshape(bs, n_pts, 1024), axis=1)),
                ]
                for bname, sname, act_mb, fn in stages:
                    st = _benchmark_stats_ms(fn, bs, warmup, repeats)
                    cache_rows.append({
                        "threads_setting": threads_arg,
                        "torch_num_threads": actual_torch_thr,
                        "backend": bname,
                        "stage": sname,
                        "batch_size": bs,
                        "n_points": n_pts,
                        "activation_tensor_mb": round(act_mb, 4),
                        "median_ms_per_obj": round(st["median_ms"], 5),
                        "iqr_ms_per_obj": round(st["iqr_ms"], 5),
                        "us_per_point_median": round(1000.0 * st["median_ms"] / float(n_pts), 4),
                    })
            print(f"[v3 Timing threads={threads_arg}] cache_scaling bs={bs} done", flush=True)

    write_csv_rows(out_root / f"v3_timing_cache_scaling_{tag}.csv", cache_rows)

    if threads_arg == "1":
        cpu_info = query_cpu_cache_info()
        (out_root / "v3_cpu_cache_info.json").write_text(json.dumps(cpu_info, indent=2), encoding="utf-8")

    return {
        "threads_arg": threads_arg,
        "subnormal_rows": len(subnormal_rows),
        "fc1_rows": len(fc1_rows),
        "full_rows": len(full_rows),
        "cache_rows": len(cache_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v3 pinned CPU timing & cache analysis")
    parser.add_argument("--threads", type=str, default="1", choices=["1", "6", "default"])
    parser.add_argument("--out", type=str, default="outputs/tjee_upgrades_v3")
    parser.add_argument("--checkpoints", type=str, default="checkpoints")
    args = parser.parse_args()
    res = run_timing_suite(threads_arg=args.threads, output_dir=args.out, checkpoints_dir=args.checkpoints)
    print(f"[v3 Timing threads={args.threads}] Done: {res}", flush=True)


if __name__ == "__main__":
    main()
