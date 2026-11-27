"""
Upgrade 9: Verify Padding & BatchNorm Invariance at Evaluation Time.

Tests `PointNetMinimal.forward(x, mask)` in `.eval()` mode across:
  - `bs = 1` unpadded exact length (reference)
  - `bs = 32` natural order (zero-padded with mask)
  - `bs = 32` length-sorted order (zero-padded with mask)
  - `bs = 32` randomly shuffled batches (pairing 16-pt objects with >1000-pt objects)
  - `bs = 32` adversarial sentinel `999.0` inside masked-out padded slots
  - `PackedPointNetEvaluator` (BN-folded zero-padding evaluator)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import torch

from src.deployment.loading import load_pointnet_checkpoint
from src.evaluation.zero_training_upgrades import PackedPointNetEvaluator, get_checkpoint_path
from src.models.pointnet import PointNetMinimal

from .common import ensure_dir, write_csv_rows


def _eval_batched_padded(
    model: PointNetMinimal,
    objects: Sequence[np.ndarray],
    order: Sequence[int],
    batch_size: int,
    pad_fill: float = 0.0,
) -> np.ndarray:
    """
    Evaluate `objects` in chunks of `batch_size` following permutation `order`,
    returning un-permuted `(len(objects), 3)` log-probabilities.
    """
    n = len(objects)
    out = np.empty((n, model.num_classes), dtype=np.float32)
    model.eval().cpu()

    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_idxs = list(order[start : min(start + batch_size, n)])
            max_n = max(objects[i].shape[0] for i in batch_idxs)
            xb = torch.full((len(batch_idxs), 3, max_n), float(pad_fill), dtype=torch.float32)
            mb = torch.zeros((len(batch_idxs), max_n), dtype=torch.bool)
            for b_i, obj_i in enumerate(batch_idxs):
                arr = objects[obj_i]
                L = arr.shape[0]
                xb[b_i, :, :L] = torch.from_numpy(arr.T)
                mb[b_i, :L] = True
            lp = model(xb, mask=mb).cpu().numpy()
            for b_i, obj_i in enumerate(batch_idxs):
                out[obj_i] = lp[b_i]
    return out


def select_heterogeneous_test_subset(
    objects: Sequence[np.ndarray],
    n_total: int = 256,
) -> List[np.ndarray]:
    """Select `n_total` objects spanning shortest, median, and longest point clouds."""
    lengths = np.asarray([arr.shape[0] for arr in objects], dtype=np.int64)
    sorted_idx = np.argsort(lengths, kind="mergesort")
    n = len(sorted_idx)
    if n <= n_total:
        return [np.ascontiguousarray(arr, dtype=np.float32) for arr in objects]

    q = n_total // 4
    mid_start = (n - (n_total - 2 * q)) // 2
    picked = np.concatenate([
        sorted_idx[:q],
        sorted_idx[mid_start : mid_start + (n_total - 2 * q)],
        sorted_idx[-q:],
    ])
    # Mix lengths in natural index order as well
    return [np.ascontiguousarray(objects[int(i)], dtype=np.float32) for i in picked]


def run_upgrade9_padding_bn_check(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    checkpoints_dir: Union[str, Path] = "checkpoints",
) -> Dict[str, Any]:
    """Execute Upgrade 9 padding and BatchNorm composition invariance checks."""
    out_root = ensure_dir(output_dir)
    subset = select_heterogeneous_test_subset(cache["test_variants"]["D0"], n_total=256)
    lengths = [arr.shape[0] for arr in subset]
    n_obj = len(subset)

    order_natural = list(range(n_obj))
    order_sorted = sorted(range(n_obj), key=lambda i: lengths[i])
    orders: List[Tuple[str, int, Sequence[int], float]] = [
        ("bs32_natural_zeros", 32, order_natural, 0.0),
        ("bs32_sorted_zeros", 32, order_sorted, 0.0),
    ]
    for s in (101, 202, 303):
        perm = np.random.default_rng(s).permutation(n_obj).tolist()
        orders.append((f"bs32_shuffled_{s}_zeros", 32, perm, 0.0))
    perm_adv = np.random.default_rng(999).permutation(n_obj).tolist()
    orders.append(("bs32_shuffled_pad999_sentinel", 32, perm_adv, 999.0))

    rows: List[Dict[str, Any]] = []
    focal_ckpts = [("D0", "M0", 42), ("D0", "M3", 42), ("D2", "M0", 42), ("D2", "M3", 42)]

    for d_lvl, m_lvl, seed in focal_ckpts:
        ckpt_path = get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed)
        model = load_pointnet_checkpoint(ckpt_path)
        ref_lp = _eval_batched_padded(model, subset, order_natural, batch_size=1, pad_fill=0.0)
        ref_pred = np.argmax(ref_lp, axis=1)

        # Packed BN-folded evaluator vs bs=1 unpadded
        packed_ev = PackedPointNetEvaluator(model)
        with torch.no_grad():
            packed_lp = packed_ev.predict_chunk(subset).cpu().numpy()

        all_modes: List[Tuple[str, np.ndarray]] = []
        for mode_name, bs, ord_idx, fill_v in orders:
            cand_lp = _eval_batched_padded(model, subset, ord_idx, batch_size=bs, pad_fill=fill_v)
            all_modes.append((mode_name, cand_lp))
        all_modes.append(("packed_bn_folded_vs_bs1", packed_lp))

        for mode_name, cand_lp in all_modes:
            diffs = np.abs(cand_lp - ref_lp)
            cand_pred = np.argmax(cand_lp, axis=1)
            agree_pct = 100.0 * float(np.mean(cand_pred == ref_pred))
            rows.append({
                "checkpoint": f"{d_lvl}_{m_lvl}_seed{seed}",
                "comparison_vs_bs1": mode_name,
                "n_objects": n_obj,
                "min_points": min(lengths),
                "max_points": max(lengths),
                "max_abs_diff": float(f"{float(np.max(diffs)):.3e}"),
                "mean_abs_diff": float(f"{float(np.mean(diffs)):.3e}"),
                "p99_abs_diff": float(f"{float(np.percentile(diffs, 99)):.3e}"),
                "argmax_agreement_pct": round(agree_pct, 4),
            })

    write_csv_rows(out_root / "upgrade9_padding_bn_check.csv", rows)
    return {"rows": rows}
