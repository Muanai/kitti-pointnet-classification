"""
Upgrade 6: Close the Storage-vs-Runtime Gap.

Implements:
  6a. Exact dead-neuron structural compaction (`CompactedPointNet`): folds BN into linear
      weights, propagates/absorbs constant zero-incoming ReLU channels into next biases,
      eliminates dead channels across all 6 layers, verifies <1e-4 output equivalence, and
      benchmarks CPU latency (`bs=1` and `bs=32`) vs. raw & BN-folded PyTorch/NumPy models.
  6b. `scipy.sparse` CSR `fc1` (`512 x 1024`) micro-benchmark + end-to-end NumPy pipeline timing.
  6c. Post-training quantization (`FP16`, validation-calibrated static `INT8` PTQ across all
      6 layers, and PyTorch eager dynamic `qint8` on `Linear` head) on `test.txt`.
  6d. Fair storage comparison including `Dense FP16 + gzip`, `Dense INT8 .npz`,
      `Compacted FP16 + gzip`, `Sparse FP16 .npz`, and `Sparse INT8 .npz`.
"""

from __future__ import annotations

import gzip
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from src.deployment.loading import load_pointnet_checkpoint
from src.evaluation.zero_training_upgrades import (
    DATA_LEVELS,
    DATA_LEVEL_ORDER,
    MODEL_LEVELS,
    MODEL_LEVEL_ORDER,
    PRUNABLE_LAYER_NAMES,
    SEEDS,
    PackedPointNetEvaluator,
    _fold_conv1d_bn,
    get_checkpoint_path,
)
from src.models.pointnet import PointNetMinimal

from .common import compute_full_metrics, ensure_dir, write_csv_rows


def _fold_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d) -> Tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode BatchNorm1d into nn.Linear weights and biases -> float32 NumPy."""
    with torch.no_grad():
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w_eff = linear.weight * scale.unsqueeze(1)
        if linear.bias is not None:
            b_eff = bn.bias + (linear.bias - bn.running_mean) * scale
        else:
            b_eff = bn.bias - bn.running_mean * scale
        return (
            w_eff.detach().cpu().numpy().astype(np.float32, copy=True),
            b_eff.detach().cpu().numpy().astype(np.float32, copy=True),
        )


def extract_bn_folded_params(model: PointNetMinimal) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Extract exact eval-mode BN-folded parameters `(W_list, b_list)` for layers `conv1..fc3`.
    Returns lists of 6 float32 weight matrices `(out_c, in_c)` and 6 bias vectors `(out_c,)`.
    """
    m = model.eval().cpu()
    with torch.no_grad():
        w1, b1 = _fold_conv1d_bn(m.conv1, m.bn1)
        w2, b2 = _fold_conv1d_bn(m.conv2, m.bn2)
        w3, b3 = _fold_conv1d_bn(m.conv3, m.bn3)
        w4, b4 = _fold_linear_bn(m.fc1, m.bn4)
        w5, b5 = _fold_linear_bn(m.fc2, m.bn5)
        w6 = m.fc3.weight.detach().cpu().numpy().astype(np.float32, copy=True)
        b6 = m.fc3.bias.detach().cpu().numpy().astype(np.float32, copy=True)
    weights = [
        w1.numpy().astype(np.float32, copy=True),
        w2.numpy().astype(np.float32, copy=True),
        w3.numpy().astype(np.float32, copy=True),
        w4,
        w5,
        w6,
    ]
    biases = [
        b1.numpy().astype(np.float32, copy=True),
        b2.numpy().astype(np.float32, copy=True),
        b3.numpy().astype(np.float32, copy=True),
        b4,
        b5,
        b6,
    ]
    return weights, biases


def compact_bn_folded_params(
    weights: Sequence[np.ndarray],
    biases: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
    """
    Iteratively prune dead channels across hidden layers `0..4` (`conv1, conv2, conv3, fc1, fc2`):
      - If incoming row `j` in `W_k` is identically zero, its post-ReLU output for any non-empty
        point cloud is constant `c_j = max(0, b_k[j])`. Absorb `W_{k+1}[:, j] * c_j` into `b_{k+1}`
        and remove channel `j`.
      - If outgoing column `j` in `W_{k+1}` is identically zero, remove channel `j` directly.
    Repeat until fixed point.
    """
    w_list = [np.array(w, dtype=np.float32, copy=True) for w in weights]
    b_list = [np.array(b, dtype=np.float32, copy=True) for b in biases]

    changed = True
    while changed:
        changed = False
        for k in range(5):
            w_cur = w_list[k]
            b_cur = b_list[k]
            w_nxt = w_list[k + 1]
            b_nxt = b_list[k + 1]

            zero_in = np.all(w_cur == 0.0, axis=1)
            zero_out = np.all(w_nxt == 0.0, axis=0)
            dead = zero_in | zero_out

            if np.any(dead):
                # Channels with zero_in produce constant post-ReLU activation max(0, b_cur[j])
                # Note: channels that are dead ONLY because zero_out is True satisfy W_nxt[:, j] == 0,
                # so W_nxt[:, j] * c_j is identically 0 anyway. Using zero_in is exact!
                if np.any(zero_in):
                    const_act = np.maximum(0.0, b_cur[zero_in]).astype(np.float32)
                    b_nxt = (b_nxt + w_nxt[:, zero_in] @ const_act).astype(np.float32)
                    b_list[k + 1] = b_nxt

                keep = ~dead
                # Guard: never allow all channels in a layer to vanish (keep >= 1 dummy if ever all zero)
                if not np.any(keep):
                    continue
                w_list[k] = np.ascontiguousarray(w_cur[keep, :])
                b_list[k] = np.ascontiguousarray(b_cur[keep])
                w_list[k + 1] = np.ascontiguousarray(w_nxt[:, keep])
                changed = True

    widths = [w.shape[0] for w in w_list[:5]]
    return w_list, b_list, widths


class CompactedPointNetPyTorch(nn.Module):
    """Exact BN-folded PyTorch model supporting compacted (variable) channel widths."""

    def __init__(self, weights: Sequence[np.ndarray], biases: Sequence[np.ndarray]):
        super().__init__()
        self.conv1 = nn.Conv1d(weights[0].shape[1], weights[0].shape[0], kernel_size=1, bias=True)
        self.conv2 = nn.Conv1d(weights[1].shape[1], weights[1].shape[0], kernel_size=1, bias=True)
        self.conv3 = nn.Conv1d(weights[2].shape[1], weights[2].shape[0], kernel_size=1, bias=True)
        self.fc1 = nn.Linear(weights[3].shape[1], weights[3].shape[0], bias=True)
        self.fc2 = nn.Linear(weights[4].shape[1], weights[4].shape[0], bias=True)
        self.fc3 = nn.Linear(weights[5].shape[1], weights[5].shape[0], bias=True)

        with torch.no_grad():
            for mod, w, b in zip(
                [self.conv1, self.conv2, self.conv3], weights[:3], biases[:3]
            ):
                mod.weight.copy_(torch.from_numpy(w).unsqueeze(-1))
                mod.bias.copy_(torch.from_numpy(b))
            for mod, w, b in zip([self.fc1, self.fc2, self.fc3], weights[3:], biases[3:]):
                mod.weight.copy_(torch.from_numpy(w))
                mod.bias.copy_(torch.from_numpy(b))
        self.eval()

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(1), -1e9)
        x = torch.max(x, dim=2, keepdim=False)[0]
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.log_softmax(self.fc3(x), dim=1)


class NumpyFoldedPipeline:
    """Fast BN-folded pure NumPy PointNet evaluator with optional CSR `fc1`."""

    def __init__(
        self,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
        use_csr_fc1: bool = False,
    ):
        self.weights_T = [np.ascontiguousarray(w.T, dtype=np.float32) for w in weights]
        self.weights = [np.ascontiguousarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.ascontiguousarray(b, dtype=np.float32) for b in biases]
        self.use_csr_fc1 = bool(use_csr_fc1)
        self.fc1_csr = sparse.csr_matrix(self.weights[3].astype(np.float32)) if use_csr_fc1 else None
        self.fc1_csr_T = self.fc1_csr.T.tocsr() if self.fc1_csr is not None else None

    def forward_batch(self, x: np.ndarray) -> np.ndarray:
        """Forward batched tensor `(B, N, 3)` returning `(B, 3)` log-probs."""
        b_sz, n_pts, _ = x.shape
        pts = x.reshape(b_sz * n_pts, 3)
        h = np.maximum(0.0, pts @ self.weights_T[0] + self.biases[0])
        h = np.maximum(0.0, h @ self.weights_T[1] + self.biases[1])
        h = np.maximum(0.0, h @ self.weights_T[2] + self.biases[2])
        pooled = np.max(h.reshape(b_sz, n_pts, -1), axis=1)

        if self.use_csr_fc1 and self.fc1_csr is not None:
            if b_sz == 1:
                x4 = np.maximum(0.0, (self.fc1_csr @ pooled[0]).reshape(1, -1) + self.biases[3])
            else:
                x4 = np.maximum(0.0, (pooled @ self.fc1_csr_T) + self.biases[3])
        else:
            x4 = np.maximum(0.0, pooled @ self.weights_T[3] + self.biases[3])

        x5 = np.maximum(0.0, x4 @ self.weights_T[4] + self.biases[4])
        logits = x5 @ self.weights_T[5] + self.biases[5]
        # Log-softmax
        m = np.max(logits, axis=1, keepdims=True)
        return logits - m - np.log(np.sum(np.exp(logits - m), axis=1, keepdims=True))


def _benchmark_callable_ms(fn, batch_size: int, warmup: int, repeats: int) -> Tuple[float, float]:
    times_ms: List[float] = []
    for _ in range(warmup):
        fn()
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms / float(batch_size))
    return float(np.mean(times_ms)), float(np.std(times_ms, ddof=1))


def _quantize_symmetric_per_channel(w: np.ndarray, qmax: int = 127) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 weight quantization (`w_q_float, q_int8, scale`)."""
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / float(qmax), 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -qmax, qmax).astype(np.int8)
    w_q = (q.astype(np.float32) * scales[:, None]).astype(np.float32)
    return w_q, q, scales


def _quantize_sym_tensor(x: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0.0:
        return np.zeros_like(x, dtype=np.float32)
    q = np.clip(np.rint(x / scale), -127.0, 127.0)
    return (q * scale).astype(np.float32)


def _quantize_asym_relu(x: np.ndarray, max_val: float) -> np.ndarray:
    """8-bit unsigned quantization [0, max_val] -> 255 levels for post-ReLU activations."""
    if max_val <= 0.0:
        return np.zeros_like(x, dtype=np.float32)
    scale = float(max_val) / 255.0
    q = np.clip(np.rint(x / scale), 0.0, 255.0)
    return (q * scale).astype(np.float32)


def _collect_bn_folded_activation_ranges(
    weights: Sequence[np.ndarray],
    biases: Sequence[np.ndarray],
    val_objects: Sequence[np.ndarray],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Calibrate `minmax` and `p99.99` activation ranges strictly on validation objects in one pass.
    """
    w_t = [w.T for w in weights]
    b = biases

    in_vals = []
    act_vals: List[List[np.ndarray]] = [[] for _ in range(5)]

    # Process in chunks to keep RAM tiny while still allowing percentile calculation
    for start in range(0, len(val_objects), 128):
        chunk = val_objects[start : start + 128]
        lens = [arr.shape[0] for arr in chunk]
        pts = np.concatenate(chunk, axis=0).astype(np.float32, copy=False)
        in_vals.append(np.abs(pts))

        h = np.maximum(0.0, pts @ w_t[0] + b[0])
        act_vals[0].append(h)
        h = np.maximum(0.0, h @ w_t[1] + b[1])
        act_vals[1].append(h)
        h = np.maximum(0.0, h @ w_t[2] + b[2])
        act_vals[2].append(h)

        # Global max pool per object
        pooled = np.empty((len(chunk), h.shape[1]), dtype=np.float32)
        pos = 0
        for i, L in enumerate(lens):
            pooled[i] = np.max(h[pos : pos + L], axis=0)
            pos += L

        x4 = np.maximum(0.0, pooled @ w_t[3] + b[3])
        act_vals[3].append(x4)
        x5 = np.maximum(0.0, x4 @ w_t[4] + b[4])
        act_vals[4].append(x5)

    def _agg_both(arrays: Sequence[np.ndarray]) -> Tuple[float, float]:
        flat = np.concatenate([a.ravel() for a in arrays])
        return float(np.max(flat)), float(np.percentile(flat, 99.99))

    in_mx, in_p99 = _agg_both(in_vals)
    r1_mx, r1_p99 = _agg_both(act_vals[0])
    r2_mx, r2_p99 = _agg_both(act_vals[1])
    r3_mx, r3_p99 = _agg_both(act_vals[2])
    r4_mx, r4_p99 = _agg_both(act_vals[3])
    r5_mx, r5_p99 = _agg_both(act_vals[4])

    cal_minmax = {"input_abs": in_mx, "relu1": r1_mx, "relu2": r2_mx, "relu3": r3_mx, "relu4": r4_mx, "relu5": r5_mx}
    cal_p9999 = {"input_abs": in_p99, "relu1": r1_p99, "relu2": r2_p99, "relu3": r3_p99, "relu4": r4_p99, "relu5": r5_p99}
    return cal_minmax, cal_p9999


def evaluate_ptq_modes(
    model: PointNetMinimal,
    val_objects: Sequence[np.ndarray],
    test_objects: Sequence[np.ndarray],
    test_labels: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Evaluate FP32, simulated IEEE FP16, validation-calibrated static INT8 PTQ
    (`minmax` and `p99.99`), and PyTorch eager dynamic `qint8` on `test_objects`.
    """
    weights, biases = extract_bn_folded_params(model)
    w_q_list = [_quantize_symmetric_per_channel(w)[0] for w in weights]
    w_fp16 = [w.astype(np.float16).astype(np.float32) for w in weights]
    b_fp16 = [b.astype(np.float16).astype(np.float32) for b in biases]

    cal_minmax, cal_p9999 = _collect_bn_folded_activation_ranges(weights, biases, val_objects)

    def _eval_packed(mode: str, cal: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        preds: List[np.ndarray] = []
        w_use_t = [w.T for w in (w_q_list if cal is not None else (w_fp16 if mode == "fp16" else weights))]
        b_use = b_fp16 if mode == "fp16" else biases

        for start in range(0, len(test_objects), 128):
            chunk = test_objects[start : start + 128]
            lens = [arr.shape[0] for arr in chunk]
            pts = np.concatenate(chunk, axis=0).astype(np.float32, copy=False)

            if mode == "fp16":
                pts = pts.astype(np.float16).astype(np.float32)
            elif cal is not None:
                pts = _quantize_sym_tensor(pts, cal["input_abs"] / 127.0)

            h = np.maximum(0.0, pts @ w_use_t[0] + b_use[0])
            if mode == "fp16":
                h = h.astype(np.float16).astype(np.float32)
            elif cal is not None:
                h = _quantize_asym_relu(h, cal["relu1"])

            h = np.maximum(0.0, h @ w_use_t[1] + b_use[1])
            if mode == "fp16":
                h = h.astype(np.float16).astype(np.float32)
            elif cal is not None:
                h = _quantize_asym_relu(h, cal["relu2"])

            h = np.maximum(0.0, h @ w_use_t[2] + b_use[2])
            if mode == "fp16":
                h = h.astype(np.float16).astype(np.float32)
            elif cal is not None:
                h = _quantize_asym_relu(h, cal["relu3"])

            pooled = np.empty((len(chunk), h.shape[1]), dtype=np.float32)
            pos = 0
            for i, L in enumerate(lens):
                pooled[i] = np.max(h[pos : pos + L], axis=0)
                pos += L

            x4 = np.maximum(0.0, pooled @ w_use_t[3] + b_use[3])
            if mode == "fp16":
                x4 = x4.astype(np.float16).astype(np.float32)
            elif cal is not None:
                x4 = _quantize_asym_relu(x4, cal["relu4"])

            x5 = np.maximum(0.0, x4 @ w_use_t[4] + b_use[4])
            if mode == "fp16":
                x5 = x5.astype(np.float16).astype(np.float32)
            elif cal is not None:
                x5 = _quantize_asym_relu(x5, cal["relu5"])

            logits = x5 @ w_use_t[5] + b_use[5]
            preds.append(np.argmax(logits, axis=1).astype(np.int64))

        y_pred = np.concatenate(preds, axis=0)
        return compute_full_metrics(test_labels, y_pred)

    results = [
        ("fp32", _eval_packed("fp32", None)),
        ("fp16", _eval_packed("fp16", None)),
        ("int8_ptq_minmax", _eval_packed("int8", cal_minmax)),
        ("int8_ptq_p9999", _eval_packed("int8", cal_p9999)),
    ]

    # Native PyTorch dynamic qint8 quantization on Linear head (fc1..fc3) + packed FP32 Conv1d backbone
    try:
        comp_mod = CompactedPointNetPyTorch(weights, biases)
        fc_head = nn.Sequential(comp_mod.fc1, nn.ReLU(), comp_mod.fc2, nn.ReLU(), comp_mod.fc3)
        dyn_head = torch.ao.quantization.quantize_dynamic(fc_head, {nn.Linear}, dtype=torch.qint8)
        wf = [torch.from_numpy(w) for w in weights[:3]]
        bf = [torch.from_numpy(b) for b in biases[:3]]
        dyn_preds = []
        with torch.no_grad():
            for start in range(0, len(test_objects), 128):
                chunk = test_objects[start : start + 128]
                tensors = [torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)) for arr in chunk]
                lengths = torch.tensor([t.shape[0] for t in tensors], dtype=torch.long)
                pts_cat = torch.cat(tensors, dim=0)
                seg_ids = torch.repeat_interleave(torch.arange(len(tensors), dtype=torch.long), lengths)
                h = F.relu(F.linear(pts_cat, wf[0], bf[0]))
                h = F.relu(F.linear(h, wf[1], bf[1]))
                h = F.relu(F.linear(h, wf[2], bf[2]))
                pooled = torch.full((len(tensors), h.shape[1]), -1e9, dtype=h.dtype)
                pooled.scatter_reduce_(0, seg_ids.unsqueeze(1).expand(-1, h.shape[1]), h, reduce="amax", include_self=True)
                logits = dyn_head(pooled)
                dyn_preds.append(logits.argmax(dim=1).cpu().numpy())
        y_dyn = np.concatenate(dyn_preds, axis=0)
        results.append(("pytorch_dyn_int8_fc", compute_full_metrics(test_labels, y_dyn)))
    except Exception:
        pass

    return [{"quant_mode": mode, **m} for mode, m in results]


def _serialize_storage_sizes_mb(
    model: PointNetMinimal,
    ckpt_path: Path,
) -> Dict[str, Any]:
    """Compute fair serialized storage footprints (MB) including Dense FP16 + gzip & INT8."""
    sd_fp32 = model.state_dict()
    sd_fp16 = {k: (v.half() if v.is_floating_point() else v) for k, v in sd_fp32.items()}

    def _pt_bytes(sd: Dict[str, Any]) -> bytes:
        buf = io.BytesIO()
        torch.save(sd, buf)
        return buf.getvalue()

    b_fp32 = _pt_bytes(sd_fp32)
    b_fp16 = _pt_bytes(sd_fp16)

    weights, biases = extract_bn_folded_params(model)
    w_comp, b_comp, comp_widths = compact_bn_folded_params(weights, biases)
    comp_sd_fp16 = {
        f"l{idx}.w": torch.from_numpy(w).half() for idx, w in enumerate(w_comp)
    }
    comp_sd_fp16.update({f"l{idx}.b": torch.from_numpy(b).half() for idx, b in enumerate(b_comp)})
    b_comp_fp16 = _pt_bytes(comp_sd_fp16)

    # Fair compressed NPZ variants
    def _npz_mb(arrays: Dict[str, np.ndarray]) -> float:
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        return len(buf.getvalue()) / float(1024 * 1024)

    # Dense FP16 .npz (BN folded)
    dense_fp16_arrays: Dict[str, np.ndarray] = {}
    dense_int8_arrays: Dict[str, np.ndarray] = {}
    sparse_fp32_arrays: Dict[str, np.ndarray] = {}
    sparse_fp16_arrays: Dict[str, np.ndarray] = {}
    sparse_int8_arrays: Dict[str, np.ndarray] = {}

    for ln, w, b in zip(PRUNABLE_LAYER_NAMES, weights, biases):
        dense_fp16_arrays[f"{ln}.w"] = w.astype(np.float16)
        dense_fp16_arrays[f"{ln}.b"] = b.astype(np.float16)

        _, q_w, scale_w = _quantize_symmetric_per_channel(w)
        dense_int8_arrays[f"{ln}.q"] = q_w
        dense_int8_arrays[f"{ln}.s"] = scale_w.astype(np.float16)
        dense_int8_arrays[f"{ln}.b"] = b.astype(np.float16)

        flat_w = w.reshape(-1)
        nz = np.flatnonzero(flat_w != 0.0).astype(np.uint32)
        sparse_fp32_arrays[f"{ln}.idx"] = nz
        sparse_fp32_arrays[f"{ln}.val"] = flat_w[nz].astype(np.float32)
        sparse_fp32_arrays[f"{ln}.b"] = b.astype(np.float32)

        sparse_fp16_arrays[f"{ln}.idx"] = nz
        sparse_fp16_arrays[f"{ln}.val"] = flat_w[nz].astype(np.float16)
        sparse_fp16_arrays[f"{ln}.b"] = b.astype(np.float16)

        flat_q = q_w.reshape(-1)
        sparse_int8_arrays[f"{ln}.idx"] = nz
        sparse_int8_arrays[f"{ln}.q"] = flat_q[nz].astype(np.int8)
        sparse_int8_arrays[f"{ln}.s"] = scale_w.astype(np.float16)
        sparse_int8_arrays[f"{ln}.b"] = b.astype(np.float16)

    return {
        "raw_ckpt_pt_mb": ckpt_path.stat().st_size / float(1024 * 1024),
        "dense_fp32_pt_mb": len(b_fp32) / float(1024 * 1024),
        "dense_fp32_gzip_mb": len(gzip.compress(b_fp32, compresslevel=6)) / float(1024 * 1024),
        "dense_fp16_pt_mb": len(b_fp16) / float(1024 * 1024),
        "dense_fp16_gzip_mb": len(gzip.compress(b_fp16, compresslevel=6)) / float(1024 * 1024),
        "dense_fp16_npz_mb": _npz_mb(dense_fp16_arrays),
        "dense_int8_npz_mb": _npz_mb(dense_int8_arrays),
        "compacted_fp16_gzip_mb": len(gzip.compress(b_comp_fp16, compresslevel=6)) / float(1024 * 1024),
        "sparse_fp32_npz_mb": _npz_mb(sparse_fp32_arrays),
        "sparse_fp16_npz_mb": _npz_mb(sparse_fp16_arrays),
        "sparse_int8_npz_mb": _npz_mb(sparse_int8_arrays),
        "compacted_widths": "-".join(str(x) for x in comp_widths),
        "compacted_params": int(sum(w.size + b.size for w, b in zip(w_comp, b_comp))),
    }


def run_upgrade6_runtime_and_quantization(
    cache: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/tjee_upgrades_v2",
    checkpoints_dir: Union[str, Path] = "checkpoints",
) -> Dict[str, Any]:
    """Execute Upgrade 6: dead-neuron compaction, scipy CSR `fc1`, PTQ INT8/FP16, and fair storage."""
    out_root = ensure_dir(output_dir)

    # 6a-part1: Compaction structural summary & equivalence verification across all 48 checkpoints
    comp_summary_rows: List[Dict[str, Any]] = []
    verif_pts = cache["test_variants"]["D0"][:128]
    max_n_v = max(arr.shape[0] for arr in verif_pts)
    xb_v = torch.zeros((len(verif_pts), 3, max_n_v), dtype=torch.float32)
    mb_v = torch.zeros((len(verif_pts), max_n_v), dtype=torch.bool)
    for i, arr in enumerate(verif_pts):
        L = arr.shape[0]
        xb_v[i, :, :L] = torch.from_numpy(arr.T)
        mb_v[i, :L] = True

    for d_lvl in DATA_LEVEL_ORDER:
        for m_lvl in MODEL_LEVEL_ORDER:
            for seed in SEEDS:
                ckpt_path = get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed)
                model = load_pointnet_checkpoint(ckpt_path)
                weights, biases = extract_bn_folded_params(model)
                w_comp, b_comp, widths = compact_bn_folded_params(weights, biases)
                comp_mod = CompactedPointNetPyTorch(w_comp, b_comp)

                with torch.no_grad():
                    ref_lp = model(xb_v, mask=mb_v)
                    cmp_lp = comp_mod(xb_v, mask=mb_v)
                    max_abs = float(torch.max(torch.abs(ref_lp - cmp_lp)).item())
                    agree = float((ref_lp.argmax(dim=1) == cmp_lp.argmax(dim=1)).float().mean().item())

                dense_params = sum(w.size + b.size for w, b in zip(weights, biases))
                comp_params = sum(w.size + b.size for w, b in zip(w_comp, b_comp))
                comp_summary_rows.append({
                    "data_level": d_lvl,
                    "model_level": m_lvl,
                    "seed": int(seed),
                    "c1_width": widths[0],
                    "c2_width": widths[1],
                    "c3_width": widths[2],
                    "fc1_width": widths[3],
                    "fc2_width": widths[4],
                    "folded_dense_params": int(dense_params),
                    "compacted_params": int(comp_params),
                    "compacted_param_ratio": round(comp_params / float(dense_params), 4),
                    "equiv_max_abs_diff": float(f"{max_abs:.3e}"),
                    "equiv_argmax_agree": round(agree, 6),
                })

    # 6a-part2 + 6b: Latency benchmarks on D0_M0..M3 (seed 42) at N in {36, 121, 240}
    comp_lat_rows: List[Dict[str, Any]] = []
    csr_rows: List[Dict[str, Any]] = []

    for m_lvl in MODEL_LEVEL_ORDER:
        ckpt_path = get_checkpoint_path(checkpoints_dir, "D0", m_lvl, 42)
        model = load_pointnet_checkpoint(ckpt_path)
        weights, biases = extract_bn_folded_params(model)
        w_comp, b_comp, widths = compact_bn_folded_params(weights, biases)

        pt_folded_dense = CompactedPointNetPyTorch(weights, biases)
        pt_folded_comp = CompactedPointNetPyTorch(w_comp, b_comp)
        np_dense = NumpyFoldedPipeline(weights, biases, use_csr_fc1=False)
        np_comp = NumpyFoldedPipeline(w_comp, b_comp, use_csr_fc1=False)
        np_csr = NumpyFoldedPipeline(weights, biases, use_csr_fc1=True)

        try:
            pt_dyn = torch.ao.quantization.quantize_dynamic(
                CompactedPointNetPyTorch(w_comp, b_comp), {nn.Linear}, dtype=torch.qint8
            )
        except Exception:
            pt_dyn = None

        for bs, warmup, repeats in [(1, 25, 150), (32, 10, 50)]:
            for n_pts in [36, 121, 240]:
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
                if pt_dyn is not None:
                    backends.append(("pytorch_compacted_dyn_int8", lambda: pt_dyn(xt, mask=mt)))

                with torch.no_grad():
                    for bname, fn in backends:
                        m_ms, s_ms = _benchmark_callable_ms(fn, bs, warmup, repeats)
                        comp_lat_rows.append({
                            "model_level": m_lvl,
                            "remaining_ratio": MODEL_LEVELS[m_lvl]["remaining_ratio"],
                            "compacted_widths": "-".join(str(w) for w in widths),
                            "backend": bname,
                            "batch_size": bs,
                            "n_points": n_pts,
                            "ms_per_object_mean": round(m_ms, 5),
                            "ms_per_object_std": round(s_ms, 5),
                            "throughput_obj_per_sec": round(1000.0 / m_ms, 1) if m_ms > 0 else 0.0,
                        })

        # Standalone fc1 (512 x 1024) micro-benchmark: dense NumPy vs scipy.sparse CSR
        w4, b4 = weights[3], biases[3]
        w4_t = np.ascontiguousarray(w4.T, dtype=np.float32)
        w4_csr = sparse.csr_matrix(w4)
        w4_csr_t = w4_csr.T.tocsr()
        fc1_nnz = int(w4_csr.nnz)

        for bs, warmup, repeats in [(1, 50, 300), (32, 30, 150), (256, 20, 80)]:
            inp = np.maximum(0.0, np.random.default_rng(42).standard_normal((bs, 1024)).astype(np.float32))
            ref_y = inp @ w4_t + b4
            csr_y = (w4_csr @ inp[0]).reshape(1, -1) + b4 if bs == 1 else (inp @ w4_csr_t) + b4
            diff_fc1 = float(np.max(np.abs(ref_y - csr_y)))

            d_ms, _ = _benchmark_callable_ms(lambda: inp @ w4_t + b4, bs, warmup, repeats)
            c_ms, _ = _benchmark_callable_ms(
                (lambda: (w4_csr @ inp[0]).reshape(1, -1) + b4) if bs == 1 else (lambda: (inp @ w4_csr_t) + b4),
                bs,
                warmup,
                repeats,
            )
            csr_rows.append({
                "model_level": m_lvl,
                "remaining_ratio": MODEL_LEVELS[m_lvl]["remaining_ratio"],
                "fc1_nnz": fc1_nnz,
                "fc1_active_pct": round(100.0 * fc1_nnz / float(w4.size), 2),
                "batch_size": bs,
                "dense_fc1_ms_per_obj": round(d_ms, 6),
                "scipy_csr_fc1_ms_per_obj": round(c_ms, 6),
                "speedup_dense_over_csr": round(c_ms / d_ms, 3) if d_ms > 0 else 0.0,
                "speedup_csr_over_dense": round(d_ms / c_ms, 3) if c_ms > 0 else 0.0,
                "max_abs_diff": float(f"{diff_fc1:.3e}"),
            })

    # 6c. Post-training FP16 & val-calibrated INT8 quantization accuracy across focal models (all 3 seeds)
    print("[Upgrade 6] Running PTQ FP16/INT8 evaluations...", flush=True)
    quant_rows: List[Dict[str, Any]] = []
    ptq_idx = 0
    for d_lvl in ("D0", "D2", "D3"):
        val_objs = cache["val_variants"][d_lvl]
        test_objs = cache["test_variants"][d_lvl]
        test_labels = cache["test_labels"]
        for m_lvl in ("M0", "M3"):
            for seed in SEEDS:
                ptq_idx += 1
                t_p = time.perf_counter()
                ckpt_path = get_checkpoint_path(checkpoints_dir, d_lvl, m_lvl, seed)
                model = load_pointnet_checkpoint(ckpt_path)
                ptq_list = evaluate_ptq_modes(model, val_objs, test_objs, test_labels)
                print(f"[Upgrade 6c] PTQ {ptq_idx}/18 ({d_lvl}_{m_lvl}_seed{seed}) in {time.perf_counter() - t_p:.1f}s", flush=True)
                for row in ptq_list:
                    quant_rows.append({
                        "data_level": d_lvl,
                        "model_level": m_lvl,
                        "seed": int(seed),
                        "quant_mode": row["quant_mode"],
                        "accuracy": round(float(row["accuracy"]), 6),
                        "macro_f1": round(float(row["macro_f1"]), 6),
                        "recall_car": round(float(row["recall_car"]), 6),
                        "recall_pedestrian": round(float(row["recall_pedestrian"]), 6),
                        "recall_cyclist": round(float(row["recall_cyclist"]), 6),
                        "r_ped_to_cyc": round(float(row["r_ped_to_cyc"]), 6),
                        "r_cyc_to_ped": round(float(row["r_cyc_to_ped"]), 6),
                    })

    # 6d. Fair Storage Baselines across M0..M3 (averaged across D0 seeds, plus M0 baseline reference)
    raw_storage: List[Dict[str, Any]] = []
    for m_lvl in MODEL_LEVEL_ORDER:
        for seed in SEEDS:
            ckpt_path = get_checkpoint_path(checkpoints_dir, "D0", m_lvl, seed)
            model = load_pointnet_checkpoint(ckpt_path)
            sdict = _serialize_storage_sizes_mb(model, ckpt_path)
            raw_storage.append({"model_level": m_lvl, "seed": seed, **sdict})

    base_fp32_pt = float(np.mean([r["dense_fp32_pt_mb"] for r in raw_storage if r["model_level"] == "M0"]))
    base_fp16_gz = float(np.mean([r["dense_fp16_gzip_mb"] for r in raw_storage if r["model_level"] == "M0"]))
    base_fp16_npz = float(np.mean([r["dense_fp16_npz_mb"] for r in raw_storage if r["model_level"] == "M0"]))

    storage_rows: List[Dict[str, Any]] = []
    for m_lvl in MODEL_LEVEL_ORDER:
        sub = [r for r in raw_storage if r["model_level"] == m_lvl]
        keys = [
            "raw_ckpt_pt_mb",
            "dense_fp32_pt_mb",
            "dense_fp32_gzip_mb",
            "dense_fp16_pt_mb",
            "dense_fp16_gzip_mb",
            "dense_fp16_npz_mb",
            "dense_int8_npz_mb",
            "compacted_fp16_gzip_mb",
            "sparse_fp32_npz_mb",
            "sparse_fp16_npz_mb",
            "sparse_int8_npz_mb",
        ]
        agg = {k: round(float(np.mean([r[k] for r in sub])), 4) for k in keys}
        storage_rows.append({
            "model_level": m_lvl,
            "remaining_ratio": MODEL_LEVELS[m_lvl]["remaining_ratio"],
            "compacted_widths_seed42": sub[0]["compacted_widths"],
            "compacted_params_mean": int(round(float(np.mean([r["compacted_params"] for r in sub])))),
            **agg,
            "sparse_fp16_vs_m0_fp32_pt_x": round(base_fp32_pt / agg["sparse_fp16_npz_mb"], 2),
            "sparse_fp16_vs_m0_fp16_gzip_x": round(base_fp16_gz / agg["sparse_fp16_npz_mb"], 2),
            "sparse_int8_vs_m0_fp16_gzip_x": round(base_fp16_gz / agg["sparse_int8_npz_mb"], 2),
            "sparse_fp16_vs_m0_fp16_npz_x": round(base_fp16_npz / agg["sparse_fp16_npz_mb"], 2),
        })

    write_csv_rows(out_root / "upgrade6_compaction_summary.csv", comp_summary_rows)
    write_csv_rows(out_root / "upgrade6_compaction_latency.csv", comp_lat_rows)
    write_csv_rows(out_root / "upgrade6_scipy_csr_fc1_latency.csv", csr_rows)
    write_csv_rows(out_root / "upgrade6_quantization_accuracy.csv", quant_rows)
    write_csv_rows(out_root / "upgrade6_storage_baselines.csv", storage_rows)

    return {
        "compaction_summary": comp_summary_rows,
        "compaction_latency": comp_lat_rows,
        "csr_fc1_latency": csr_rows,
        "quantization_accuracy": quant_rows,
        "storage_baselines": storage_rows,
    }
