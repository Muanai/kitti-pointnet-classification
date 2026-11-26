import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.dataset import collate_dynamic_point_cloud  # noqa: E402
from src.deployment.loading import load_pointnet_checkpoint  # noqa: E402
from src.evaluation.zero_training_upgrades import (  # noqa: E402
    PackedPointNetEvaluator,
    compute_pointnet_macs,
    compute_slice_metrics,
    compute_target_num_points,
    downsample_local_occlusion,
    downsample_random,
    load_clean_epoch100_rows,
    parse_kitti_label_metadata,
)


def _assert_packed_matches_forward(ckpt_path: Path) -> None:
    model = load_pointnet_checkpoint(ckpt_path)
    evaluator = PackedPointNetEvaluator.from_checkpoint(ckpt_path)

    rng = np.random.default_rng(7)
    lengths = [16, 25, 64, 137, 211]
    batch_items = []
    np_arrays = []
    for L in lengths:
        arr = rng.normal(size=(L, 3)).astype(np.float32)
        np_arrays.append(arr)
        batch_items.append((torch.from_numpy(arr.T), 0))

    padded_pts, _, mask = collate_dynamic_point_cloud(batch_items)
    with torch.no_grad():
        ref_log_probs = model(padded_pts, mask=mask)
        packed_log_probs = evaluator.predict_chunk(np_arrays)

    max_diff = float((ref_log_probs - packed_log_probs).abs().max().item())
    assert max_diff < 1e-4, f"Packed evaluator mismatch on {ckpt_path.name}: {max_diff}"
    assert torch.equal(ref_log_probs.argmax(dim=1), packed_log_probs.argmax(dim=1))


def test_packed_evaluator_matches_pointnet_dense_and_pruned():
    dense_ckpt = _REPO_ROOT / "checkpoints" / "traj_d100_seed42" / "best_round_0.pt"
    pruned_ckpt = _REPO_ROOT / "checkpoints" / "traj_d100_seed42" / "best_round_2.pt"
    _assert_packed_matches_forward(dense_ckpt)
    _assert_packed_matches_forward(pruned_ckpt)


def test_downsampling_patterns_determinism_and_occlusion_contiguity():
    pts = np.stack([np.linspace(0.0, 1.0, 100), np.zeros(100), np.zeros(100)], axis=1).astype(np.float32)

    rand_a = downsample_random(pts, 0.25, np.random.default_rng(42), min_points=16)
    rand_b = downsample_random(pts, 0.25, np.random.default_rng(42), min_points=16)
    assert rand_a.shape == (25, 3)
    assert np.array_equal(rand_a, rand_b)
    assert len({tuple(row) for row in rand_a.tolist()}) == 25

    assert compute_target_num_points(20, 0.5, min_points=16) == 16
    assert compute_target_num_points(12, 0.5, min_points=16) == 12

    rng_occ = np.random.default_rng(12345)
    anchor_idx = int(rng_occ.integers(0, len(pts)))
    anchor = pts[anchor_idx]

    kept_occ = downsample_local_occlusion(pts, 0.25, np.random.default_rng(12345), min_points=16)
    assert kept_occ.shape == (25, 3)
    assert len({tuple(row) for row in kept_occ.tolist()}) == 25

    kept_set = {tuple(row) for row in kept_occ.tolist()}
    dropped = np.asarray([row for row in pts.tolist() if tuple(row) not in kept_set], dtype=np.float32)
    assert dropped.shape == (75, 3)

    d_dropped = np.sum((dropped - anchor) ** 2, axis=-1)
    d_kept = np.sum((kept_occ - anchor) ** 2, axis=-1)
    assert float(d_dropped.max()) < float(d_kept.min())


def test_analytical_macs_and_layer_sparsity_exactness():
    dense = compute_pointnet_macs(100.0)
    expected_dense_macs = 139456.0 * 100.0 + 656128.0
    assert dense["total_macs"] == expected_dense_macs
    assert dense["total_flops"] == 2.0 * expected_dense_macs

    half_ratios = {k: 0.5 for k in ["conv1", "conv2", "conv3", "fc1", "fc2", "fc3"]}
    half = compute_pointnet_macs(100.0, layer_active_ratios=half_ratios)
    assert np.isclose(half["total_macs"], 0.5 * expected_dense_macs)
    assert half["total_macs"] < dense["total_macs"]

    prunable_weights = 3 * 64 + 64 * 128 + 128 * 1024 + 1024 * 512 + 512 * 256 + 256 * 3
    assert prunable_weights == 795584


def test_kitti_metadata_parsing_and_zero_support_slicing():
    lbl_file = _REPO_ROOT / "data" / "data_object_label_2" / "training" / "label_2" / "000001.txt"
    objs = parse_kitti_label_metadata(lbl_file)
    # 000001.txt has Truck, Car, Cyclist, and 4 DontCare lines -> 3 non-DontCare objects
    assert len(objs) == 3
    assert [o["type"] for o in objs] == ["Truck", "Car", "Cyclist"]
    assert objs[2]["occluded"] == 3
    assert np.isclose(objs[2]["distance_m"], np.sqrt(4.59 ** 2 + 1.32 ** 2 + 45.84 ** 2), atol=1e-4)

    # Zero-support Cyclist bin should still yield valid present-class macro F1 and empty cyclist fields
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 0], dtype=np.int64)
    sm = compute_slice_metrics(y_true, y_pred)
    assert sm["n_car"] == 2 and sm["n_pedestrian"] == 2 and sm["n_cyclist"] == 0
    assert sm["all_classes_present"] == 0
    assert sm["macro_f1_3class"] == ""
    assert sm["recall_cyclist"] == ""
    assert sm["r_cyc_to_ped"] == ""
    assert sm["macro_f1_present"] > 0.0


def test_clean_epoch100_schema_excludes_legacy_num_points():
    results_csv = _REPO_ROOT / "outputs" / "results.csv"
    rows = load_clean_epoch100_rows(results_csv)
    assert len(rows) == 48
    assert "num_points" not in rows[0]
    assert set(r["data_level"] for r in rows) == {"D0", "D1", "D2", "D3"}
    assert set(r["model_level"] for r in rows) == {"M0", "M1", "M2", "M3"}
