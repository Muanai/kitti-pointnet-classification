"""
Unit & Integration Smoke Tests for the 9 Reviewer Upgrade Modules.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
from scipy import sparse

from src.data.preprocess import extract_object_points, load_velodyne, parse_calib, parse_labels
from src.evaluation.reviewer_upgrades.audit_v3_lidar import (
    compute_unconditional_metrics,
    extract_physical_hdl64e_rings,
)
from src.evaluation.reviewer_upgrades.audit_v3_stats import (
    fit_hierarchical_trajectory_lmm,
    top_magnitude_mask,
    within_layer_top_magnitude_mask,
)
from src.evaluation.reviewer_upgrades.filter_audit import (
    object_box_mask,
    parse_labels_with_metadata,
    project_velo_to_rect,
)
from src.evaluation.reviewer_upgrades.layer_survival_audit import (
    POINTNET_LAYER_DIMS,
    solve_xavier_global_pruning_threshold,
)
from src.evaluation.reviewer_upgrades.mixed_density_proxy import combine_proxy_predictions
from src.evaluation.reviewer_upgrades.padding_bn_check import _eval_batched_padded
from src.evaluation.reviewer_upgrades.realistic_perturbations import (
    apply_ring_decimation,
    apply_viewpoint_azimuth_occlusion,
    compute_velodyne_ring_ids,
    rotate_local_y_deg,
)
from src.evaluation.reviewer_upgrades.runtime_quantization import (
    CompactedPointNetPyTorch,
    NumpyFoldedPipeline,
    compact_bn_folded_params,
    extract_bn_folded_params,
)
from src.evaluation.reviewer_upgrades.split_leakage import _nearest_frame_distance, load_kitti_scene_mapping
from src.evaluation.reviewer_upgrades.statistics_audit import (
    _mcnemar_exact,
    fit_random_seed_lmm,
    holm_bonferroni_adjust,
    run_scene_cluster_bootstrap,
)
from src.evaluation.reviewer_upgrades.vru_confusion_analysis import fit_fractional_logistic_clustered
from src.evaluation.zero_training_upgrades import DATA_LEVEL_ORDER, MODEL_LEVEL_ORDER, SEEDS
from src.models.pointnet import PointNetMinimal


def test_holm_bonferroni_monotonicity_and_bounds():
    p_vals = [0.001, 0.04, 0.02, 0.60]
    adj = holm_bonferroni_adjust(p_vals)
    # sorted order: 0.001*4=0.004, 0.02*3=0.06, 0.04*2=0.08, 0.60*1=0.60
    assert adj[0] == pytest.approx(0.004)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.60)

    # Step-down enforcement when next product is smaller than running_max
    adj2 = holm_bonferroni_adjust([0.02, 0.021])
    assert adj2[0] == pytest.approx(0.04)
    assert adj2[1] == pytest.approx(0.04)


def test_mcnemar_exact_symmetric():
    a = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    b = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=bool)
    mc = _mcnemar_exact(a, b)
    assert mc["n_base_right_cand_wrong"] == 2
    assert mc["n_base_wrong_cand_right"] == 2
    assert mc["p_exact"] == pytest.approx(1.0)


def test_balanced_lmm_recovers_random_seed_variance():
    rng = np.random.default_rng(7)
    seed_effects = {42: -0.02, 1337: 0.0, 2026: 0.02}
    records: List[Dict[str, Any]] = []
    for di, d in enumerate(DATA_LEVEL_ORDER):
        for mi, m in enumerate(MODEL_LEVEL_ORDER):
            for s in SEEDS:
                y = 0.90 + 0.01 * (3 - di) - 0.002 * mi + seed_effects[s] + float(rng.normal(0.0, 0.001))
                records.append({"data_level": d, "model_level": m, "seed": s, "macro_f1": y})

    fit = fit_random_seed_lmm(records, target_metric="macro_f1", mode="full", reml=True)
    assert fit["sigma2_u"] > fit["sigma2_e"]
    assert fit["icc"] > 0.85


def test_scene_bootstrap_output_shape_and_bounds():
    rng = np.random.default_rng(99)
    n_obj = 120
    labels = rng.integers(0, 3, size=n_obj, dtype=np.int64)
    meta = [{"scene_id": f"{i // 4:06d}"} for i in range(n_obj)]
    matched_preds = {}
    for d in DATA_LEVEL_ORDER:
        for m in MODEL_LEVEL_ORDER:
            for s in SEEDS:
                pred = labels.copy()
                flip = rng.random(n_obj) < 0.08
                pred[flip] = (pred[flip] + 1) % 3
                matched_preds[(d, m, s)] = pred

    rows = run_scene_cluster_bootstrap(matched_preds, labels, meta, n_boot=100, seed=42)
    assert len(rows) == 16
    for r in rows:
        assert 0.0 <= r["macro_f1_ci95_low"] <= r["macro_f1_mean"] <= r["macro_f1_ci95_high"] <= 1.0


def test_xavier_analytical_threshold_conservation():
    total_w = sum(d["n_weights"] for d in POINTNET_LAYER_DIMS)
    for target in (0.80, 0.50, 0.20):
        tau, surv = solve_xavier_global_pruning_threshold(target)
        assert tau > 0.0
        weighted_surv = sum(d["n_weights"] * surv[d["layer_name"]] for d in POINTNET_LAYER_DIMS) / total_w
        assert weighted_surv == pytest.approx(target, abs=1e-6)
        assert surv["conv1"] > surv["conv2"] > surv["conv3"] > surv["fc1"]
        assert surv["fc3"] > surv["fc2"] > surv["fc1"]


def test_compaction_numerical_equivalence_and_csr_fc1():
    torch.manual_seed(0)
    model = PointNetMinimal(num_classes=3).eval()
    # Force structured dead channels across conv1..fc2 + running BN stats
    with torch.no_grad():
        for bn in (model.bn1, model.bn2, model.bn3, model.bn4, model.bn5):
            bn.running_mean.normal_(0.0, 0.1)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.8, 1.2)
            bn.bias.normal_(0.0, 0.2)
        model.conv1.weight[0:20].zero_()  # some zero incoming with non-zero BN bias -> tests constant absorption!
        model.conv2.weight[:, 20:30].zero_()  # dead outgoing from conv1
        model.conv3.weight[100:500].zero_()
        model.fc1.weight[0:250].zero_()
        model.fc1.weight[:, 600:900].zero_()
        model.fc2.weight[50:150].zero_()

    weights, biases = extract_bn_folded_params(model)
    w_comp, b_comp, widths = compact_bn_folded_params(weights, biases)
    assert widths[0] < 64
    assert widths[2] < 1024
    assert widths[3] < 512
    assert widths[4] < 256

    comp_pt = CompactedPointNetPyTorch(w_comp, b_comp)
    np_dense = NumpyFoldedPipeline(weights, biases, use_csr_fc1=False)
    np_comp = NumpyFoldedPipeline(w_comp, b_comp, use_csr_fc1=False)
    np_csr = NumpyFoldedPipeline(weights, biases, use_csr_fc1=True)

    x_t = torch.randn((4, 3, 40), dtype=torch.float32)
    mask_t = torch.ones((4, 40), dtype=torch.bool)
    mask_t[0, 25:] = False
    x_t[0, :, 25:] = 0.0

    with torch.no_grad():
        ref = model(x_t, mask=mask_t).numpy()
        out_comp = comp_pt(x_t, mask=mask_t).numpy()
    assert np.max(np.abs(ref - out_comp)) < 1e-4

    # Full unpadded batch comparison with NumPy + CSR fc1
    x_full = np.random.default_rng(1).standard_normal((5, 32, 3)).astype(np.float32)
    x_full_t = torch.from_numpy(np.transpose(x_full, (0, 2, 1)))
    with torch.no_grad():
        ref_full = model(x_full_t).numpy()
    assert np.max(np.abs(ref_full - np_dense.forward_batch(x_full))) < 1e-4
    assert np.max(np.abs(ref_full - np_comp.forward_batch(x_full))) < 1e-4
    assert np.max(np.abs(ref_full - np_csr.forward_batch(x_full))) < 1e-4


def test_realistic_perturbations_geometry_properties():
    rng = np.random.default_rng(5)
    velo = rng.uniform(low=[10.0, -2.0, -1.5], high=[15.0, 2.0, 0.5], size=(200, 3)).astype(np.float32)
    loc = rng.normal(0.0, 0.5, size=(200, 3)).astype(np.float32)

    rings = compute_velodyne_ring_ids(velo)
    assert rings.min() >= 0 and rings.max() <= 63
    dec = apply_ring_decimation(loc, velo, stride=2, phase=0)
    assert 0 < dec.shape[0] < loc.shape[0]

    occ25 = apply_viewpoint_azimuth_occlusion(loc, velo, 0.25, side=0)
    occ75 = apply_viewpoint_azimuth_occlusion(loc, velo, 0.75, side=0)
    assert occ75.shape[0] <= occ25.shape[0] <= loc.shape[0]

    rot = rotate_local_y_deg(loc, 15.0)
    # Y coordinate and radial distance in XZ plane are exact invariants under Y-axis rotation
    assert np.allclose(rot[:, 1], loc[:, 1], atol=1e-5)
    assert np.allclose(np.hypot(rot[:, 0], rot[:, 2]), np.hypot(loc[:, 0], loc[:, 2]), atol=1e-5)


def test_padding_bn_invariance_with_sentinel():
    torch.manual_seed(11)
    model = PointNetMinimal(num_classes=3).eval()
    with torch.no_grad():
        for bn in (model.bn1, model.bn2, model.bn3, model.bn4, model.bn5):
            bn.running_mean.normal_(0.0, 0.2)
            bn.running_var.uniform_(0.5, 1.5)

    rng = np.random.default_rng(3)
    objs = [rng.normal(0.0, 0.5, size=(L, 3)).astype(np.float32) for L in [16, 45, 128, 17, 250, 64]]
    order = list(range(len(objs)))
    ref = _eval_batched_padded(model, objs, order, batch_size=1, pad_fill=0.0)
    shuf = _eval_batched_padded(model, objs, [3, 0, 5, 2, 1, 4], batch_size=3, pad_fill=999.0)
    assert np.max(np.abs(ref - shuf)) < 1e-5


def test_proxy_routing_combines_correctly():
    lp0 = np.array([[0.0, -5.0, -5.0], [-5.0, 0.0, -5.0]], dtype=np.float32)  # pred [0, 1]
    lp2 = np.array([[-5.0, -5.0, 0.0], [-5.0, -5.0, 0.0]], dtype=np.float32)  # pred [2, 2]
    cnts = np.array([100, 20], dtype=np.int64)
    preds = combine_proxy_predictions(lp0, lp2, cnts, policy="Routed_Hard", tau=64)
    assert list(preds) == [0, 2]


def test_nearest_frame_distance_and_real_scene_smoke():
    assert _nearest_frame_distance(15, [10, 20, 50]) == 5.0
    assert _nearest_frame_distance(10, []) == float("inf")

    map_dir = Path("data/devkit_object/mapping")
    if map_dir.is_dir():
        smap = load_kitti_scene_mapping(map_dir)
        assert len(smap) == 7481
        assert smap["000000"]["drive"] == "2011_09_28_drive_0106_sync"
        assert smap["000000"]["frame_num"] == 48

    velo_0 = Path("data/data_object_velodyne/training/velodyne/000000.bin")
    lbl_0 = Path("data/data_object_label_2/training/label_2/000000.txt")
    calib_0 = Path("data/data_object_calib/training/calib/000000.txt")
    if velo_0.is_file() and lbl_0.is_file() and calib_0.is_file():
        pts = load_velodyne(str(velo_0))
        Tr, R0 = parse_calib(str(calib_0))
        pts_rect = project_velo_to_rect(pts, Tr, R0)
        objs_a = parse_labels(str(lbl_0))
        objs_b = parse_labels_with_metadata(str(lbl_0))
        assert len(objs_a) == len(objs_b)
        for oa, ob in zip(objs_a, objs_b):
            ext_ref = extract_object_points(pts, oa, Tr, R0)
            _, ext_fast = object_box_mask(pts_rect, ob)
            assert ext_ref.shape == ext_fast.shape
            if ext_ref.shape[0] > 0:
                assert np.allclose(ext_ref, ext_fast, atol=1e-6)


def test_fractional_logistic_clustered_sandwich_and_slope():
    rng = np.random.default_rng(17)
    n_clusters = 80
    per_cl = 3
    x_cl = rng.normal(0.0, 1.0, size=n_clusters)
    clusters = np.repeat(np.arange(n_clusters), per_cl)
    x = np.repeat(x_cl, per_cl)[:, None]
    # Identical points within cluster -> clustered SE should noticeably exceed naive SE
    p = 1.0 / (1.0 + np.exp(-(-1.0 + 1.5 * x[:, 0])))
    y = np.clip(p + rng.normal(0.0, 0.05, size=len(p)), 0.0, 1.0)
    # Force exact duplicate cluster residuals
    y = np.repeat(np.mean(y.reshape(n_clusters, per_cl), axis=1), per_cl)

    coefs_cl, stats_cl = fit_fractional_logistic_clustered(x, y, clusters, ["x1"])
    coefs_uncl, _ = fit_fractional_logistic_clustered(x, y, np.arange(len(y)), ["x1"])
    c_cl = next(r for r in coefs_cl if r["feature"] == "x1")
    c_uncl = next(r for r in coefs_uncl if r["feature"] == "x1")
    assert stats_cl["n_obs"] == n_clusters * per_cl
    assert stats_cl["n_clusters"] == n_clusters
    assert c_cl["coef_log_odds"] > 0.8
    assert c_cl["se_cluster"] > c_uncl["se_cluster"] * 1.3


def test_hierarchical_trajectory_lmm_variance_and_singularity():
    rng = np.random.default_rng(11)
    # 1. Strong trajectory variance + strong seed variance -> non-singular positive variance recovery
    seed_eff = {42: -0.02, 1337: 0.0, 2026: 0.02}
    traj_eff = {(s, d): float(rng.normal(0.0, 0.01)) for s in SEEDS for d in DATA_LEVEL_ORDER}
    recs_pos: List[Dict[str, Any]] = []
    for di, d in enumerate(DATA_LEVEL_ORDER):
        for mi, m in enumerate(MODEL_LEVEL_ORDER):
            for s in SEEDS:
                y = 0.90 + 0.01 * (3 - di) - 0.002 * mi + seed_eff[s] + traj_eff[(s, d)] + float(rng.normal(0.0, 0.0005))
                recs_pos.append({"data_level": d, "model_level": m, "seed": s, "macro_f1": y})
    fit_pos = fit_hierarchical_trajectory_lmm(recs_pos, target_metric="macro_f1", mode="full", reml=True)
    assert fit_pos["sigma2_seed"] > 0.0
    assert fit_pos["sigma2_traj"] > 0.0
    assert fit_pos["is_singular"] is False

    # 2. Pure iid noise without seed or trajectory effects -> hits boundary singularity cleanly
    recs_zero: List[Dict[str, Any]] = []
    for di, d in enumerate(DATA_LEVEL_ORDER):
        for mi, m in enumerate(MODEL_LEVEL_ORDER):
            for s in SEEDS:
                # Zero variation across seeds within cell -> both variances must be 0
                y = 0.92 - 0.005 * di - 0.002 * mi
                recs_zero.append({"data_level": d, "model_level": m, "seed": s, "macro_f1": y})
    fit_zero = fit_hierarchical_trajectory_lmm(recs_zero, target_metric="macro_f1", mode="full", reml=True)
    assert fit_zero["is_singular"] is True
    assert fit_zero["icc_within_traj"] < 1e-4


def test_unconditional_metrics_empty_clouds():
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    # 2 empty predictions (-1): one Ped and one Cyc dropped
    y_pred = np.array([0, 0, 1, -1, 2, -1], dtype=np.int64)
    um = compute_unconditional_metrics(y_true, y_pred)
    assert um["uncond_accuracy"] == pytest.approx(4.0 / 6.0)
    assert um["uncond_recall_car"] == pytest.approx(1.0)
    assert um["uncond_recall_pedestrian"] == pytest.approx(0.5)
    assert um["uncond_recall_cyclist"] == pytest.approx(0.5)
    assert um["uncond_r_ped_empty"] == pytest.approx(0.5)
    assert um["uncond_r_cyc_empty"] == pytest.approx(0.5)
    # Precision on Ped = 1/1 = 1.0, Recall = 0.5 -> F1 = 2/3; Car F1 = 1.0; Cyc F1 = 2/3 -> Macro F1 = 7/9
    assert um["uncond_macro_f1"] == pytest.approx(7.0 / 9.0)


def test_physical_hdl64e_ring_detection_synthetic():
    # Build 64 sequential rings sweeping [0.05 rad, 2*pi - 0.05 rad]
    pts_list = []
    expected_rings = []
    for r in range(64):
        az = np.linspace(0.05, 2.0 * np.pi - 0.05, 40)
        x = 10.0 * np.cos(az)
        y = 10.0 * np.sin(az)
        z = np.full_like(x, 1.0 - 0.05 * r)
        pts_list.append(np.column_stack([x, y, z]))
        expected_rings.append(np.full(40, r, dtype=np.int32))
    scan = np.vstack(pts_list).astype(np.float32)
    exp = np.concatenate(expected_rings)
    rings, n_rings = extract_physical_hdl64e_rings(scan)
    assert n_rings == 64
    assert np.array_equal(rings, exp)


def test_within_layer_w0_overlap_chance_bounds():
    rng = np.random.default_rng(123)
    weights = {
        "conv1": rng.normal(size=(64, 3)).astype(np.float32),
        "conv2": rng.normal(size=(128, 64)).astype(np.float32),
        "conv3": rng.normal(size=(1024, 128)).astype(np.float32),
        "fc1": rng.normal(size=(512, 1024)).astype(np.float32),
        "fc2": rng.normal(size=(256, 512)).astype(np.float32),
        "fc3": rng.normal(size=(3, 256)).astype(np.float32),
    }
    keep_counts = {k: int(round(0.2 * v.size)) for k, v in weights.items()}
    lmask = within_layer_top_magnitude_mask(weights, keep_counts)
    for k, m in lmask.items():
        assert int(np.count_nonzero(m)) == keep_counts[k]
    gmask = top_magnitude_mask(weights, sum(keep_counts.values()))
    assert sum(int(np.count_nonzero(m)) for m in gmask.values()) == sum(keep_counts.values())

    # Compare within-layer mask vs an independent random mask of the exact same density (~0.2)
    s = 0.2
    rand_m = np.zeros_like(lmask["fc1"], dtype=bool)
    rand_idx = rng.choice(lmask["fc1"].size, size=keep_counts["fc1"], replace=False)
    rand_m.ravel()[rand_idx] = True
    jacc = float(np.count_nonzero(lmask["fc1"] & rand_m)) / float(np.count_nonzero(lmask["fc1"] | rand_m))
    expected_rand_j = s / (2.0 - s)  # 0.2 / 1.8 = 0.1111
    assert abs(jacc - expected_rand_j) < 0.01
