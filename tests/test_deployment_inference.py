import numpy as np
import torch
import pytest
from src.models.pointnet import PointNetMinimal
from src.deployment.inference import subsample_points_fps, predict_and_extract_critical_points

def test_fps_sparsity_cutoffs():
    pts = np.random.randn(100, 3).astype(np.float32)
    # 100% is 100
    p100 = subsample_points_fps(pts, 1.0)
    assert len(p100) == 100
    # 50% of 100 is 50
    p50 = subsample_points_fps(pts, 0.5)
    assert len(p50) == 50
    # 25% of 100 is 25
    p25 = subsample_points_fps(pts, 0.25)
    assert len(p25) == 25
    # 12.5% of 100 is max(16, 13) = 16 (ADR-09 threshold)
    p12 = subsample_points_fps(pts, 0.125)
    assert len(p12) == 16

def test_fps_no_duplicate_points():
    pts = np.random.randn(80, 3).astype(np.float32)
    p50 = subsample_points_fps(pts, 0.5)
    # Verify all returned points are unique rows from original pts
    assert len(p50) == 40
    # Check pairwise uniqueness
    unique_count = len(np.unique(p50, axis=0))
    assert unique_count == 40

def test_critical_points_extraction():
    model = PointNetMinimal(num_classes=3)
    pts = np.random.randn(32, 3).astype(np.float32)
    pred_idx, conf, probs, critical_indices, latency = predict_and_extract_critical_points(model, pts, device="cpu")
    
    assert pred_idx in [0, 1, 2]
    assert 0.0 <= conf <= 1.0
    assert len(probs) == 3
    assert {"Car", "Pedestrian", "Cyclist"} == set(probs.keys())
    assert np.isclose(sum(probs.values()), 1.0, atol=1e-4)
    
    assert len(critical_indices) > 0
    # Review Focus check: argmax indices strictly within [0, N_r - 1]
    assert all(0 <= idx < 32 for idx in critical_indices)
    assert latency > 0.0
