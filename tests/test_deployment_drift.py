import numpy as np
import pytest
from src.deployment.drift import compute_geometric_drift
from src.deployment.schemas import DriftReport

def test_geometric_drift_normal_shape():
    # Normal compact point distribution matching KITTI object scale
    pts = np.random.randn(64, 3).astype(np.float32)
    report = compute_geometric_drift(pts)
    assert isinstance(report, DriftReport)
    assert report.psi_score >= 0.0
    assert report.status in ["STABLE", "MODERATE", "SIGNIFICANT"]
    assert report.metric_details is not None
    assert "aspect_ratio_lw" in report.metric_details

def test_geometric_drift_extreme_outlier():
    # Artificially stretched point cloud (aspect ratio 50:1, huge drift)
    x = np.linspace(-50.0, 50.0, 50).astype(np.float32)
    y = np.zeros(50, dtype=np.float32)
    z = np.zeros(50, dtype=np.float32)
    pts = np.column_stack([x, y, z])
    
    report = compute_geometric_drift(pts)
    assert report.psi_score > 0.20
    assert report.status in ["MODERATE", "SIGNIFICANT"]

def test_geometric_drift_zero_spread_safety():
    pts = np.ones((20, 3), dtype=np.float32)
    report = compute_geometric_drift(pts)
    assert not np.isnan(report.psi_score)
    assert report.status in ["STABLE", "MODERATE", "SIGNIFICANT"]
