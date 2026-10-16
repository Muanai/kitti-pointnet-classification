"""CRISP-ML(Q) geometric feature drift monitoring via Population Stability Index (PSI)."""

from typing import Dict
import numpy as np
from src.deployment.schemas import DriftReport

# Canonical KITTI reference distribution statistics (pre-computed on training set)
# Bins for radial distance from centroid: [0.0-0.3, 0.3-0.6, 0.6-0.85, 0.85-1.0, >1.0]
_REFERENCE_RADIAL_BINS = np.array([0.0, 0.3, 0.6, 0.85, 1.0, 3.0], dtype=np.float32)
_REFERENCE_EXPECTED_PROBS = np.array([0.15, 0.35, 0.30, 0.15, 0.05], dtype=np.float32)

# Reference bounds for bounding box aspect ratios in KITTI (Car, Pedestrian, Cyclist)
_REF_ASPECT_LW_MEDIAN = 2.1
_REF_ASPECT_HW_MEDIAN = 1.2


def compute_geometric_drift(points: np.ndarray) -> DriftReport:
    """
    Computes geometric feature drift for an input point cloud against canonical
    KITTI benchmark references using Population Stability Index (PSI).
    
    Formula:
        PSI = sum((Actual_i - Expected_i) * ln(Actual_i / Expected_i))
        
    Thresholds:
        PSI < 0.10 : STABLE (No drift detected)
        0.10 <= PSI < 0.25 : MODERATE (Minor distributional shift)
        PSI >= 0.25 : SIGNIFICANT (Severe anomaly or out-of-distribution shape)
    """
    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)
    if n == 0:
        return DriftReport(psi_score=0.0, status="STABLE", metric_details={})
        
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    distances = np.linalg.norm(centered, axis=1)
    
    # 1. Radial distance distribution
    # Normalize by 90th percentile to handle scale variance
    p90 = float(np.percentile(distances, 90)) if n > 1 else 1.0
    safe_scale = max(p90, 1e-5)
    scaled_dists = distances / safe_scale
    
    counts, _ = np.histogram(scaled_dists, bins=_REFERENCE_RADIAL_BINS)
    actual_probs = (counts + 1e-4) / np.sum(counts + 1e-4)
    expected_probs = _REFERENCE_EXPECTED_PROBS
    
    # Calculate radial PSI
    radial_psi = float(np.sum((actual_probs - expected_probs) * np.log(actual_probs / expected_probs)))
    
    # 2. Aspect Ratio Anomaly Penalty
    min_xyz = np.min(pts, axis=0)
    max_xyz = np.max(pts, axis=0)
    spans = np.maximum(max_xyz - min_xyz, 1e-5)
    
    aspect_lw = float(spans[0] / spans[1])
    aspect_hw = float(spans[2] / spans[1])
    
    # Penalty if aspect ratio is radically divergent from vehicle/human bounds (e.g. > 15:1)
    aspect_penalty = 0.0
    if aspect_lw > 10.0 or aspect_lw < 0.1:
        aspect_penalty += 0.35
    if aspect_hw > 10.0 or aspect_hw < 0.1:
        aspect_penalty += 0.35
        
    total_psi = max(0.0, radial_psi + aspect_penalty)
    
    if total_psi < 0.10:
        status = "STABLE"
    elif total_psi < 0.25:
        status = "MODERATE"
    else:
        status = "SIGNIFICANT"
        
    details: Dict[str, float] = {
        "radial_psi": round(radial_psi, 4),
        "aspect_ratio_lw": round(aspect_lw, 3),
        "aspect_ratio_hw": round(aspect_hw, 3),
        "mean_radius": round(float(np.mean(distances)), 3),
        "std_radius": round(float(np.std(distances)), 3),
    }
    
    return DriftReport(
        psi_score=round(total_psi, 4),
        status=status,
        metric_details=details
    )
