"""Curated KITTI sample repository and geometric preprocessing."""

import uuid
from typing import List, Dict, Optional
import numpy as np

from src.deployment.schemas import SampleMetadata, SampleDetail

def normalize_to_unit_sphere(points: np.ndarray) -> np.ndarray:
    """
    Normalizes point cloud to unit sphere [-1, 1] centered at coordinate centroid.
    Safeguards against zero-spread/collinear points using an epsilon floor.
    """
    if len(points) == 0:
        return points
    
    pts = points.astype(np.float32)
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    
    distances = np.linalg.norm(centered, axis=1)
    max_distance = float(np.max(distances)) if len(distances) > 0 else 1.0
    
    if max_distance < 1e-7:
        return centered
    
    return centered / max_distance


def _generate_synthetic_car_points(n_points: int, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    # Box shape with car-like proportions: L=4.0, W=1.8, H=1.4
    x = rng.uniform(-2.0, 2.0, n_points)
    y = rng.uniform(-0.9, 0.9, n_points)
    z = rng.uniform(-0.7, 0.7, n_points)
    # Cabin roof concentration
    roof_mask = rng.rand(n_points) > 0.6
    x[roof_mask] = rng.uniform(-0.8, 0.8, np.sum(roof_mask))
    z[roof_mask] = rng.uniform(0.1, 0.7, np.sum(roof_mask))
    return np.column_stack([x, y, z]).astype(np.float32)


def _generate_synthetic_pedestrian_points(n_points: int, seed: int = 1337) -> np.ndarray:
    rng = np.random.RandomState(seed)
    # Slender vertical cylinder shape: H=1.75, W=0.6, L=0.6
    z = rng.uniform(-0.85, 0.85, n_points)
    theta = rng.uniform(0, 2 * np.pi, n_points)
    r = rng.uniform(0.1, 0.3, n_points)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y, z]).astype(np.float32)


def _generate_synthetic_cyclist_points(n_points: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.RandomState(seed)
    # Hybrid geometry: lower bicycle frame (L=1.8, H=0.8, W=0.4) + upper torso (H=0.8, W=0.5)
    lower_pts = int(n_points * 0.55)
    upper_pts = n_points - lower_pts
    
    x1 = rng.uniform(-0.9, 0.9, lower_pts)
    y1 = rng.uniform(-0.2, 0.2, lower_pts)
    z1 = rng.uniform(-0.7, 0.0, lower_pts)
    
    x2 = rng.uniform(-0.4, 0.4, upper_pts)
    y2 = rng.uniform(-0.25, 0.25, upper_pts)
    z2 = rng.uniform(0.0, 0.7, upper_pts)
    
    pts = np.vstack([np.column_stack([x1, y1, z1]), np.column_stack([x2, y2, z2])])
    return pts.astype(np.float32)


# Pre-computed curated archetypes ensuring physical point counts >= 16 (ADR-09)
_PRESET_REGISTRY: Dict[str, SampleDetail] = {}

def _init_presets():
    if _PRESET_REGISTRY:
        return
    
    presets = [
        ("car_dense_01", "Car", 148, [4.2, 1.8, 1.4], _generate_synthetic_car_points(148, seed=42)),
        ("car_sparse_02", "Car", 45, [4.0, 1.7, 1.3], _generate_synthetic_car_points(45, seed=101)),
        ("pedestrian_normal_01", "Pedestrian", 82, [0.65, 0.60, 1.75], _generate_synthetic_pedestrian_points(82, seed=1337)),
        ("pedestrian_sparse_02", "Pedestrian", 28, [0.60, 0.55, 1.70], _generate_synthetic_pedestrian_points(28, seed=202)),
        ("cyclist_hybrid_01", "Cyclist", 94, [1.75, 0.65, 1.45], _generate_synthetic_cyclist_points(94, seed=2026)),
        ("cyclist_sparse_02", "Cyclist", 38, [1.70, 0.60, 1.40], _generate_synthetic_cyclist_points(38, seed=303)),
    ]
    
    for pid, cname, count, dims, raw_pts in presets:
        norm_pts = normalize_to_unit_sphere(raw_pts)
        _PRESET_REGISTRY[pid] = SampleDetail(
            id=pid,
            class_name=cname,
            raw_points=count,
            points=norm_pts.tolist(),
            dimensions=dims
        )

_init_presets()


def get_curated_samples() -> List[SampleMetadata]:
    """Returns list of curated test objects with class and geometric metadata."""
    _init_presets()
    return [
        SampleMetadata(
            id=detail.id,
            class_name=detail.class_name,
            point_count=detail.raw_points,
            dimensions=detail.dimensions or [1.0, 1.0, 1.0]
        )
        for detail in _PRESET_REGISTRY.values()
    ]


def get_sample_by_id(sample_id: str) -> SampleDetail:
    """Retrieves normalized coordinates and detail for given sample ID."""
    _init_presets()
    if sample_id not in _PRESET_REGISTRY:
        raise KeyError(f"Sample with ID '{sample_id}' not found in registry.")
    return _PRESET_REGISTRY[sample_id]


def parse_custom_points(points_raw: np.ndarray) -> SampleDetail:
    """
    Parses and validates user-uploaded point cloud array.
    Enforces shape (N, 3) and ADR-09 threshold N >= 16.
    """
    arr = np.asarray(points_raw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D point cloud array, got ndim={arr.ndim}")
    
    if arr.shape[1] != 3:
        if arr.shape[0] == 3 and arr.shape[1] > 3:
            arr = arr.T
        else:
            raise ValueError(f"Expected (N, 3) coordinates, got shape={arr.shape}")
            
    n_points = arr.shape[0]
    if n_points < 16:
        raise ValueError(
            f"Object contains only {n_points} points. Minimum required points for "
            "physical spatial evaluation is 16 (ADR-09)."
        )
        
    norm_pts = normalize_to_unit_sphere(arr)
    custom_id = f"custom_{uuid.uuid4().hex[:8]}"
    
    # Estimate rough bounding box dimensions
    mins = np.min(arr, axis=0)
    maxs = np.max(arr, axis=0)
    dims = (maxs - mins).tolist()
    
    detail = SampleDetail(
        id=custom_id,
        class_name="Unknown (Custom Upload)",
        raw_points=n_points,
        points=norm_pts.tolist(),
        dimensions=dims
    )
    # Register in cache
    _PRESET_REGISTRY[custom_id] = detail
    return detail
