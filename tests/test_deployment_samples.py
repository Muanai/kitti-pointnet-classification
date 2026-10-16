import numpy as np
import pytest
from src.deployment.samples import (
    normalize_to_unit_sphere,
    get_curated_samples,
    get_sample_by_id,
    parse_custom_points,
)

def test_unit_sphere_normalization_standard():
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float32)
    norm = normalize_to_unit_sphere(pts)
    assert np.allclose(norm.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-5)
    max_dist = np.max(np.linalg.norm(norm, axis=1))
    assert np.isclose(max_dist, 1.0, atol=1e-5)

def test_unit_sphere_normalization_flat_or_zero_spread():
    pts = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    norm = normalize_to_unit_sphere(pts)
    assert norm.shape == (2, 3)
    assert not np.isnan(norm).any()

def test_curated_samples_listing():
    samples = get_curated_samples()
    assert len(samples) >= 3
    classes = {s.class_name for s in samples}
    assert {"Car", "Pedestrian", "Cyclist"}.issubset(classes)
    for s in samples:
        assert s.point_count >= 16

def test_get_sample_by_id_valid():
    sample = get_sample_by_id("car_dense_01")
    assert sample.id == "car_dense_01"
    assert sample.class_name == "Car"
    assert len(sample.points) >= 16

def test_get_sample_by_id_not_found():
    with pytest.raises(KeyError):
        get_sample_by_id("unknown_id_999")

def test_parse_custom_points_valid():
    raw = np.random.randn(30, 3).astype(np.float32)
    detail = parse_custom_points(raw)
    assert detail.id.startswith("custom_")
    assert detail.raw_points == 30
    assert len(detail.points) == 30

def test_parse_custom_points_insufficient_points():
    raw = np.random.randn(10, 3).astype(np.float32)
    with pytest.raises(ValueError, match="16"):
        parse_custom_points(raw)
