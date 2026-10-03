import numpy as np
from pointnet_thesis.data.fps import farthest_point_sample, farthest_point_sample_torch


def test_fps_numpy_basic_properties():
    # 100 points along line from 0 to 99
    points = np.zeros((100, 3), dtype=np.float32)
    points[:, 0] = np.arange(100, dtype=np.float32)

    sampled = farthest_point_sample(points, num_points=10)
    assert sampled.shape == (10, 3)

    # First point is index 0 (x=0)
    assert sampled[0, 0] == 0.0
    # Second point should be the farthest point (x=99)
    assert 99.0 in sampled[:, 0]


def test_fps_numpy_underflow_handling():
    # If input has fewer points than requested num_points (e.g. 50 < 128)
    points = np.random.randn(50, 3).astype(np.float32)
    sampled = farthest_point_sample(points, num_points=128)
    assert sampled.shape == (128, 3)


def test_fps_numpy_exact_points():
    # If input already has exact num_points
    points = np.random.randn(256, 3).astype(np.float32)
    sampled = farthest_point_sample(points, num_points=256)
    assert sampled.shape == (256, 3)


def test_fps_torch_batch_if_available():
    try:
        import torch
        pts = torch.rand(2, 200, 3)
        out = farthest_point_sample_torch(pts, num_points=64)
        assert out.shape == (2, 64, 3)
    except ImportError:
        pass
