import numpy as np
from data.fps import farthest_point_sample


def _fake_loader(points_bn3, labels):
    # Mimics KittiPointDataset output: (B, 3, N) batches
    pts = np.transpose(points_bn3, (0, 2, 1))
    return [(torch.from_numpy(pts[:2]), torch.tensor(labels[:2])),
            (torch.from_numpy(pts[2:]), torch.tensor(labels[2:]))]


try:
    import torch
    from data.dataset import build_gpu_cached_loader
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def test_cached_loader_matches_numpy_fps_and_shapes():
    if not _HAS_TORCH:
        return

    rng = np.random.default_rng(0)
    raw = rng.standard_normal((3, 64, 3)).astype(np.float32)
    labels = [0, 1, 2]

    loader = build_gpu_cached_loader(
        _fake_loader(raw, labels), target_num_points=16, device="cpu",
        batch_size=2, shuffle=False, fps_chunk_size=2,
    )

    assert len(loader) == 2
    assert loader.dataset.num_points == 16

    batches = list(loader)
    pts = torch.cat([b[0] for b in batches]).numpy()
    lbl = torch.cat([b[1] for b in batches]).numpy()

    assert pts.shape == (3, 3, 16)
    assert lbl.tolist() == labels
    for i in range(3):
        expected = farthest_point_sample(raw[i], 16).T  # (3, 16)
        assert np.allclose(pts[i], expected, atol=1e-6)


def test_cached_loader_shuffle_keeps_pairs():
    if not _HAS_TORCH:
        return

    rng = np.random.default_rng(1)
    raw = rng.standard_normal((3, 32, 3)).astype(np.float32)
    labels = [0, 1, 2]

    loader = build_gpu_cached_loader(
        _fake_loader(raw, labels), target_num_points=8, device="cpu",
        batch_size=3, shuffle=True,
    )
    pts, lbl = next(iter(loader))
    for j in range(3):
        expected = farthest_point_sample(raw[int(lbl[j])], 8).T
        assert np.allclose(pts[j].numpy(), expected, atol=1e-6)
