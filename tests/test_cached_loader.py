import unittest
import numpy as np
from data.fps import farthest_point_sample
from data.dataset import collate_dynamic_point_cloud

try:
    import torch
    from data.dataset import build_gpu_cached_loader, GPUCachedLoader
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def _fake_loader(points_bn3, labels):
    # Mimics dynamic batch output with mask
    pts = np.transpose(points_bn3, (0, 2, 1))
    t_pts = torch.from_numpy(pts)
    t_lbl = torch.tensor(labels)
    t_mask = torch.ones(len(labels), points_bn3.shape[1], dtype=torch.bool)
    return [(t_pts[:2], t_lbl[:2], t_mask[:2]),
            (t_pts[2:], t_lbl[2:], t_mask[2:])]


class TestCachedLoader(unittest.TestCase):

    def test_collate_dynamic_point_cloud_and_percentage_sampling(self):
        # Sample 1 has 20 points, Sample 2 has 30 points
        if not _HAS_TORCH:
            # Test pure numpy/list behavior if torch not available
            s1 = (np.random.randn(3, 20).astype(np.float32), 0)
            s2 = (np.random.randn(3, 30).astype(np.float32), 1)
        else:
            s1 = (torch.randn(3, 20), torch.tensor(0))
            s2 = (torch.randn(3, 30), torch.tensor(1))

        points, labels, mask = collate_dynamic_point_cloud([s1, s2])

        # Batch padded to max points (30)
        self.assertEqual(points.shape, (2, 3, 30))
        self.assertEqual(mask.shape, (2, 30))
        # First sample: 20 real points, 10 padded points
        if _HAS_TORCH:
            self.assertTrue(mask[0, :20].all())
            self.assertFalse(mask[0, 20:].any())
            self.assertTrue(mask[1, :].all())
            self.assertEqual(labels.tolist(), [0, 1])
        else:
            self.assertTrue(bool(np.all(mask[0, :20])))
            self.assertFalse(bool(np.any(mask[0, 20:])))
            self.assertTrue(bool(np.all(mask[1, :])))
            self.assertEqual(list(labels), [0, 1])

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for cached loader test")
    def test_cached_loader_matches_numpy_fps_and_shapes(self):
        rng = np.random.default_rng(0)
        raw = rng.standard_normal((3, 64, 3)).astype(np.float32)
        labels = [0, 1, 2]

        loader = build_gpu_cached_loader(
            _fake_loader(raw, labels), target_num_points=16, device="cpu",
            batch_size=2, shuffle=False, fps_chunk_size=2,
        )

        self.assertEqual(len(loader), 2)
        self.assertEqual(loader.dataset.num_points, 16)

        batches = list(loader)
        pts = torch.cat([b[0] for b in batches]).numpy()
        lbl = torch.cat([b[1] for b in batches]).numpy()
        msk = torch.cat([b[2] for b in batches]).numpy()

        self.assertEqual(pts.shape, (3, 3, 16))
        self.assertEqual(msk.shape, (3, 16))
        self.assertEqual(lbl.tolist(), labels)
        for i in range(3):
            expected = farthest_point_sample(raw[i], 16).T  # (3, 16)
            self.assertTrue(np.allclose(pts[i], expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
