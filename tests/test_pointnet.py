import unittest
from models.pointnet import PointNetMinimal

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TestPointNet(unittest.TestCase):

    def test_pointnet_module_definition(self):
        self.assertIsNotNone(PointNetMinimal)
        model = PointNetMinimal(num_classes=3)
        self.assertEqual(model.num_classes, 3)

    def test_pointnet_forward_signature_accepts_mask(self):
        model = PointNetMinimal(num_classes=3)
        # Calling forward with mask keyword argument should not raise TypeError
        if not _HAS_TORCH:
            with self.assertRaises(ImportError):
                model.forward(None, mask=None)
        else:
            model.eval()
            x = torch.randn(2, 3, 4)
            mask = torch.ones(2, 4, dtype=torch.bool)
            out = model(x, mask=mask)
            self.assertEqual(out.shape, (2, 3))

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for PointNet forward tests")
    def test_pointnet_forward_shapes_and_invariance(self):
        model = PointNetMinimal(num_classes=3)
        model.eval()

        for N in [1024, 512, 256, 128]:
            x = torch.randn(2, 3, N)
            out = model(x)
            self.assertEqual(out.shape, (2, 3))

        x = torch.randn(1, 3, 256)
        perm = torch.randperm(256)
        x_perm = x[:, :, perm]

        with torch.no_grad():
            out_orig = model(x)
            out_perm = model(x_perm)

        self.assertTrue(torch.allclose(out_orig, out_perm, atol=1e-4))

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for PointNet masked tests")
    def test_pointnet_masked_forward_ignores_padded_points(self):
        torch.manual_seed(42)
        model = PointNetMinimal(num_classes=3)
        model.eval()

        # 1 sample with 2 real points and 3 padded points
        x = torch.randn(1, 3, 5)
        mask = torch.tensor([[True, True, False, False, False]], dtype=torch.bool)

        # Set padded points to extreme values (1000.0) that would otherwise dominate max-pool
        x_tampered = x.clone()
        x_tampered[:, :, 2:] = 1000.0

        with torch.no_grad():
            out_normal = model(x[:, :, :2])  # Fed only the 2 real points
            out_masked = model(x_tampered, mask=mask)  # Fed 5 points with boolean mask

        # Padded points with mask must have zero effect on pooled output
        self.assertTrue(torch.allclose(out_normal, out_masked, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
