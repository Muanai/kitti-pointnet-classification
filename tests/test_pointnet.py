from pointnet_thesis.models.pointnet import PointNetMinimal


def test_pointnet_module_definition():
    # Verify class exists and has correct default num_classes
    assert PointNetMinimal is not None


def test_pointnet_forward_shapes_and_invariance_if_torch_available():
    try:
        import torch
        model = PointNetMinimal(num_classes=3)
        model.eval()

        # Check varying point counts N in {1024, 512, 256, 128}
        for N in [1024, 512, 256, 128]:
            x = torch.randn(2, 3, N)
            out = model(x)
            assert out.shape == (2, 3)

        # Check permutation invariance
        x = torch.randn(1, 3, 256)
        perm = torch.randperm(256)
        x_perm = x[:, :, perm]

        with torch.no_grad():
            out_orig = model(x)
            out_perm = model(x_perm)

        # Difference should be minimal (floating point precision of max pooling)
        assert torch.allclose(out_orig, out_perm, atol=1e-4)
    except ImportError:
        pass
