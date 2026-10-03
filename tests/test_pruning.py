from pointnet_thesis.models.pruning import (
    get_prunable_parameters,
    apply_global_magnitude_pruning,
    rewind_weights,
    compute_active_parameter_ratio,
)
from pointnet_thesis.models.pointnet import PointNetMinimal


def test_pruning_functions_defined():
    assert get_prunable_parameters is not None
    assert apply_global_magnitude_pruning is not None
    assert rewind_weights is not None
    assert compute_active_parameter_ratio is not None


def test_pruning_and_rewinding_if_torch_available():
    try:
        import torch
        import copy

        model = PointNetMinimal(num_classes=3)
        w0_state = {k: v.clone() for k, v in model.state_dict().items()}

        prunable = get_prunable_parameters(model)
        # Should include conv1, conv2, conv3, fc1, fc2, fc3 weights (6 weight tensors)
        assert len(prunable) == 6

        # Check initial active ratio is 1.0 (100%)
        initial_ratio = compute_active_parameter_ratio(model)
        assert abs(initial_ratio - 1.0) < 1e-4

        # Prune 50% of weights (target remaining M = 0.5)
        apply_global_magnitude_pruning(model, prune_ratio=0.5)
        active_ratio = compute_active_parameter_ratio(model)
        assert abs(active_ratio - 0.5) < 0.01

        # Simulate model parameter drift as if trained
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)

        # Rewind active weights back to initial state W0
        rewind_weights(model, w0_state)

        # Verify active ratio remains 0.5 after rewinding
        rewound_ratio = compute_active_parameter_ratio(model)
        assert abs(rewound_ratio - 0.5) < 0.01

        # Forward pass on pruned & rewound model must produce valid tensor
        x = torch.randn(2, 3, 128)
        out = model(x)
        assert out.shape == (2, 3)
    except ImportError:
        pass
