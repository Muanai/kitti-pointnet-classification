import unittest
from models.pruning import (
    get_prunable_parameters,
    apply_global_magnitude_pruning,
    apply_cumulative_magnitude_pruning,
    rewind_weights,
    compute_active_parameter_ratio,
    get_model_sparsity,
)
from models.pointnet import PointNetMinimal

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TestPruning(unittest.TestCase):

    def test_pruning_functions_defined(self):
        self.assertIsNotNone(get_prunable_parameters)
        self.assertIsNotNone(apply_global_magnitude_pruning)
        self.assertIsNotNone(apply_cumulative_magnitude_pruning)
        self.assertIsNotNone(rewind_weights)
        self.assertIsNotNone(compute_active_parameter_ratio)
        self.assertIsNotNone(get_model_sparsity)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for IMP testing")
    def test_progressive_imp_accumulates_masks_correctly(self):
        model = PointNetMinimal(num_classes=3)
        w0 = {k: v.clone() for k, v in model.state_dict().items()}

        # Baseline: 0% sparse (100% remaining)
        self.assertAlmostEqual(get_model_sparsity(model), 0.0, delta=0.01)

        # Round 1: Prune 20% of smallest weights (80% remaining -> 20% sparse)
        apply_cumulative_magnitude_pruning(model, prune_ratio_from_remaining=0.20)
        rewind_weights(model, w0)
        sparsity_r1 = get_model_sparsity(model)
        self.assertAlmostEqual(sparsity_r1, 0.20, delta=0.02)

        # Round 2: Prune 37.5% from surviving active weights (50% remaining -> 50% sparse)
        apply_cumulative_magnitude_pruning(model, prune_ratio_from_remaining=0.375)
        rewind_weights(model, w0)
        sparsity_r2 = get_model_sparsity(model)
        self.assertAlmostEqual(sparsity_r2, 0.50, delta=0.02)

        # Round 3: Prune 60.0% from surviving active weights (20% remaining -> 80% sparse)
        apply_cumulative_magnitude_pruning(model, prune_ratio_from_remaining=0.60)
        rewind_weights(model, w0)
        sparsity_r3 = get_model_sparsity(model)
        self.assertAlmostEqual(sparsity_r3, 0.80, delta=0.02)


if __name__ == "__main__":
    unittest.main()
