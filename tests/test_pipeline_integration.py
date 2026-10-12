import unittest
from models.pointnet import PointNetMinimal
from models.pruning import apply_global_magnitude_pruning, rewind_weights
from training.trainer import train_one_epoch, evaluate_model, PointNetTrainer

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TestPipelineIntegration(unittest.TestCase):

    def test_trainer_functions_defined(self):
        self.assertIsNotNone(train_one_epoch)
        self.assertIsNotNone(evaluate_model)
        self.assertIsNotNone(PointNetTrainer)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for pipeline integration tests")
    def test_full_micro_lifecycle_2tuple_batches(self):
        device = torch.device("cpu")
        model = PointNetMinimal(num_classes=3).to(device)
        w0 = {k: v.clone() for k, v in model.state_dict().items()}

        x = torch.randn(12, 3, 128)
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
        loader = DataLoader(TensorDataset(x, y), batch_size=4)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.NLLLoss()

        loss, f1 = train_one_epoch(model, loader, optimizer, criterion, device)
        self.assertGreater(loss, 0.0)
        self.assertTrue(0.0 <= f1 <= 1.0)

        apply_global_magnitude_pruning(model, prune_ratio=0.2)
        rewind_weights(model, w0)

        metrics = evaluate_model(model, loader, device, criterion=criterion)
        self.assertIn("loss", metrics)
        self.assertGreater(metrics["loss"], 0.0)
        self.assertIn("macro_f1", metrics)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch required for pipeline integration tests")
    def test_training_and_evaluation_with_masked_batches(self):
        device = torch.device("cpu")
        model = PointNetMinimal(num_classes=3).to(device)

        # 3-tuple dataset: points (8, 3, 20), labels (8,), mask (8, 20)
        points = torch.randn(8, 3, 20)
        labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
        mask = torch.ones(8, 20, dtype=torch.bool)
        mask[:, 15:] = False  # 5 padded dummy points per sample

        loader = DataLoader(TensorDataset(points, labels, mask), batch_size=4)

        trainer = PointNetTrainer(model=model, train_loader=loader, val_loader=loader, device=device)
        history = trainer.fit(num_epochs=1)

        self.assertEqual(len(history["train_loss"]), 1)
        self.assertGreater(history["train_loss"][0], 0.0)

        metrics = evaluate_model(model, loader, device=device)
        self.assertGreater(metrics["loss"], 0.0)
        self.assertIn("macro_f1", metrics)


if __name__ == "__main__":
    unittest.main()
