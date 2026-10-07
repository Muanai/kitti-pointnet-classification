from models.pointnet import PointNetMinimal
from models.pruning import apply_global_magnitude_pruning, rewind_weights
from training.trainer import train_one_epoch, evaluate_model


def test_trainer_functions_defined():
    assert train_one_epoch is not None
    assert evaluate_model is not None


def test_full_micro_lifecycle_if_torch_available():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        device = torch.device("cpu")
        model = PointNetMinimal(num_classes=3).to(device)
        w0 = {k: v.clone() for k, v in model.state_dict().items()}

        # Synthetic micro dataset (12 samples, 3 channels, 128 points)
        x = torch.randn(12, 3, 128)
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
        loader = DataLoader(TensorDataset(x, y), batch_size=4)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.NLLLoss()

        # 1. Train 1 epoch
        loss, f1 = train_one_epoch(model, loader, optimizer, criterion, device)
        assert loss > 0
        assert 0.0 <= f1 <= 1.0

        # 2. Prune 20%
        apply_global_magnitude_pruning(model, prune_ratio=0.2)
        rewind_weights(model, w0)

        # 3. Evaluate pruned model with explicit criterion
        metrics = evaluate_model(model, loader, device, criterion=criterion)
        assert "loss" in metrics
        assert metrics["loss"] > 0
        assert "macro_f1" in metrics
        assert "r_ped_to_cyc" in metrics
        assert "r_cyc_to_ped" in metrics

        # 4. Evaluate with criterion=None (should default to NLLLoss and still return valid loss)
        metrics_default = evaluate_model(model, loader, device, criterion=None)
        assert "loss" in metrics_default
        assert metrics_default["loss"] > 0
    except ImportError:
        pass
