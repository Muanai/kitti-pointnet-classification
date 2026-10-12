import os
import copy
import numpy as np
from typing import Dict, Tuple, Optional
from evaluation.metrics import (
    compute_classification_metrics,
    compute_vru_misclassifications,
    compute_confusion_matrix,
)

from data.fps import farthest_point_sample_torch

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    target_num_points: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Train model for one epoch with optional GPU batch FPS downsampling.

    Returns:
        Tuple of (mean_loss, macro_f1).
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for train_one_epoch.")

    if target_num_points is None:
        target_num_points = getattr(getattr(dataloader, "dataset", None), "num_points", None)

    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch_item in dataloader:
        if len(batch_item) == 3:
            points, labels, mask = batch_item
            mask = mask.to(device)
        else:
            points, labels = batch_item
            mask = None

        points = points.to(device)
        labels = labels.to(device)

        # Batch FPS on GPU if target_num_points < current points
        if target_num_points is not None and points.size(-1) > target_num_points:
            pts_t = points.transpose(1, 2).contiguous()
            pts_sampled = farthest_point_sample_torch(pts_t, target_num_points)
            points = pts_sampled.transpose(1, 2).contiguous()
            mask = None

        optimizer.zero_grad()
        outputs = model(points, mask=mask)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * points.size(0)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    total_samples = len(all_labels)
    mean_loss = total_loss / total_samples if total_samples > 0 else 0.0

    metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
    return mean_loss, metrics["macro_f1"]


def evaluate_model(
    model,
    dataloader,
    device,
    criterion=None,
    target_num_points: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate model on a dataloader (validation or test set) with optional GPU batch FPS.

    Returns:
        Dictionary containing loss, accuracy, macro F1, per-class recall,
        and VRU misclassification rates (r_ped_to_cyc, r_cyc_to_ped).
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for evaluate_model.")

    if criterion is None:
        criterion = nn.NLLLoss()

    if target_num_points is None:
        target_num_points = getattr(getattr(dataloader, "dataset", None), "num_points", None)

    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_item in dataloader:
            if len(batch_item) == 3:
                points, labels, mask = batch_item
                mask = mask.to(device)
            else:
                points, labels = batch_item
                mask = None

            points = points.to(device)
            labels = labels.to(device)

            if target_num_points is not None and points.size(-1) > target_num_points:
                pts_t = points.transpose(1, 2).contiguous()
                pts_sampled = farthest_point_sample_torch(pts_t, target_num_points)
                points = pts_sampled.transpose(1, 2).contiguous()
                mask = None

            outputs = model(points, mask=mask)
            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item() * points.size(0)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    total_samples = len(y_true)

    metrics = compute_classification_metrics(y_true, y_pred)
    vru_metrics = compute_vru_misclassifications(y_true, y_pred)
    metrics.update(vru_metrics)

    if criterion is not None and total_samples > 0:
        metrics["loss"] = float(total_loss / total_samples)

    return metrics


class PointNetTrainer:
    """
    Standardized trainer for PointNet Double Sparsity experiments.
    Supports Adam optimizer, exponential learning rate decay, checkpointing W0,
    and best validation loss checkpoint saving.
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device,
        target_num_points: Optional[int] = None,
        learning_rate: float = 0.001,
        lr_decay_factor: float = 0.7,
        lr_decay_step: int = 20,
        checkpoint_dir: str = "checkpoints",
    ):
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for PointNetTrainer.")

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.target_num_points = target_num_points
        if self.target_num_points is None:
            self.target_num_points = getattr(getattr(train_loader, "dataset", None), "num_points", None)

        self.criterion = nn.NLLLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=lr_decay_step,
            gamma=lr_decay_factor
        )

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        # Checkpoint initial weights W0
        self.w0_state = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}

    def save_w0(self, filename: str = "w0_initial.pt"):
        """Save initial weights W0 for weight rewinding."""
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(self.w0_state, path)
        return path

    def fit(self, num_epochs: int = 100, save_best_name: str = "best_model.pt") -> Dict[str, list]:
        """
        Execute full training loop across num_epochs.
        Returns training history dictionary.
        """
        history = {
            "train_loss": [],
            "train_f1": [],
            "val_loss": [],
            "val_f1": [],
        }

        best_val_loss = float("inf")
        best_checkpoint_path = os.path.join(self.checkpoint_dir, save_best_name)

        for epoch in range(num_epochs):
            train_loss, train_f1 = train_one_epoch(
                self.model,
                self.train_loader,
                self.optimizer,
                self.criterion,
                self.device,
                target_num_points=self.target_num_points,
            )
            val_metrics = evaluate_model(
                self.model,
                self.val_loader,
                self.device,
                criterion=self.criterion,
                target_num_points=self.target_num_points,
            )
            self.scheduler.step()

            val_loss = val_metrics.get("loss", 0.0)
            val_f1 = val_metrics.get("macro_f1", 0.0)

            history["train_loss"].append(train_loss)
            history["train_f1"].append(train_f1)
            history["val_loss"].append(val_loss)
            history["val_f1"].append(val_f1)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), best_checkpoint_path)

        return history
