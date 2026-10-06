import os
import numpy as np
from typing import List, Tuple, Optional
from .split import load_split
from .fps import farthest_point_sample

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    Dataset = object
    DataLoader = None


class KittiPointDataset(Dataset):
    """
    PyTorch Dataset for KITTI 3D object classification.
    Loads isolated 3D point cloud clusters, applies unit-sphere spatial normalization,
    and performs dynamic runtime Farthest Point Sampling (FPS) down to N points.
    """

    def __init__(
        self,
        split_file: str,
        data_dir: str,
        num_points: int = 1024,
        apply_fps: bool = True,
        classes: Optional[List[str]] = None,
    ):
        """
        Args:
            split_file: Path to manifest text file (e.g., train.txt or test.txt).
            data_dir: Root directory containing object .npy files.
            num_points: Target point count N in {1024, 512, 256, 128}.
            apply_fps: Whether to apply Farthest Point Sampling when num_points < 1024.
            classes: List of class category names.
        """
        self.split_file = split_file
        self.data_dir = data_dir
        self.num_points = num_points
        self.apply_fps = apply_fps
        self.classes = classes or ["Car", "Pedestrian", "Cyclist"]

        # Read samples from split manifest
        self.samples: List[Tuple[str, int]] = load_split(split_file)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rel_path, label = self.samples[idx]
        full_path = os.path.join(self.data_dir, rel_path)

        # Load point coordinates (N, 3)
        points = np.load(full_path).astype(np.float32)

        # 1. Centering & Unit-Sphere Normalization
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=-1)))
        if max_dist > 0:
            points = points / max_dist

        # 2. Farthest Point Sampling (FPS) downsampling if target N < current points
        if self.apply_fps and points.shape[0] != self.num_points:
            points = farthest_point_sample(points, self.num_points)

        # 3. Transpose to (3, N) for Conv1d processing
        points_t = points.T  # Shape: (3, N)

        if _HAS_TORCH:
            pts_tensor = torch.from_numpy(points_t).float()
            lbl_tensor = torch.tensor(label, dtype=torch.long)
            return pts_tensor, lbl_tensor

        return points_t, label


def get_dataloader(
    split_file: str,
    data_dir: str,
    num_points: int = 1024,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    apply_fps_on_cpu: bool = False,
):
    """
    Factory function returning a PyTorch DataLoader for KittiPointDataset.
    By default, apply_fps_on_cpu is False to defer FPS sampling to GPU (batch FPS),
    eliminating CPU bottleneck during training.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required to instantiate a DataLoader.")

    dataset = KittiPointDataset(
        split_file=split_file,
        data_dir=data_dir,
        num_points=num_points,
        apply_fps=apply_fps_on_cpu,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
