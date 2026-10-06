import os
import numpy as np
from typing import List, Tuple, Optional
from .split import load_split
from types import SimpleNamespace
from .fps import farthest_point_sample, farthest_point_sample_torch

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


class GPUCachedLoader:
    """
    Minimal DataLoader-like iterator over pre-downsampled tensors held on the GPU.
    Yields (points[B, 3, N], labels[B]) batches. Exposes `.dataset.num_points`
    so the trainer sees points are already at target size and skips FPS.
    """

    def __init__(self, points, labels, batch_size: int, shuffle: bool, num_points: int):
        self.points = points
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dataset = SimpleNamespace(num_points=num_points, size=int(labels.shape[0]))

    def __len__(self) -> int:
        return (self.labels.shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        total = self.labels.shape[0]
        device = self.labels.device
        if self.shuffle:
            order = torch.randperm(total, device=device)
        else:
            order = torch.arange(total, device=device)
        for start in range(0, total, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.points[idx], self.labels[idx]


def build_gpu_cached_loader(
    loader,
    target_num_points: int,
    device,
    batch_size: int = 32,
    shuffle: bool = False,
    fps_chunk_size: int = 1024,
) -> GPUCachedLoader:
    """
    Read every sample from `loader` once, downsample to `target_num_points` with
    batched GPU FPS in large chunks, and return a GPUCachedLoader.

    FPS here is deterministic (start index 0, no randomness), so the cached
    result equals what per-epoch FPS would produce. It is computed once per run
    instead of once per batch per epoch.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for build_gpu_cached_loader.")

    pts_list, lbl_list = [], []
    for pts, lbl in loader:
        pts_list.append(pts)
        lbl_list.append(lbl)
    raw = torch.cat(pts_list).to(device)      # (M, 3, N_raw)
    labels = torch.cat(lbl_list).to(device)   # (M,)

    sampled_chunks = []
    with torch.no_grad():
        for start in range(0, raw.size(0), fps_chunk_size):
            chunk = raw[start:start + fps_chunk_size].transpose(1, 2).contiguous()
            sampled = farthest_point_sample_torch(chunk, target_num_points)
            sampled_chunks.append(sampled.transpose(1, 2).contiguous())
    points = torch.cat(sampled_chunks)
    del raw

    return GPUCachedLoader(points, labels, batch_size, shuffle, target_num_points)
