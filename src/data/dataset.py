import os
import numpy as np
from typing import List, Tuple, Optional, Any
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
    Loads isolated 3D point cloud clusters with variable raw points,
    applies unit-sphere spatial normalization, and performs information-based
    percentage Farthest Point Sampling (FPS) down to N_r points without replacement.
    """

    def __init__(
        self,
        split_file: str,
        data_dir: str,
        sampling_ratio: float = 1.0,
        min_points: int = 16,
        num_points: Optional[int] = None,
        apply_fps: bool = True,
        classes: Optional[List[str]] = None,
    ):
        """
        Args:
            split_file: Path to manifest text file (e.g., train.txt or test.txt).
            data_dir: Root directory containing object .npy files.
            sampling_ratio: Information sparsity percentage r in {1.0, 0.5, 0.25, 0.125}.
            min_points: Physical cutoff floor N_min (default: 16).
            num_points: Optional legacy fixed point count N for backwards compatibility.
            apply_fps: Whether to downsample via FPS when sampling_ratio < 1.0.
            classes: List of class category names.
        """
        self.split_file = split_file
        self.data_dir = data_dir
        self.sampling_ratio = float(sampling_ratio)
        self.min_points = int(min_points)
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

        # Load point coordinates (N_raw, 3)
        points = np.load(full_path).astype(np.float32)

        # 1. Centering & Unit-Sphere Normalization
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=-1)))
        if max_dist > 0:
            points = points / max_dist

        # 2. Percentage Farthest Point Sampling (FPS) downsampling without replacement
        if self.apply_fps and self.sampling_ratio < 1.0:
            target_n = max(self.min_points, int(np.ceil(self.sampling_ratio * points.shape[0])))
            if target_n < points.shape[0]:
                points = farthest_point_sample(points, target_n)
        elif self.apply_fps and self.num_points is not None and points.shape[0] > self.num_points:
            points = farthest_point_sample(points, self.num_points)

        # 3. Transpose to (3, N) for Conv1d processing
        points_t = points.T  # Shape: (3, N)

        if _HAS_TORCH:
            pts_tensor = torch.from_numpy(points_t).float()
            lbl_tensor = torch.tensor(label, dtype=torch.long)
            return pts_tensor, lbl_tensor

        return points_t, label


def collate_dynamic_point_cloud(batch: List[Tuple[Any, Any]]) -> Tuple[Any, Any, Any]:
    """
    Collate variable-length point cloud samples into a zero-padded batch
    with an accompanying boolean mask indicating physical vs. padded points.

    Args:
        batch: List of tuples (points, label) where points has shape (3, N_i).

    Returns:
        points: Tensor of shape (B, 3, N_max) padded with 0.0.
        labels: Tensor of shape (B,).
        mask: Boolean tensor of shape (B, N_max) where True denotes physical points.
    """
    batch_size = len(batch)
    lengths = [b[0].shape[-1] for b in batch]
    n_max = max(lengths)

    first_pts = batch[0][0]
    is_torch = _HAS_TORCH and isinstance(first_pts, torch.Tensor)

    if is_torch:
        padded_pts = torch.zeros((batch_size, 3, n_max), dtype=first_pts.dtype, device=first_pts.device)
        mask = torch.zeros((batch_size, n_max), dtype=torch.bool, device=first_pts.device)
        labels_list = []

        for i, (pts, lbl) in enumerate(batch):
            n = pts.shape[-1]
            padded_pts[i, :, :n] = pts
            mask[i, :n] = True
            labels_list.append(lbl if isinstance(lbl, torch.Tensor) else torch.tensor(lbl))

        labels = torch.stack(labels_list)
        return padded_pts, labels, mask
    else:
        padded_pts = np.zeros((batch_size, 3, n_max), dtype=np.float32)
        mask = np.zeros((batch_size, n_max), dtype=bool)
        labels = np.array([b[1] for b in batch], dtype=np.int64)

        for i, (pts, _) in enumerate(batch):
            n = pts.shape[-1]
            padded_pts[i, :, :n] = pts
            mask[i, :n] = True

        return padded_pts, labels, mask


def get_dataloader(
    split_file: str,
    data_dir: str,
    sampling_ratio: float = 1.0,
    min_points: int = 16,
    num_points: Optional[int] = None,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    apply_fps_on_cpu: bool = True,
):
    """
    Factory function returning a PyTorch DataLoader for KittiPointDataset
    with dynamic batch padding and boolean mask collation.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required to instantiate a DataLoader.")

    dataset = KittiPointDataset(
        split_file=split_file,
        data_dir=data_dir,
        sampling_ratio=sampling_ratio,
        min_points=min_points,
        num_points=num_points,
        apply_fps=apply_fps_on_cpu,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_dynamic_point_cloud,
        pin_memory=torch.cuda.is_available(),
    )


class GPUCachedLoader:
    """
    Minimal DataLoader-like iterator over pre-downsampled tensors held on GPU/RAM.
    Yields (points[B, 3, N], labels[B], mask[B, N]) batches.
    """

    def __init__(self, points, labels, mask: Optional[Any], batch_size: int, shuffle: bool, num_points: int):
        self.points = points
        self.labels = labels
        if mask is None:
            if _HAS_TORCH and isinstance(points, torch.Tensor):
                self.mask = torch.ones((points.size(0), points.size(2)), dtype=torch.bool, device=points.device)
            else:
                self.mask = np.ones((points.shape[0], points.shape[2]), dtype=bool)
        else:
            self.mask = mask

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dataset = SimpleNamespace(num_points=num_points, size=int(labels.shape[0]))

    def __len__(self) -> int:
        return (self.labels.shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        total = self.labels.shape[0]
        if _HAS_TORCH and isinstance(self.labels, torch.Tensor):
            device = self.labels.device
            order = torch.randperm(total, device=device) if self.shuffle else torch.arange(total, device=device)
        else:
            order = np.random.permutation(total) if self.shuffle else np.arange(total)

        for start in range(0, total, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.points[idx], self.labels[idx], self.mask[idx]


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
    batched GPU FPS in large chunks, and return a masked GPUCachedLoader.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for build_gpu_cached_loader.")

    pts_list, lbl_list, mask_list = [], [], []
    for batch_item in loader:
        if len(batch_item) == 3:
            pts, lbl, msk = batch_item
            mask_list.append(msk)
        else:
            pts, lbl = batch_item
            mask_list.append(torch.ones((pts.size(0), pts.size(2)), dtype=torch.bool))
        pts_list.append(pts)
        lbl_list.append(lbl)

    raw = torch.cat(pts_list).to(device)      # (M, 3, N_raw)
    labels = torch.cat(lbl_list).to(device)   # (M,)

    if raw.size(-1) > target_num_points:
        sampled_chunks = []
        with torch.no_grad():
            for start in range(0, raw.size(0), fps_chunk_size):
                chunk = raw[start:start + fps_chunk_size].transpose(1, 2).contiguous()
                sampled = farthest_point_sample_torch(chunk, target_num_points)
                sampled_chunks.append(sampled.transpose(1, 2).contiguous())
        points = torch.cat(sampled_chunks)
        # All target_num_points are real sampled points
        mask = torch.ones((points.size(0), target_num_points), dtype=torch.bool, device=device)
    else:
        points = raw
        mask = torch.cat(mask_list).to(device)

    del raw

    return GPUCachedLoader(points, labels, mask, batch_size, shuffle, target_num_points)
