import numpy as np
from typing import Union


def farthest_point_sample(points: np.ndarray, num_points: int) -> np.ndarray:
    """
    Perform Farthest Point Sampling (FPS) on a point cloud (N, 3) to extract K points.
    Iteratively chooses the point with the maximum geodesic/euclidean distance
    from the previously selected point set to guarantee maximal surface coverage.

    Args:
        points: Array of shape (N, 3).
        num_points: Target number of points K.

    Returns:
        Sampled array of shape (num_points, 3).
    """
    N = points.shape[0]

    # Handle underflow: duplicate/upsample points if N < num_points
    if N < num_points:
        if N == 0:
            return np.zeros((num_points, 3), dtype=np.float32)
        repeat_factor = int(np.ceil(num_points / N))
        repeated = np.tile(points, (repeat_factor, 1))
        return repeated[:num_points].astype(np.float32)

    if N == num_points:
        return points.copy().astype(np.float32)

    centroids = np.zeros(num_points, dtype=np.int64)
    distance = np.full(N, 1e10, dtype=np.float32)

    # Initial anchor point
    farthest_idx = 0

    for i in range(num_points):
        centroids[i] = farthest_idx
        centroid = points[farthest_idx, :]
        dist = np.sum((points - centroid) ** 2, axis=-1)
        distance = np.minimum(distance, dist)
        farthest_idx = int(np.argmax(distance))

    return points[centroids].astype(np.float32)


def farthest_point_sample_torch(points, num_points: int):
    """
    Batch Farthest Point Sampling in PyTorch.
    Accepts (B, N, 3) and returns (B, num_points, 3).

    Args:
        points: PyTorch tensor of shape (B, N, 3).
        num_points: Target number of points K.

    Returns:
        Sampled PyTorch tensor of shape (B, num_points, 3).
    """
    try:
        import torch
    except ImportError:
        raise ImportError("PyTorch is required for farthest_point_sample_torch.")

    device = points.device
    B, N, C = points.shape

    if N <= num_points:
        if N < num_points:
            # Upsample
            indices = torch.randint(0, N, (B, num_points), device=device)
            batch_indices = torch.arange(B, device=device).unsqueeze(-1).repeat(1, num_points)
            return points[batch_indices, indices, :]
        return points.clone()

    centroids = torch.zeros(B, num_points, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch_indices = torch.arange(B, device=device)

    for i in range(num_points):
        centroids[:, i] = farthest
        centroid = points[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((points - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]

    # Gather sampled points
    batch_idx = batch_indices.unsqueeze(-1).expand(B, num_points)
    sampled_points = points[batch_idx, centroids, :]
    return sampled_points
