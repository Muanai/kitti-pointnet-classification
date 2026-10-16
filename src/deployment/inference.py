"""PointNet inference engine, physical FPS subsampling, and critical points extractor."""

import time
import math
from typing import Tuple, List, Dict
import numpy as np
import torch
import torch.nn.functional as F

CLASSES = ["Car", "Pedestrian", "Cyclist"]

def subsample_points_fps(points: np.ndarray, ratio: float, seed: int = 42) -> np.ndarray:
    """
    Subsamples points via Farthest Point Sampling (FPS) without replacement (ADR-06).
    Enforces minimum physical spatial threshold N_min = 16 (ADR-09).
    
    Formula: N_r = max(16, ceil(ratio * N_raw))
    """
    pts = np.asarray(points, dtype=np.float32)
    n_raw = len(pts)
    if n_raw == 0:
        return pts
    
    # Calculate target point count
    n_target = max(16, math.ceil(ratio * n_raw))
    if n_target >= n_raw:
        return pts.copy()
        
    sampled_indices = [0]
    min_distances = np.sum((pts - pts[0]) ** 2, axis=1)
    
    for _ in range(1, n_target):
        # Pick farthest point from currently selected set
        next_idx = int(np.argmax(min_distances))
        sampled_indices.append(next_idx)
        
        # Update distances
        new_dists = np.sum((pts - pts[next_idx]) ** 2, axis=1)
        min_distances = np.minimum(min_distances, new_dists)
        
    return pts[sampled_indices]


def predict_and_extract_critical_points(
    model: torch.nn.Module,
    points: np.ndarray,
    device: str = "cpu"
) -> Tuple[int, float, Dict[str, float], List[int], float]:
    """
    Executes PointNet forward pass with masked max-pooling and extracts argmax
    indices (Critical Points) from the 1024-dimensional feature representation.
    
    Returns:
        pred_index: int (0=Car, 1=Pedestrian, 2=Cyclist)
        confidence: float in [0.0, 1.0]
        class_probabilities: Dict mapping class names to softmax probabilities
        critical_point_indices: List of point indices contributing to max-pooling
        latency_ms: Inference execution time in milliseconds
    """
    start_time = time.perf_counter()
    
    pts = np.asarray(points, dtype=np.float32)
    n_pts = len(pts)
    
    # Format to (1, 3, N)
    x = torch.from_numpy(pts.T).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        # Point-wise MLPs: conv1 (3 -> 64) -> conv2 (64 -> 128) -> conv3 (128 -> 1024)
        f1 = F.relu(model.bn1(model.conv1(x)))
        f2 = F.relu(model.bn2(model.conv2(f1)))
        f3 = F.relu(model.bn3(model.conv3(f2)))  # Shape: (1, 1024, N)
        
        # Channel-wise argmax over the point dimension
        argmax_indices = torch.argmax(f3, dim=2).squeeze(0)  # Shape: (1024,)
        unique_indices = torch.unique(argmax_indices).cpu().numpy().tolist()
        # Ensure indices stay strictly bounded within valid point range [0, N-1]
        critical_point_indices = sorted([int(idx) for idx in unique_indices if 0 <= idx < n_pts])
        
        # Channel-wise global max-pooling
        global_feature = torch.max(f3, dim=2)[0]  # Shape: (1, 1024)
        
        # Classification head: fc1 (1024 -> 512) -> fc2 (512 -> 256) -> fc3 (256 -> 3)
        x_fc = F.relu(model.bn4(model.fc1(global_feature)))
        x_fc = F.relu(model.bn5(model.fc2(x_fc)))
        logits = model.fc3(x_fc)
        
        probs_tensor = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        
    latency_ms = (time.perf_counter() - start_time) * 1000.0
    
    pred_index = int(np.argmax(probs_tensor))
    confidence = float(probs_tensor[pred_index])
    class_probabilities = {
        CLASSES[i]: float(probs_tensor[i])
        for i in range(len(CLASSES))
    }
    
    return pred_index, confidence, class_probabilities, critical_point_indices, latency_ms
