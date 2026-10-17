"""Preset candidate representation and diverse subset selection logic."""

from dataclasses import dataclass
from typing import List, Dict, Set
import numpy as np


@dataclass
class Candidate:
    id: str
    class_name: str
    n_raw: int
    dimensions: List[float]
    points: np.ndarray
    kitti_frame: str = ""
    object_index: int = 0


def select_presets(
    candidates: List[Candidate],
    per_class_dense: int = 1,
    per_class_sparse: int = 1,
    vru_boundary: int = 1,
    target_per_class: int = None
) -> List[Candidate]:
    """
    Selects a balanced set of real presets across Car, Pedestrian, and Cyclist
    spanning dense, sparse, and VRU boundary conditions, strictly enforcing
    physical cutoff N_min = 16 (ADR-09).
    If target_per_class is specified, selects that exact number of diverse presets
    per class spaced across point count quantiles.
    """
    valid = [c for c in candidates if c.n_raw >= 16]
    grouped: Dict[str, List[Candidate]] = {}
    for c in valid:
        grouped.setdefault(c.class_name, []).append(c)

    chosen: List[Candidate] = []
    chosen_ids: Set[str] = set()

    for cls in ["Car", "Pedestrian", "Cyclist"]:
        cands = grouped.get(cls, [])
        if not cands:
            continue

        # Sort descending by point count
        sorted_cands = sorted(cands, key=lambda x: (x.n_raw, x.id), reverse=True)

        if target_per_class is not None:
            if len(sorted_cands) <= target_per_class:
                picked = sorted_cands
            else:
                indices = np.linspace(0, len(sorted_cands) - 1, target_per_class, dtype=int)
                seen_idx = set()
                picked = []
                for idx in indices:
                    if idx not in seen_idx:
                        seen_idx.add(idx)
                        picked.append(sorted_cands[idx])
            for c in picked:
                if c.id not in chosen_ids:
                    chosen.append(c)
                    chosen_ids.add(c.id)
            continue

        # Default 3-tier selection
        # 1. Dense candidates
        for c in sorted_cands[:per_class_dense]:
            if c.id not in chosen_ids:
                chosen.append(c)
                chosen_ids.add(c.id)

        # 2. Sparse (median) candidates
        if len(sorted_cands) > 1:
            mid_idx = len(sorted_cands) // 2
            sparse_cand = sorted_cands[mid_idx]
            if sparse_cand.id not in chosen_ids:
                chosen.append(sparse_cand)
                chosen_ids.add(sparse_cand.id)

        # 3. VRU Boundary candidates (smallest >= 16 points for Pedestrian & Cyclist)
        if cls in ("Pedestrian", "Cyclist") and vru_boundary > 0:
            boundary_cand = sorted_cands[-1]  # Smallest point count >= 16
            if boundary_cand.id not in chosen_ids:
                chosen.append(boundary_cand)
                chosen_ids.add(boundary_cand.id)

    return chosen
