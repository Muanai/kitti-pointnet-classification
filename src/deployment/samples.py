"""Curated KITTI sample repository and geometric preprocessing."""

import json
import logging
import uuid
from pathlib import Path
from typing import List, Dict, Optional, Union
import numpy as np

from src.deployment.schemas import SampleMetadata, SampleDetail

logger = logging.getLogger(__name__)

# Root directory of the repository
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_PRESETS_DIR = _PROJECT_ROOT / "data" / "presets"

_CURRENT_PRESETS_DIR: Path = _DEFAULT_PRESETS_DIR
_PRESET_REGISTRY: Dict[str, SampleDetail] = {}
_INITIALIZED: bool = False


def normalize_to_unit_sphere(points: np.ndarray) -> np.ndarray:
    """
    Normalizes point cloud to unit sphere [-1, 1] centered at coordinate centroid.
    Safeguards against zero-spread/collinear points using an epsilon floor.
    """
    if len(points) == 0:
        return points

    pts = points.astype(np.float32)
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid

    distances = np.linalg.norm(centered, axis=1)
    max_distance = float(np.max(distances)) if len(distances) > 0 else 1.0

    if max_distance < 1e-7:
        return centered

    return centered / max_distance


def _load_presets_from_dir(dir_path: Path) -> None:
    global _PRESET_REGISTRY, _INITIALIZED
    # Keep uploaded custom items
    custom_items = {k: v for k, v in _PRESET_REGISTRY.items() if k.startswith("custom_")}
    _PRESET_REGISTRY = custom_items

    json_path = dir_path / "presets.json"
    if not json_path.is_file():
        logger.warning(f"No presets.json found at {json_path}")
        _INITIALIZED = True
        return

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            metadata_list = json.load(f)
    except Exception as e:
        logger.error(f"Failed to read presets.json: {e}")
        _INITIALIZED = True
        return

    for item in metadata_list:
        pid = item.get("id")
        cname = item.get("class_name", "Unknown")
        dims = item.get("dimensions", [1.0, 1.0, 1.0])

        if not pid:
            continue

        npy_path = dir_path / f"{pid}.npy"
        if not npy_path.is_file():
            logger.warning(f"Missing preset point file: {npy_path}")
            continue

        try:
            arr = np.load(str(npy_path), allow_pickle=False).astype(np.float32)
        except Exception as e:
            logger.warning(f"Failed to load {npy_path}: {e}")
            continue

        if arr.ndim != 2 or arr.shape[1] != 3:
            logger.warning(f"Invalid shape for preset {pid}: {arr.shape}")
            continue

        n_pts = len(arr)
        if n_pts < 16:
            logger.warning(f"Preset {pid} has fewer than 16 points ({n_pts}); skipping.")
            continue

        norm_pts = normalize_to_unit_sphere(arr)
        _PRESET_REGISTRY[pid] = SampleDetail(
            id=pid,
            class_name=cname,
            raw_points=n_pts,
            points=norm_pts.tolist(),
            dimensions=dims,
            behavior=item.get("behavior")
        )

    _INITIALIZED = True


def configure_presets_dir(path: Union[str, Path]) -> None:
    """Sets presets directory and reloads presets from it."""
    global _CURRENT_PRESETS_DIR
    _CURRENT_PRESETS_DIR = Path(path)
    _load_presets_from_dir(_CURRENT_PRESETS_DIR)


def reset_default_presets_dir() -> None:
    """Resets presets directory to default data/presets."""
    configure_presets_dir(_DEFAULT_PRESETS_DIR)


_LAST_PRESETS_MTIME: float = 0.0


def _ensure_initialized() -> None:
    global _INITIALIZED, _LAST_PRESETS_MTIME
    json_path = _CURRENT_PRESETS_DIR / "presets.json"
    mtime = json_path.stat().st_mtime if json_path.is_file() else 0.0
    if not _INITIALIZED or mtime != _LAST_PRESETS_MTIME:
        _LAST_PRESETS_MTIME = mtime
        _load_presets_from_dir(_CURRENT_PRESETS_DIR)


def get_curated_samples() -> List[SampleMetadata]:
    """Returns list of curated test objects with class and geometric metadata."""
    _ensure_initialized()
    return [
        SampleMetadata(
            id=detail.id,
            class_name=detail.class_name,
            point_count=detail.raw_points,
            dimensions=detail.dimensions or [1.0, 1.0, 1.0],
            behavior=detail.behavior
        )
        for detail in _PRESET_REGISTRY.values()
        if not detail.id.startswith("custom_")
    ]


def get_sample_by_id(sample_id: str) -> SampleDetail:
    """Retrieves normalized coordinates and detail for given sample ID."""
    _ensure_initialized()
    if sample_id not in _PRESET_REGISTRY:
        raise KeyError(f"Sample with ID '{sample_id}' not found in registry.")
    return _PRESET_REGISTRY[sample_id]


def parse_custom_points(points_raw: np.ndarray) -> SampleDetail:
    """
    Parses and validates user-uploaded point cloud array.
    Enforces shape (N, 3) and ADR-09 threshold N >= 16.
    """
    arr = np.asarray(points_raw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D point cloud array, got ndim={arr.ndim}")

    if arr.shape[1] != 3:
        if arr.shape[0] == 3 and arr.shape[1] > 3:
            arr = arr.T
        else:
            raise ValueError(f"Expected (N, 3) coordinates, got shape={arr.shape}")

    n_points = arr.shape[0]
    if n_points < 16:
        raise ValueError(
            f"Object contains only {n_points} points. Minimum required points for "
            "physical spatial evaluation is 16 (ADR-09)."
        )

    norm_pts = normalize_to_unit_sphere(arr)
    custom_id = f"custom_{uuid.uuid4().hex[:8]}"

    mins = np.min(arr, axis=0)
    maxs = np.max(arr, axis=0)
    dims = (maxs - mins).tolist()

    detail = SampleDetail(
        id=custom_id,
        class_name="Unknown (Custom Upload)",
        raw_points=n_points,
        points=norm_pts.tolist(),
        dimensions=dims
    )
    _PRESET_REGISTRY[custom_id] = detail
    return detail
