"""Manifest-driven ModelRegistry for 16-cell Double Sparsity PointNet models."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Any

from src.models.pointnet import PointNetMinimal
from src.deployment.cells import cell_key, D_RATIOS, M_REMAINING
from src.deployment.loading import load_pointnet_checkpoint

logger = logging.getLogger(__name__)


class CheckpointUnavailable(Exception):
    """Raised when a requested (D, M) cell checkpoint is not available."""
    def __init__(self, cell: str, reason: str = ""):
        self.cell = cell
        self.reason = reason
        super().__init__(f"Checkpoint for cell '{cell}' is unavailable: {reason}".strip())


@dataclass
class CellStatus:
    available: bool
    seed: Optional[int] = None
    val_macro_f1: Optional[float] = None
    test_macro_f1: Optional[float] = None
    reason: Optional[str] = None


class ModelRegistry:
    """
    Manages loading and caching of PointNet checkpoints strictly through
    checkpoints/manifest.json. Never falls back to randomly initialized weights.
    """

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self._cache: Dict[str, PointNetMinimal] = {}
        self._manifest_cells: Dict[str, Optional[Dict[str, Any]]] = {}
        self.reload()

    def reload(self) -> None:
        """Reloads manifest.json from disk and clears in-memory model cache."""
        self._cache.clear()
        manifest_file = self.checkpoint_dir / "manifest.json"

        if not manifest_file.exists():
            self._manifest_cells = {}
            return

        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._manifest_cells = data.get("cells", {}) if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning(f"Failed to parse manifest at '{manifest_file}': {e}")
            self._manifest_cells = {}

    def cell_statuses(self) -> Dict[str, CellStatus]:
        """Returns status dictionary for all 16 canonical cells (d0_m0 .. d3_m3)."""
        statuses: Dict[str, CellStatus] = {}

        for d in range(4):
            for m in range(4):
                k = cell_key(d, m)
                entry = self._manifest_cells.get(k)
                if entry is None or not isinstance(entry, dict):
                    statuses[k] = CellStatus(
                        available=False,
                        reason="Not present in manifest or still training"
                    )
                    continue

                filename = entry.get("file")
                if not filename:
                    statuses[k] = CellStatus(available=False, reason="Missing filename in manifest")
                    continue

                ckpt_path = self.checkpoint_dir / filename
                if not ckpt_path.is_file():
                    statuses[k] = CellStatus(
                        available=False,
                        seed=entry.get("seed"),
                        val_macro_f1=entry.get("val_macro_f1"),
                        test_macro_f1=entry.get("test_macro_f1"),
                        reason=f"File '{filename}' not found on disk"
                    )
                    continue

                statuses[k] = CellStatus(
                    available=True,
                    seed=entry.get("seed"),
                    val_macro_f1=entry.get("val_macro_f1"),
                    test_macro_f1=entry.get("test_macro_f1")
                )

        return statuses

    def load_model(self, d_level: int, m_level: int) -> PointNetMinimal:
        """
        Loads the PointNet checkpoint for cell (d_level, m_level).
        Raises CheckpointUnavailable if checkpoint is not found, missing, or corrupt.
        """
        k = cell_key(d_level, m_level)

        if k in self._cache:
            return self._cache[k]

        entry = self._manifest_cells.get(k)
        if entry is None or not isinstance(entry, dict):
            raise CheckpointUnavailable(cell=k, reason="Cell entry is null or absent from manifest")

        filename = entry.get("file")
        if not filename:
            raise CheckpointUnavailable(cell=k, reason="No file path defined in manifest entry")

        ckpt_path = self.checkpoint_dir / filename
        if not ckpt_path.is_file():
            raise CheckpointUnavailable(cell=k, reason=f"Checkpoint file '{filename}' not found on disk")

        try:
            model = load_pointnet_checkpoint(ckpt_path)
            self._cache[k] = model
            return model
        except Exception as e:
            raise CheckpointUnavailable(cell=k, reason=f"Failed to load checkpoint file '{filename}': {e}")
