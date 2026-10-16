"""Model checkpoint registry with in-memory caching and graceful fallback."""

import logging
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import torch

from src.models.pointnet import PointNetMinimal

logger = logging.getLogger(__name__)

class ModelRegistry:
    """
    Manages loading and caching of PointNet checkpoints corresponding to the
    4 model sparsity tiers (m0=100%, m1=80%, m2=50%, m3=20%) across seeds.
    
    Review Focus: If a requested checkpoint is not yet populated (e.g. while
    training finishes on the university server), falls back gracefully with an
    informative advisory string rather than throwing HTTP 500.
    """
    
    AVAILABLE_MODELS = ["m0", "m1", "m2", "m3"]
    
    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self._cache: Dict[Tuple[str, int], PointNetMinimal] = {}
        
    def get_available_models(self) -> List[str]:
        return list(self.AVAILABLE_MODELS)
        
    def _find_checkpoint_file(self, model_sparsity: str, seed: int) -> Optional[Path]:
        if not self.checkpoint_dir.exists():
            return None
            
        m_tag = model_sparsity.lower()
        
        # Exact pattern checks
        candidates = [
            self.checkpoint_dir / f"model_sparsity_{m_tag}_seed_{seed}.pt",
            self.checkpoint_dir / f"pointnet_{m_tag}_seed_{seed}.pt",
            self.checkpoint_dir / f"{m_tag}_seed_{seed}.pt",
        ]
        for c in candidates:
            if c.exists() and c.is_file():
                return c
                
        # Glob pattern search
        matches = list(self.checkpoint_dir.glob(f"*{m_tag}*seed*{seed}*.pt"))
        if matches:
            return matches[0]
            
        # Fallback glob for model tier regardless of seed
        tier_matches = list(self.checkpoint_dir.glob(f"*{m_tag}*.pt"))
        if tier_matches:
            return tier_matches[0]
            
        return None

    def load_model(
        self,
        model_sparsity: str = "m0",
        seed: int = 42
    ) -> Tuple[PointNetMinimal, bool, Optional[str]]:
        """
        Loads model instance from cache or disk.
        
        Returns:
            model: PointNetMinimal instance
            is_fallback: bool (True if checkpoint was missing and fallback used)
            warning: Optional[str] advisory message
        """
        key = (model_sparsity.lower(), seed)
        if key in self._cache:
            return self._cache[key], False, None
            
        ckpt_path = self._find_checkpoint_file(model_sparsity, seed)
        model = PointNetMinimal(num_classes=3)
        
        if ckpt_path is not None:
            try:
                state = torch.load(str(ckpt_path), map_location="cpu")
                if isinstance(state, dict) and "model_state_dict" in state:
                    state_dict = state["model_state_dict"]
                elif isinstance(state, dict) and "state_dict" in state:
                    state_dict = state["state_dict"]
                elif isinstance(state, dict):
                    state_dict = state
                else:
                    raise ValueError(f"Unrecognized checkpoint format in {ckpt_path}")
                    
                model.load_state_dict(state_dict, strict=False)
                model.eval()
                self._cache[key] = model
                logger.info(f"Loaded checkpoint from {ckpt_path}")
                return model, False, None
            except Exception as e:
                logger.warning(f"Failed to load checkpoint {ckpt_path}: {e}. Falling back to baseline.")
                
        # Fallback when checkpoint is not yet available
        model.eval()
        self._cache[key] = model
        warning = (
            f"Checkpoint for '{model_sparsity}' (seed {seed}) not found in "
            f"'{self.checkpoint_dir}'. Using initialized baseline model."
        )
        logger.warning(warning)
        return model, True, warning
