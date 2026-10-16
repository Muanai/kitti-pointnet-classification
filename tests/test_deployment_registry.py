import pytest
import torch
from pathlib import Path
from src.models.pointnet import PointNetMinimal
from src.deployment.registry import ModelRegistry

def test_registry_fallback_when_checkpoint_missing(tmp_path):
    registry = ModelRegistry(checkpoint_dir=str(tmp_path))
    model, is_fallback, warning = registry.load_model(model_sparsity="m3", seed=42)
    assert isinstance(model, PointNetMinimal)
    assert is_fallback is True
    assert warning is not None
    assert "m3" in warning

def test_registry_loads_real_checkpoint(tmp_path):
    # Create a dummy valid checkpoint
    dummy_model = PointNetMinimal(num_classes=3)
    ckpt_path = tmp_path / "model_sparsity_m0_seed_42.pt"
    torch.save(dummy_model.state_dict(), ckpt_path)
    
    registry = ModelRegistry(checkpoint_dir=str(tmp_path))
    model, is_fallback, warning = registry.load_model(model_sparsity="m0", seed=42)
    assert isinstance(model, PointNetMinimal)
    assert is_fallback is False
    assert warning is None

def test_registry_in_memory_cache(tmp_path):
    registry = ModelRegistry(checkpoint_dir=str(tmp_path))
    m1, _, _ = registry.load_model("m1", 42)
    m2, _, _ = registry.load_model("m1", 42)
    # Must return cached instance
    assert m1 is m2

def test_registry_available_models():
    registry = ModelRegistry()
    models = registry.get_available_models()
    assert models == ["m0", "m1", "m2", "m3"]
