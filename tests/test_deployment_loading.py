# tests/test_deployment_loading.py
import torch
import torch.nn.utils.prune as prune
from pathlib import Path
from src.models.pointnet import PointNetMinimal
from src.deployment.cells import cell_key, parse_cell_key, ratio_to_d_level, m_name_to_level
from src.deployment.loading import load_pointnet_checkpoint
import pytest

def test_cell_helpers():
    assert cell_key(2, 1) == "d2_m1"
    assert parse_cell_key("d3_m0") == (3, 0)
    assert ratio_to_d_level(0.125) == 3
    assert m_name_to_level("m2") == 2
    assert m_name_to_level("M3") == 3
    with pytest.raises(ValueError):
        ratio_to_d_level(0.33)
    with pytest.raises(ValueError):
        m_name_to_level("m9")

def test_loads_plain_state_dict(tmp_path):
    m = PointNetMinimal(num_classes=3)
    p = tmp_path / "a.pt"
    torch.save(m.state_dict(), p)
    loaded = load_pointnet_checkpoint(p)
    assert torch.equal(loaded.conv1.weight, m.conv1.weight)

def test_loads_pruned_state_dict_with_masks(tmp_path):
    m = PointNetMinimal(num_classes=3)
    prune.l1_unstructured(m.conv1, "weight", amount=0.5)   # adds weight_orig + weight_mask
    p = tmp_path / "pruned.pt"
    torch.save(m.state_dict(), p)
    saved_dict = torch.load(p, map_location="cpu")
    assert any(k.endswith("weight_mask") for k in saved_dict)
    loaded = load_pointnet_checkpoint(p)
    effective = (m.conv1.weight_orig * m.conv1.weight_mask)
    assert torch.allclose(loaded.conv1.weight, effective)
    assert (loaded.conv1.weight == 0).float().mean() >= 0.45   # sparsity survived

def test_rejects_garbage_checkpoint(tmp_path):
    p = tmp_path / "bad.pt"
    p.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        load_pointnet_checkpoint(p)
