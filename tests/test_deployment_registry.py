# tests/test_deployment_registry.py
import json
import torch
import pytest
from pathlib import Path
from src.models.pointnet import PointNetMinimal
from src.deployment.registry import ModelRegistry, CheckpointUnavailable

def _write(tmp_path: Path, cells: dict):
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"selection_metric": "val_macro_f1", "cells": cells}))

def _ckpt(tmp_path: Path, name: str):
    torch.save(PointNetMinimal(num_classes=3).state_dict(), tmp_path / name)

def test_no_manifest_means_everything_unavailable(tmp_path):
    reg = ModelRegistry(str(tmp_path))
    st = reg.cell_statuses()
    assert len(st) == 16 and not any(s.available for s in st.values())
    with pytest.raises(CheckpointUnavailable) as e:
        reg.load_model(0, 0)
    assert e.value.cell == "d0_m0"

def test_loads_listed_cell_and_caches(tmp_path):
    _ckpt(tmp_path, "d0_m0_seed42.pt")
    _write(tmp_path, {"d0_m0": {"file": "d0_m0_seed42.pt", "seed": 42,
                                 "val_macro_f1": 0.8, "test_macro_f1": 0.7}})
    reg = ModelRegistry(str(tmp_path))
    a = reg.load_model(0, 0)
    b = reg.load_model(0, 0)
    assert a is b
    assert reg.cell_statuses()["d0_m0"].available is True
    assert reg.cell_statuses()["d0_m0"].seed == 42

def test_null_cell_unavailable(tmp_path):
    _write(tmp_path, {"d3_m3": None})
    reg = ModelRegistry(str(tmp_path))
    assert reg.cell_statuses()["d3_m3"].available is False
    with pytest.raises(CheckpointUnavailable):
        reg.load_model(3, 3)

def test_listed_but_missing_file_unavailable_not_crash(tmp_path):
    _write(tmp_path, {"d1_m0": {"file": "gone.pt", "seed": 1}})
    reg = ModelRegistry(str(tmp_path))
    assert reg.cell_statuses()["d1_m0"].available is False
    with pytest.raises(CheckpointUnavailable):
        reg.load_model(1, 0)

def test_corrupt_checkpoint_unavailable_not_crash(tmp_path):
    (tmp_path / "bad.pt").write_bytes(b"junk")
    _write(tmp_path, {"d2_m2": {"file": "bad.pt", "seed": 1}})
    reg = ModelRegistry(str(tmp_path))
    with pytest.raises(CheckpointUnavailable):
        reg.load_model(2, 2)

def test_corrupt_manifest_json_means_unavailable(tmp_path):
    (tmp_path / "manifest.json").write_text("{not json")
    reg = ModelRegistry(str(tmp_path))
    assert not any(s.available for s in reg.cell_statuses().values())
