# tests/test_deployment_samples.py
import json
import numpy as np
import pytest
from pathlib import Path
from src.deployment import samples

@pytest.fixture(autouse=True)
def restore_presets():
    yield
    samples.reset_default_presets_dir()

def _preset(tmp_path: Path, pid: str, cls: str, n: int):
    np.save(str(tmp_path / f"{pid}.npy"), np.random.RandomState(0).randn(n, 3).astype(np.float32))
    return {"id": pid, "class_name": cls, "point_count": n, "dimensions": [1.0, 1.0, 1.0]}

def test_loads_presets_from_directory(tmp_path: Path):
    (tmp_path / "presets.json").write_text(json.dumps([_preset(tmp_path, "car_a", "Car", 60)]))
    samples.configure_presets_dir(tmp_path)
    curated = samples.get_curated_samples()
    assert [s.id for s in curated] == ["car_a"]
    d = samples.get_sample_by_id("car_a")
    assert d.raw_points == 60
    assert np.linalg.norm(np.array(d.points), axis=1).max() <= 1.0001

def test_empty_or_missing_dir_is_not_fatal(tmp_path: Path):
    samples.configure_presets_dir(tmp_path / "does_not_exist")
    assert samples.get_curated_samples() == []
    with pytest.raises(KeyError):
        samples.get_sample_by_id("anything")

def test_index_entry_with_missing_npy_is_skipped(tmp_path: Path):
    good = _preset(tmp_path, "ped_ok", "Pedestrian", 30)
    bad = {"id": "ped_gone", "class_name": "Pedestrian", "point_count": 30, "dimensions": [1.0, 1.0, 1.0]}
    (tmp_path / "presets.json").write_text(json.dumps([good, bad]))
    samples.configure_presets_dir(tmp_path)
    assert [s.id for s in samples.get_curated_samples()] == ["ped_ok"]

def test_sub_16_preset_is_rejected(tmp_path: Path):
    (tmp_path / "presets.json").write_text(json.dumps([_preset(tmp_path, "tiny", "Cyclist", 10)]))
    samples.configure_presets_dir(tmp_path)
    assert samples.get_curated_samples() == []
