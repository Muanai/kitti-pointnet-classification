# tests/test_extract_presets.py
import numpy as np
import pytest
from src.deployment.preset_select import Candidate, select_presets

def _c(i: int, cls: str, n: int) -> Candidate:
    return Candidate(
        id=f"{cls.lower()}_{i}",
        class_name=cls,
        n_raw=n,
        dimensions=[4.0, 1.8, 1.5] if cls == "Car" else [0.6, 0.6, 1.7],
        points=np.zeros((n, 3), dtype=np.float32)
    )

def test_select_spans_dense_to_boundary_and_respects_min():
    cands = [_c(i, "Pedestrian", n) for i, n in enumerate([16, 17, 40, 90, 200])]
    cands += [_c(i, "Car", n) for i, n in enumerate([20, 150, 400])]
    cands += [_c(i, "Cyclist", n) for i, n in enumerate([18, 60, 120])]
    
    out = select_presets(cands)
    assert {c.class_name for c in out} == {"Car", "Pedestrian", "Cyclist"}
    assert all(c.n_raw >= 16 for c in out)
    assert len({c.id for c in out}) == len(out)
    
    ped_counts = {c.n_raw for c in out if c.class_name == "Pedestrian"}
    assert 200 in ped_counts
    assert 16 in ped_counts

def test_select_ignores_sub_16_objects():
    cands = [_c(0, "Cyclist", 10), _c(1, "Cyclist", 50)]
    out = select_presets(cands)
    assert [c.n_raw for c in out] == [50]
