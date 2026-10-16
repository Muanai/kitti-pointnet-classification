# tests/test_deployment_manifest.py
import json
from pathlib import Path
import pytest
import torch
from src.models.pointnet import PointNetMinimal
from src.deployment.manifest import discover_runs, build_manifest, val_scorer

def _make_run(root: Path, traj: str, seed: int, ratio: float, remaining: float, test_f1: float, round_idx: int):
    run_id = f"{traj}_r{round_idx}"
    d = root / "outputs" / "experiments" / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({
        "run_id": run_id,
        "trajectory_id": traj,
        "sampling_ratio": ratio,
        "remaining_ratio": remaining,
        "seed": seed,
        "macro_f1": test_f1,
        "status": "COMPLETED"
    }))
    (d / "metrics.json").write_text("{}")
    ck = root / "checkpoints" / traj
    ck.mkdir(parents=True, exist_ok=True)
    torch.save(PointNetMinimal(num_classes=3).state_dict(), ck / f"best_round_{round_idx}.pt")

def test_discover_maps_levels(tmp_path):
    _make_run(tmp_path, "t_a", 42, 0.5, 0.8, 0.7, 1)
    runs = discover_runs(tmp_path / "outputs", tmp_path / "checkpoints")
    assert [(r.d_level, r.m_level, r.seed) for r in runs] == [(1, 1, 42)]

def test_discover_skips_run_without_checkpoint(tmp_path):
    _make_run(tmp_path, "t_a", 42, 1.0, 1.0, 0.7, 0)
    (tmp_path / "checkpoints" / "t_a" / "best_round_0.pt").unlink()
    assert discover_runs(tmp_path / "outputs", tmp_path / "checkpoints") == []

def test_build_picks_best_seed_by_scorer_not_test_f1(tmp_path):
    _make_run(tmp_path, "t_s42", 42, 1.0, 1.0, 0.99, 0)    # best TEST f1
    _make_run(tmp_path, "t_s1337", 1337, 1.0, 1.0, 0.50, 0)
    runs = discover_runs(tmp_path / "outputs", tmp_path / "checkpoints")
    scores = {42: 0.60, 1337: 0.80}                        # scorer (val) prefers 1337
    m = build_manifest(runs, lambda r: scores[r.seed], tmp_path / "out")
    assert m["selection_metric"] == "val_macro_f1"
    assert m["cells"]["d0_m0"]["seed"] == 1337
    assert m["cells"]["d0_m0"]["test_macro_f1"] == 0.50
    assert (tmp_path / "out" / m["cells"]["d0_m0"]["file"]).exists()
    assert m["cells"]["d3_m3"] is None
    assert len(m["cells"]) == 16

def test_val_scorer_fails_clearly_without_val_data(tmp_path):
    scorer = val_scorer(sampling_split=str(tmp_path / "nope.txt"), data_dir=str(tmp_path))
    from src.deployment.manifest import RunRecord
    rec = RunRecord("t", 0, 0, 42, 0.5, tmp_path / "x.pt")
    with pytest.raises(RuntimeError, match="Validation data not found"):
        scorer(rec)
