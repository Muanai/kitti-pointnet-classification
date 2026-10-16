import io
import json
import numpy as np
import pytest
import torch
from pathlib import Path
from fastapi.testclient import TestClient
from src.deployment.api import app
from src.models.pointnet import PointNetMinimal
from src.deployment.registry import ModelRegistry
from src.deployment import samples

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_e2e_environment(tmp_path: Path, monkeypatch):
    samples.reset_default_presets_dir()

    # Create dummy checkpoints for d0_m0 and d1_m0
    m = PointNetMinimal(num_classes=3)
    torch.save(m.state_dict(), tmp_path / "d0_m0_seed42.pt")
    torch.save(m.state_dict(), tmp_path / "d1_m0_seed42.pt")

    manifest = {
        "selection_metric": "val_macro_f1",
        "cells": {
            "d0_m0": {"file": "d0_m0_seed42.pt", "seed": 42, "val_macro_f1": 0.85, "test_macro_f1": 0.82},
            "d1_m0": {"file": "d1_m0_seed42.pt", "seed": 42, "val_macro_f1": 0.80, "test_macro_f1": 0.78},
            "d3_m3": None
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    test_reg = ModelRegistry(str(tmp_path))
    monkeypatch.setattr("src.deployment.api.registry", test_reg)
    yield test_reg

def test_static_assets_and_health():
    # 1. Test static file serving
    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "PointNet KITTI Double Sparsity Studio" in html_res.text
    assert "./lib/three.module.min.js" in html_res.text
    assert 'id="canvas-baseline"' in html_res.text
    assert 'id="canvas-active"' in html_res.text
    assert 'id="model-unavailable-badge"' in html_res.text

    css_res = client.get("/style.css")
    assert css_res.status_code == 200
    assert "--accent-cyan" in css_res.text

    js_res = client.get("/app.js")
    assert js_res.status_code == 200
    assert "OrbitControls" in js_res.text
    assert "isCellAvailable" in js_res.text

    # 2. Test health check with 16 cells
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert health_data["status"] == "healthy"
    assert len(health_data["cells"]) == 16
    assert health_data["cells"]["d0_m0"]["available"] is True
    assert health_data["cells"]["d1_m0"]["available"] is True
    assert health_data["cells"]["d3_m3"]["available"] is False

def test_full_evaluation_cycle():
    # 1. Fetch sample presets
    samples_res = client.get("/api/samples")
    assert samples_res.status_code == 200
    sample_list = samples_res.json()
    assert len(sample_list) >= 3
    sample_id = sample_list[0]["id"]

    # 2. Test predict on available cell (d0_m0)
    pred_res = client.post("/api/predict", json={
        "sample_id": sample_id,
        "data_sparsity": 1.0,
        "model_sparsity": "m0"
    })
    assert pred_res.status_code == 200
    payload = pred_res.json()

    assert payload["predicted_class"] in ["Car", "Pedestrian", "Cyclist"]
    assert 0.0 <= payload["confidence"] <= 1.0
    assert np.isclose(sum(payload["probabilities"].values()), 1.0, atol=1e-3)
    assert payload["model_cell"] == "d0_m0"

    # Review focus checks:
    # 1. Bounded critical point indices
    crit_indices = payload["critical_point_indices"]
    n_sub = payload["point_counts"]["subsampled"]
    assert len(crit_indices) > 0
    assert all(0 <= idx < n_sub for idx in crit_indices)

    # 2. Minimum physical point threshold (ADR-09)
    assert n_sub >= 16

    # 3. No duplicate points
    pts = np.array(payload["subsampled_points"])
    assert len(pts) == len(np.unique(pts, axis=0))

    # 3. Test predict on unavailable cell (d3_m3) returns 409
    unavail_res = client.post("/api/predict", json={
        "sample_id": sample_id,
        "data_sparsity": 0.125,
        "model_sparsity": "m3"
    })
    assert unavail_res.status_code == 409
    err_body = unavail_res.json()["detail"]
    assert err_body["error"] == "unavailable"
    assert err_body["cell"] == "d3_m3"

def test_e2e_custom_upload_and_predict():
    # Generate 50 raw random points
    raw_pts = np.random.randn(50, 3).astype(np.float32)
    buf = io.BytesIO()
    np.save(buf, raw_pts)
    buf.seek(0)

    # 1. Upload
    up_res = client.post("/api/upload", files={"file": ("custom_car.npy", buf, "application/octet-stream")})
    assert up_res.status_code == 200
    custom_id = up_res.json()["id"]

    # 2. Predict on uploaded sample with available cell d1_m0 (D=50%, M=m0)
    pred_res = client.post("/api/predict", json={
        "sample_id": custom_id,
        "data_sparsity": 0.5,
        "model_sparsity": "m0"
    })
    assert pred_res.status_code == 200
    data = pred_res.json()
    assert data["point_counts"]["raw"] == 50
    assert data["point_counts"]["subsampled"] == 25
    assert data["drift"]["status"] in ["STABLE", "MODERATE", "SIGNIFICANT"]

