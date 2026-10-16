# tests/test_deployment_api.py
import io
import json
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from pathlib import Path

from src.deployment.api import app, registry
from src.models.pointnet import PointNetMinimal
from src.deployment.registry import ModelRegistry

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_test_registry(tmp_path: Path, monkeypatch):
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

def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "cells" in data
    assert len(data["cells"]) == 16
    assert data["cells"]["d0_m0"]["available"] is True
    assert data["cells"]["d3_m3"]["available"] is False
    assert "cached_seeds" not in data

def test_api_samples_list():
    res = client.get("/api/samples")
    assert res.status_code == 200
    samples = res.json()
    assert len(samples) >= 1

def test_api_predict_matched_uses_d_trained_model():
    payload = {
        "sample_id": "car_dense_01",
        "data_sparsity": 0.5,
        "model_sparsity": "m0"
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_class"] in ["Car", "Pedestrian", "Cyclist"]
    assert data["model_cell"] == "d1_m0"
    assert "probabilities" in data
    assert "critical_point_indices" in data
    assert len(data["subsampled_points"]) >= 16

def test_api_predict_unavailable_cell_is_409():
    payload = {
        "sample_id": "car_dense_01",
        "data_sparsity": 0.125,
        "model_sparsity": "m3"
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 409
    body = res.json()["detail"]
    assert body["error"] == "unavailable"
    assert body["cell"] == "d3_m3"

def test_api_predict_missing_sample_and_points():
    payload = {
        "data_sparsity": 0.5,
        "model_sparsity": "m0"
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code in [400, 422]

def test_api_stress_returns_four_levels_same_model():
    payload = {
        "sample_id": "car_dense_01",
        "model_sparsity": "m0",
        "model_data_level": 0
    }
    res = client.post("/api/stress", json=payload)
    assert res.status_code == 200
    d = res.json()
    assert d["model_cell"] == "d0_m0"
    assert len(d["levels"]) == 4
    assert [l["data_level"] for l in d["levels"]] == [0, 1, 2, 3]
    for l in d["levels"]:
        p = l["prediction"]
        assert all(0 <= i < p["point_counts"]["subsampled"] for i in p["critical_point_indices"])
        assert abs(sum(p["probabilities"].values()) - 1.0) < 1e-4

def test_api_stress_unavailable_model_is_409():
    payload = {
        "sample_id": "car_dense_01",
        "model_sparsity": "m3",
        "model_data_level": 3
    }
    res = client.post("/api/stress", json=payload)
    assert res.status_code == 409
    assert res.json()["detail"]["cell"] == "d3_m3"

def test_api_stress_tiny_object_all_levels_have_16_points():
    pts = np.random.randn(16, 3).tolist()
    payload = {
        "custom_points": pts,
        "model_sparsity": "m0",
        "model_data_level": 0
    }
    res = client.post("/api/stress", json=payload)
    assert res.status_code == 200
    counts = [l["prediction"]["point_counts"]["subsampled"] for l in res.json()["levels"]]
    assert counts == [16, 16, 16, 16]

def test_api_upload_valid_npy():
    arr = np.random.randn(35, 3).astype(np.float32)
    buf = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)
    
    files = {"file": ("test_object.npy", buf, "application/octet-stream")}
    res = client.post("/api/upload", files=files)
    assert res.status_code == 200
    data = res.json()
    assert data["raw_points"] == 35
    assert data["id"].startswith("custom_")
