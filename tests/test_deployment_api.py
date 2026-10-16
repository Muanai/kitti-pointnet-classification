import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.deployment.api import app

client = TestClient(app)

def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "available_models" in data

def test_api_samples_list():
    res = client.get("/api/samples")
    assert res.status_code == 200
    samples = res.json()
    assert len(samples) >= 3
    sample_ids = [s["id"] for s in samples]
    assert "car_dense_01" in sample_ids

def test_api_sample_detail_found():
    res = client.get("/api/samples/car_dense_01")
    assert res.status_code == 200
    data = res.json()
    assert data["id"] == "car_dense_01"
    assert len(data["points"]) >= 16

def test_api_sample_detail_not_found():
    res = client.get("/api/samples/non_existent_999")
    assert res.status_code == 404

def test_api_predict_preset_sample():
    payload = {
        "sample_id": "car_dense_01",
        "data_sparsity": 0.5,
        "model_sparsity": "m0",
        "seed": 42
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_class"] in ["Car", "Pedestrian", "Cyclist"]
    assert "probabilities" in data
    assert "critical_point_indices" in data
    assert "subsampled_points" in data
    assert len(data["subsampled_points"]) >= 16
    assert data["drift"]["status"] in ["STABLE", "MODERATE", "SIGNIFICANT"]

def test_api_predict_missing_sample_and_points():
    payload = {
        "data_sparsity": 0.5,
        "model_sparsity": "m0",
        "seed": 42
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code in [400, 422]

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
