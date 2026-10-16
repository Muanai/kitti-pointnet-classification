import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.deployment.api import app

client = TestClient(app)

def test_full_evaluation_cycle():
    # 1. Fetch sample presets
    samples_res = client.get("/api/samples")
    assert samples_res.status_code == 200
    samples = samples_res.json()
    assert len(samples) >= 3
    sample_id = samples[0]["id"]

    # 2. Test predict across all 4 sparsity tiers and all 4 model tiers
    for ratio in [1.0, 0.5, 0.25, 0.125]:
        for model_tier in ["m0", "m1", "m2", "m3"]:
            pred_res = client.post("/api/predict", json={
                "sample_id": sample_id,
                "data_sparsity": ratio,
                "model_sparsity": model_tier,
                "seed": 42
            })
            assert pred_res.status_code == 200, f"Failed on ratio={ratio}, model={model_tier}"
            payload = pred_res.json()
            
            assert payload["predicted_class"] in ["Car", "Pedestrian", "Cyclist"]
            assert 0.0 <= payload["confidence"] <= 1.0
            assert np.isclose(sum(payload["probabilities"].values()), 1.0, atol=1e-3)
            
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

    # 3. Test static file serving
    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "PointNet KITTI Double Sparsity Studio" in html_res.text
    assert 'id="canvas-baseline"' in html_res.text
    assert 'id="canvas-active"' in html_res.text

    css_res = client.get("/style.css")
    assert css_res.status_code == 200
    assert "--accent-cyan" in css_res.text

    js_res = client.get("/app.js")
    assert js_res.status_code == 200
    assert "OrbitControls" in js_res.text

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
    
    # 2. Predict on uploaded sample at 25% data sparsity
    pred_res = client.post("/api/predict", json={
        "sample_id": custom_id,
        "data_sparsity": 0.25,
        "model_sparsity": "m1",
        "seed": 1337
    })
    assert pred_res.status_code == 200
    data = pred_res.json()
    assert data["point_counts"]["raw"] == 50
    assert data["point_counts"]["subsampled"] == max(16, int(np.ceil(0.25 * 50)))
    assert data["drift"]["status"] in ["STABLE", "MODERATE", "SIGNIFICANT"]
