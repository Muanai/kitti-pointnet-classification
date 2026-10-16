import pytest
from pydantic import ValidationError
from src.deployment.schemas import (
    PredictRequest,
    PredictResponse,
    SampleMetadata,
    SampleDetail,
    DriftReport,
    HealthResponse,
)

def test_predict_request_valid():
    req = PredictRequest(sample_id="car_01", data_sparsity=0.25, model_sparsity="m2", seed=42)
    assert req.sample_id == "car_01"
    assert req.data_sparsity == 0.25
    assert req.model_sparsity == "m2"
    assert req.seed == 42
    assert req.custom_points is None

def test_predict_request_invalid_sparsity():
    with pytest.raises(ValidationError):
        PredictRequest(sample_id="car_01", data_sparsity=0.33, model_sparsity="m2")

def test_predict_request_invalid_model_sparsity():
    with pytest.raises(ValidationError):
        PredictRequest(sample_id="car_01", data_sparsity=0.5, model_sparsity="m99")

def test_sample_metadata():
    meta = SampleMetadata(
        id="car_01",
        class_name="Car",
        point_count=120,
        dimensions=[4.2, 1.6, 1.5]
    )
    assert meta.id == "car_01"
    assert meta.class_name == "Car"

def test_health_response():
    health = HealthResponse(
        status="healthy",
        device="cpu",
        available_models=["m0", "m1", "m2", "m3"],
        cached_seeds=[42, 1337, 2026]
    )
    assert health.status == "healthy"
