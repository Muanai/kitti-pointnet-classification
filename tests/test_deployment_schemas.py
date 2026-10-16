# tests/test_deployment_schemas.py
import pytest
from pydantic import ValidationError
from src.deployment.schemas import (
    PredictRequest,
    PredictResponse,
    SampleMetadata,
    SampleDetail,
    DriftReport,
    HealthResponse,
    CellStatusModel,
    StressRequest,
    StressResponse,
)

def test_predict_request_valid():
    req = PredictRequest(sample_id="car_01", data_sparsity=0.25, model_sparsity="m2")
    assert req.sample_id == "car_01"
    assert req.data_sparsity == 0.25
    assert req.model_sparsity == "m2"
    assert req.model_data_level is None
    assert req.custom_points is None

def test_predict_request_with_model_data_level():
    req = PredictRequest(sample_id="car_01", data_sparsity=0.25, model_sparsity="m0", model_data_level=0)
    assert req.model_data_level == 0

def test_predict_request_invalid_sparsity():
    with pytest.raises(ValidationError):
        PredictRequest(sample_id="car_01", data_sparsity=0.33, model_sparsity="m2")

def test_predict_request_invalid_model_sparsity():
    with pytest.raises(ValidationError):
        PredictRequest(sample_id="car_01", data_sparsity=0.5, model_sparsity="m99")

def test_stress_request_valid():
    req = StressRequest(sample_id="car_01", model_sparsity="m0", model_data_level=0)
    assert req.sample_id == "car_01"
    assert req.model_sparsity == "m0"
    assert req.model_data_level == 0

def test_health_response():
    health = HealthResponse(
        status="healthy",
        device="cpu",
        cells={
            "d0_m0": CellStatusModel(available=True, seed=42, val_macro_f1=0.85, test_macro_f1=0.82),
            "d3_m3": CellStatusModel(available=False, reason="Training in progress")
        }
    )
    assert health.status == "healthy"
    assert health.cells["d0_m0"].available is True
    assert health.cells["d3_m3"].available is False
