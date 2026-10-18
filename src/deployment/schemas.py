"""Pydantic schemas and data transfer models for 3D Studio API."""

from typing import List, Optional, Dict, Literal
from pydantic import BaseModel, Field, field_validator

DataSparsityRatio = Literal[1.0, 0.5, 0.25, 0.125]
ModelSparsityLevel = Literal["m0", "m1", "m2", "m3"]

class PredictRequest(BaseModel):
    sample_id: Optional[str] = Field(None, description="Preset sample identifier")
    custom_points: Optional[List[List[float]]] = Field(None, description="Inline custom point coordinates [[x,y,z], ...]")
    data_sparsity: float = Field(1.0, description="Data sparsity ratio: 1.0, 0.5, 0.25, or 0.125")
    model_sparsity: str = Field("m0", description="Model sparsity level: m0, m1, m2, or m3")

    @field_validator("data_sparsity")
    @classmethod
    def validate_data_sparsity(cls, v: float) -> float:
        valid_ratios = {1.0, 0.5, 0.25, 0.125}
        if v not in valid_ratios:
            raise ValueError(f"data_sparsity must be one of {valid_ratios}, got {v}")
        return v

    @field_validator("model_sparsity")
    @classmethod
    def validate_model_sparsity(cls, v: str) -> str:
        valid_levels = {"m0", "m1", "m2", "m3"}
        v_clean = v.lower()
        if v_clean not in valid_levels:
            raise ValueError(f"model_sparsity must be one of {valid_levels}, got {v}")
        return v_clean


class PointCounts(BaseModel):
    raw: int
    subsampled: int
    critical: int


class DriftReport(BaseModel):
    psi_score: float
    status: Literal["STABLE", "MODERATE", "SIGNIFICANT"]
    metric_details: Optional[Dict[str, float]] = None


class PredictResponse(BaseModel):
    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: Dict[str, float]
    subsampled_points: List[List[float]]
    critical_point_indices: List[int]
    point_counts: PointCounts
    latency_ms: float
    drift: DriftReport
    model_cell: str


class SampleMetadata(BaseModel):
    id: str
    class_name: str
    point_count: int
    dimensions: List[float] = Field(default_factory=list, description="[length, width, height] in meters")
    behavior: Optional[str] = None


class SampleDetail(BaseModel):
    id: str
    class_name: str
    raw_points: int
    points: List[List[float]]
    dimensions: Optional[List[float]] = None
    behavior: Optional[str] = None


class CellStatusModel(BaseModel):
    available: bool
    seed: Optional[int] = None
    val_macro_f1: Optional[float] = None
    test_macro_f1: Optional[float] = None
    reason: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    device: str
    cells: Dict[str, CellStatusModel]
