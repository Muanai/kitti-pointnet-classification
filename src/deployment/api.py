"""FastAPI REST application and static file serving for PointNet KITTI 3D Studio."""

import io
from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, UploadFile, File, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.deployment.schemas import (
    PredictRequest,
    PredictResponse,
    SampleMetadata,
    SampleDetail,
    HealthResponse,
    PointCounts,
)
from src.deployment.samples import (
    get_curated_samples,
    get_sample_by_id,
    parse_custom_points,
)
from src.deployment.inference import (
    subsample_points_fps,
    predict_and_extract_critical_points,
    CLASSES,
)
from src.deployment.registry import ModelRegistry
from src.deployment.drift import compute_geometric_drift

app = FastAPI(
    title="PointNet KITTI Double Sparsity 3D Studio",
    version="1.0.0",
    description="Interactive 3D inference and evaluation studio for PointNet under double sparsity."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

registry = ModelRegistry()


@app.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return HealthResponse(
        status="healthy",
        device=device_name,
        available_models=registry.get_available_models(),
        cached_seeds=[42, 1337, 2026]
    )


@app.get("/api/samples", response_model=List[SampleMetadata])
def list_samples() -> List[SampleMetadata]:
    return get_curated_samples()


@app.get("/api/samples/{sample_id}", response_model=SampleDetail)
def get_sample(sample_id: str) -> SampleDetail:
    try:
        return get_sample_by_id(sample_id)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample '{sample_id}' not found in registry."
        )


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    # 1. Resolve raw input points
    if req.sample_id:
        try:
            detail = get_sample_by_id(req.sample_id)
            raw_points = np.array(detail.points, dtype=np.float32)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Sample '{req.sample_id}' not found."
            )
    elif req.custom_points:
        raw_points = np.array(req.custom_points, dtype=np.float32)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either sample_id or custom_points must be provided."
        )

    # Review Focus: Validate physical point threshold (ADR-09)
    if len(raw_points) < 16:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Object contains only {len(raw_points)} points. Minimum required is 16 (ADR-09)."
        )

    # 2. Dynamic physical subsampling via FPS
    subsampled = subsample_points_fps(raw_points, ratio=req.data_sparsity, seed=req.seed)
    
    # 3. Model loading with graceful fallback
    model, is_fallback, fallback_warning = registry.load_model(req.model_sparsity, req.seed)
    
    # 4. PointNet forward pass & Critical Points extraction
    pred_idx, conf, probs, critical_indices, latency = predict_and_extract_critical_points(
        model=model,
        points=subsampled,
        device="cpu"
    )
    
    # 5. Geometric feature drift computation
    drift_report = compute_geometric_drift(subsampled)
    
    return PredictResponse(
        predicted_class=CLASSES[pred_idx],
        predicted_index=pred_idx,
        confidence=conf,
        probabilities=probs,
        subsampled_points=subsampled.tolist(),
        critical_point_indices=critical_indices,
        point_counts=PointCounts(
            raw=len(raw_points),
            subsampled=len(subsampled),
            critical=len(critical_indices)
        ),
        latency_ms=round(latency, 2),
        drift=drift_report,
        fallback_warning=fallback_warning
    )


@app.post("/api/upload", response_model=SampleDetail)
async def upload_custom_file(file: UploadFile = File(...)) -> SampleDetail:
    content = await file.read()
    filename = file.filename or "upload.npy"
    
    try:
        buf = io.BytesIO(content)
        arr = np.load(buf, allow_pickle=False)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse .npy binary file: {str(e)}"
        )
        
    try:
        detail = parse_custom_points(arr)
        return detail
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ve)
        )


# Mount static assets if the UI directory exists
ui_dir = Path(__file__).resolve().parent.parent / "ui"
if ui_dir.exists():
    app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")
