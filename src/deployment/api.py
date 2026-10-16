"""FastAPI REST application and static file serving for PointNet KITTI 3D Studio."""

import io
from pathlib import Path
from typing import List, Optional, Tuple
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
    CellStatusModel,
    PointCounts,
    StressRequest,
    StressResponse,
    StressLevelResult,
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
from src.deployment.registry import ModelRegistry, CheckpointUnavailable
from src.deployment.cells import (
    cell_key,
    ratio_to_d_level,
    m_name_to_level,
    D_RATIOS,
)
from src.deployment.drift import compute_geometric_drift

app = FastAPI(
    title="PointNet KITTI Double Sparsity 3D Studio",
    version="2.0.0",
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


def _resolve_raw_points(sample_id: Optional[str], custom_points: Optional[List[List[float]]]) -> np.ndarray:
    if sample_id:
        try:
            detail = get_sample_by_id(sample_id)
            return np.array(detail.points, dtype=np.float32)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": "not_found", "message": f"Sample '{sample_id}' not found."}
            )
    elif custom_points:
        return np.array(custom_points, dtype=np.float32)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "bad_request", "message": "Either sample_id or custom_points must be provided."}
        )


def _run_prediction(
    raw_points: np.ndarray,
    data_ratio: float,
    d_model_level: int,
    m_model_level: int
) -> PredictResponse:
    if len(raw_points) < 16:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "invalid_geometry",
                "message": f"Object contains only {len(raw_points)} points. Minimum required is 16 (ADR-09)."
            }
        )

    # 1. Dynamic physical subsampling via FPS (fixed seed 42 for deterministic evaluation)
    subsampled = subsample_points_fps(raw_points, ratio=data_ratio, seed=42)

    # 2. Model loading through manifest (strictly no random weight fallback)
    target_cell = cell_key(d_model_level, m_model_level)
    try:
        model = registry.load_model(d_level=d_model_level, m_level=m_model_level)
    except CheckpointUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "unavailable",
                "cell": exc.cell,
                "message": str(exc)
            }
        )

    # 3. PointNet forward pass & Critical Points extraction
    pred_idx, conf, probs, critical_indices, latency = predict_and_extract_critical_points(
        model=model,
        points=subsampled,
        device="cpu"
    )

    # 4. Geometric feature drift computation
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
        model_cell=target_cell
    )


@app.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    raw_statuses = registry.cell_statuses()
    cell_models = {
        k: CellStatusModel(
            available=v.available,
            seed=v.seed,
            val_macro_f1=v.val_macro_f1,
            test_macro_f1=v.test_macro_f1,
            reason=v.reason
        )
        for k, v in raw_statuses.items()
    }
    return HealthResponse(
        status="healthy",
        device=device_name,
        cells=cell_models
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
            detail={"error": "not_found", "message": f"Sample '{sample_id}' not found in registry."}
        )


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    raw_points = _resolve_raw_points(req.sample_id, req.custom_points)
    d_level = ratio_to_d_level(req.data_sparsity)
    m_level = m_name_to_level(req.model_sparsity)
    d_model_level = req.model_data_level if req.model_data_level is not None else d_level

    return _run_prediction(
        raw_points=raw_points,
        data_ratio=req.data_sparsity,
        d_model_level=d_model_level,
        m_model_level=m_level
    )


@app.post("/api/stress", response_model=StressResponse)
def stress_evaluate(req: StressRequest) -> StressResponse:
    raw_points = _resolve_raw_points(req.sample_id, req.custom_points)
    m_level = m_name_to_level(req.model_sparsity)
    d_model_level = req.model_data_level

    # Pre-verify model is available before processing levels
    target_cell = cell_key(d_model_level, m_level)
    try:
        registry.load_model(d_level=d_model_level, m_level=m_level)
    except CheckpointUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "unavailable",
                "cell": exc.cell,
                "message": str(exc)
            }
        )

    results: List[StressLevelResult] = []
    for d_lvl in [0, 1, 2, 3]:
        ratio = D_RATIOS[d_lvl]
        pred = _run_prediction(
            raw_points=raw_points,
            data_ratio=ratio,
            d_model_level=d_model_level,
            m_model_level=m_level
        )
        results.append(StressLevelResult(
            data_level=d_lvl,
            data_sparsity=ratio,
            prediction=pred
        ))

    return StressResponse(
        model_cell=target_cell,
        levels=results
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
            detail={"error": "invalid_npy", "message": f"Failed to parse .npy binary file: {str(e)}"}
        )

    try:
        detail = parse_custom_points(arr)
        return detail
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "invalid_geometry", "message": str(ve)}
        )


# Mount static assets if the UI directory exists
ui_dir = Path(__file__).resolve().parent.parent / "ui"
if ui_dir.exists():
    app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")
