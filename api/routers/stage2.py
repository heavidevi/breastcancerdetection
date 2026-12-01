"""POST /api/predict_stage2  — FNA cytology diagnostic support (WDBC)."""
import pandas as pd
from fastapi import APIRouter, HTTPException

from api.dependencies import artifacts
from api.schemas import PredictionResponse, Stage2Request
from core import validation
from core.config import DISCLAIMER
from core.explain import stage2_drivers
from core.stage2_features import RAW_FEATURES, add_engineered

router = APIRouter()


@router.post("/predict_stage2", response_model=PredictionResponse, tags=["Stage 2"])
def predict_stage2(payload: Stage2Request):
    model = artifacts["stage2"]
    if model is None:
        raise HTTPException(503, f"Stage 2 model not loaded: {artifacts['errors'].get('stage2', 'unknown reason')}")

    cfg = artifacts["config"]["stage2"]
    raw = pd.DataFrame([payload.model_dump()])[RAW_FEATURES]
    prob = float(model.predict_proba(add_engineered(raw))[0, 1])
    thr = float(cfg["threshold"])

    scaler = model.named_steps["scaler"]
    warnings = validation.stage2_range_warnings(raw.iloc[0], scaler.center_[:30], scaler.scale_[:30], RAW_FEATURES)
    if cfg["threshold_source"] == "PLACEHOLDER":
        warnings.append("The Stage 2 decision threshold is a placeholder; treat this flag as demo-only.")

    return PredictionResponse(
        stage="stage2",
        probability=round(prob, 6),
        flag="MALIGNANT" if prob >= thr else "BENIGN",
        threshold=thr,
        threshold_source=cfg["threshold_source"],
        confidence_band=validation.confidence_band(prob, thr, artifacts["config"]["borderline_fraction"]),
        top_drivers=stage2_drivers(model, raw, prob),
        explanation_method="occlusion_replace_with_training_median",
        warnings=warnings,
        model_version=cfg["version"],
        disclaimer=DISCLAIMER,
    )
