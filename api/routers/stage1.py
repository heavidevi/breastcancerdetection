"""POST /api/predict_stage1  — risk-factor screening (BCSC)."""
import pandas as pd
from fastapi import APIRouter, HTTPException

from api.dependencies import artifacts
from api.schemas import PredictionResponse, Stage1Request
from core import bcsc, validation
from core.config import DISCLAIMER
from core.explain import stage1_drivers

router = APIRouter()


@router.post("/predict_stage1", response_model=PredictionResponse, tags=["Stage 1"])
def predict_stage1(payload: Stage1Request):
    model = artifacts["stage1"]
    if model is None:
        raise HTTPException(503, f"Stage 1 model not loaded: {artifacts['errors'].get('stage1', 'unknown reason')}")
    try:
        validation.check_stage1_scope(payload.sex)
    except validation.ScopeError as e:
        raise HTTPException(422, str(e))

    cfg = artifacts["config"]["stage1"]
    row, warnings = validation.normalize_stage1(payload.model_dump())
    if cfg["threshold_source"] == "PLACEHOLDER":
        warnings.append("The Stage 1 decision threshold is a placeholder; treat this flag as demo-only.")
    df = pd.DataFrame([row])[list(model.feature_names_in_)]
    prob = float(model.predict_proba(df)[0, 1])
    thr = float(cfg["threshold"])

    return PredictionResponse(
        stage="stage1",
        probability=round(prob, 6),
        flag="HIGH_RISK_REFER_FOR_IMAGING" if prob >= thr else "LOW_RISK_ROUTINE_FOLLOWUP",
        threshold=thr,
        threshold_source=cfg["threshold_source"],
        confidence_band=validation.confidence_band(prob, thr, artifacts["config"]["borderline_fraction"],
                                                   validation.count_unknown(row)),
        top_drivers=stage1_drivers(model, df),
        explanation_method="xgboost_contributions_log_odds",
        warnings=warnings,
        normalized_inputs=row,
        model_version=cfg["version"],
        disclaimer=DISCLAIMER,
    )
