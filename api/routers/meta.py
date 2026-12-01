"""Helper routes the frontend can use to build forms and show server status."""
import sklearn
from fastapi import APIRouter

from api.dependencies import artifacts
from core import bcsc
from core.stage2_features import ENGINEERED, MUST_BE_POSITIVE, RAW_FEATURES

router = APIRouter()


@router.get("/health", tags=["Meta"])
def health():
    loaded = {s: artifacts[s] is not None for s in ("stage1", "stage2", "stage1_5")}
    ready = all(loaded.values())
    return {"status": "ok" if ready else "degraded", "ready": ready,
            "models_loaded": loaded, "errors": artifacts["errors"],
            "sklearn_version": sklearn.__version__}


@router.get("/models", tags=["Meta"])
def models():
    cfg = artifacts["config"] or {}
    return {s: {"version": cfg[s]["version"], "threshold": cfg[s]["threshold"],
                "threshold_source": cfg[s]["threshold_source"], "loaded": artifacts[s] is not None,
                "validation": cfg[s].get("validation")}
            for s in ("stage1", "stage2", "stage1_5") if s in cfg}


@router.get("/meta/stage1-options", tags=["Meta"])
def stage1_options():
    """Every Stage 1 question with its allowed codes and labels (build dropdowns from this)."""
    return {"sex": {"label": "Sex", "options": [{"code": "female", "label": "Female"},
                                                {"code": "male", "label": "Male"}]},
            **bcsc.options_payload()}


@router.get("/meta/stage2-fields", tags=["Meta"])
def stage2_fields():
    return {"fields": RAW_FEATURES, "must_be_greater_than_zero": sorted(MUST_BE_POSITIVE),
            "computed_by_server": ENGINEERED,
            "note": "Send the 30 raw measurements only. The server computes the 3 engineered features."}
