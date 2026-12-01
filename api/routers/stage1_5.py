"""POST /api/predict_stage1_5  — mammogram image (multipart upload)."""
from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from api.dependencies import artifacts
from api.schemas import ImagingResponse
from core import validation
from core.config import DISCLAIMER, MAX_IMAGE_MB
from core.imaging import BadImage

router = APIRouter()
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg"}


@router.post("/predict_stage1_5", response_model=ImagingResponse, tags=["Stage 1.5"])
async def predict_stage1_5(file: UploadFile = File(..., description="PNG or JPEG of a full mammogram")):
    model = artifacts["stage1_5"]
    if model is None:
        raise HTTPException(503, "Stage 1.5 imaging model is not available on this server: "
                                 + artifacts["errors"].get("stage1_5", "not configured"))
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported file type {file.content_type!r}. Upload a PNG or JPEG.")
    limit = int(MAX_IMAGE_MB * 1024 * 1024)
    chunks = bytearray()
    while True:
        chunk = await file.read(min(1024 * 1024, limit + 1 - len(chunks)))
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > limit:
            raise HTTPException(413, f"Image larger than {MAX_IMAGE_MB:g} MB.")
    try:
        prob = await run_in_threadpool(model.predict_malignant_probability, bytes(chunks))
    except BadImage as e:
        raise HTTPException(422, str(e))

    cfg = artifacts["config"]["stage1_5"]
    thr = float(cfg["threshold"])
    return ImagingResponse(
        stage="stage1_5",
        probability=round(prob, 6),
        flag="SUSPICIOUS_REFER_FOR_BIOPSY" if prob >= thr else "LIKELY_BENIGN_MONITOR",
        threshold=thr,
        threshold_source=cfg["threshold_source"],
        confidence_band=validation.confidence_band(prob, thr, artifacts["config"]["borderline_fraction"]),
        warnings=["This model was trained on full mammogram images. Upload a full mammogram, not a cropped lesion."],
        gradcam_image=None,
        model_version=cfg["version"],
        disclaimer=DISCLAIMER,
    )
