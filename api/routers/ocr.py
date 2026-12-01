"""POST /api/ocr-extract — intentionally NOT implemented yet (see docs/ROUTES.md)."""
from fastapi import APIRouter, File, HTTPException, UploadFile

router = APIRouter()


@router.post("/ocr-extract", tags=["OCR (not available)"], include_in_schema=True)
async def ocr_extract(file: UploadFile = File(...)):
    raise HTTPException(
        501,
        "OCR is not implemented. The trained Stage 1 model asks questionnaire/mammography-report fields "
        "(menopausal status, BI-RADS density, family history ...), not blood-test values, so a blood "
        "report cannot fill it in. Use the manual form (GET /api/meta/stage1-options).")
