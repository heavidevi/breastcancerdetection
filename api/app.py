"""
api/app.py
FastAPI entrypoint. Models load once at startup (lifespan). Docs: /docs  OpenAPI: /openapi.json
Run: uvicorn api.app:app --host 0.0.0.0 --port $PORT
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.dependencies import load_all_artifacts
from api.routers import meta, ocr, stage1, stage1_5, stage2
from core.config import BASE_DIR, CORS_ORIGINS

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all_artifacts()
    yield


app = FastAPI(title="Breast Cancer Risk Stratification API", version="1.0.0",
              description="Three-stage decision-support API (student project). Not a diagnostic device.",
              lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
FRONTEND_ASSETS = FRONTEND_DIST / "assets"
if FRONTEND_ASSETS.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_ASSETS), name="frontend-assets")


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"),
               "message": e["msg"].removeprefix("Value error, ")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Validation failed", "errors": errors})


for r in (meta.router, stage1.router, stage1_5.router, stage2.router, ocr.router):
    app.include_router(r, prefix="/api")


@app.get("/", include_in_schema=False)
def home():
    """Serve the React build when present, otherwise the original single-file demo."""
    react_index = FRONTEND_DIST / "index.html"
    if react_index.is_file():
        return FileResponse(react_index)
    return FileResponse(BASE_DIR / "static" / "index.html")
