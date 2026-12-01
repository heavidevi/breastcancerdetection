"""
api/dependencies.py
Loads every model ONCE at startup and keeps it in memory (never inside a request).

Order for each model file:
  1. use models/<file> if it exists locally (the zip ships the two small tabular models)
  2. otherwise download it from the Hugging Face URL in models/model_config.json
     (or the STAGE*_MODEL_URL environment variable)
If a sha256 is configured the file must match it, otherwise loading is refused.
A model that cannot be loaded does NOT stop the API: its routes answer 503 and
/api/health says which model is missing.
"""
import hashlib
import logging
from pathlib import Path
from typing import Optional

import joblib
import requests

from core.config import HF_TOKEN, MODELS_DIR, load_config

log = logging.getLogger("breast-api")

artifacts: dict = {"config": None, "stage1": None, "stage2": None, "stage1_5": None, "errors": {}}


def blob_to_resolve(url: str) -> str:
    """A Hugging Face page URL (.../blob/main/file) is not downloadable; .../resolve/main/file is."""
    return url.replace("/blob/", "/resolve/")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_file(stage_cfg: dict) -> Optional[Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / stage_cfg["model_file"]
    if not path.exists():
        url = stage_cfg.get("hf_url")
        if not url:
            return None
        headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
        log.info("Downloading %s", url)
        with requests.get(blob_to_resolve(url), headers=headers, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    expected = stage_cfg.get("sha256")
    if expected and _sha256(path) != expected:
        raise RuntimeError(f"{path.name}: sha256 does not match model_config.json (wrong or modified file)")
    return path


def load_all_artifacts() -> None:
    cfg = load_config()
    artifacts["config"] = cfg
    artifacts["errors"] = {}

    for stage in ("stage1", "stage2"):
        try:
            path = ensure_file(cfg[stage])
            if path is None:
                raise FileNotFoundError(f"models/{cfg[stage]['model_file']} not found and no download URL set")
            artifacts[stage] = joblib.load(path)       # only ever load files from YOUR OWN repository
            log.info("%s loaded from %s", stage, path.name)
        except Exception as e:                           # noqa: BLE001 - keep the API up, report in /health
            artifacts[stage] = None
            artifacts["errors"][stage] = f"{type(e).__name__}: {e}"
            log.error("Could not load %s: %s", stage, e)

    if cfg["stage1_5"].get("enabled", True):
        try:
            from core.imaging import ImagingModel          # lazy: onnxruntime is optional
            path = ensure_file(cfg["stage1_5"])
            if path is None:
                raise FileNotFoundError(
                    f"models/{cfg['stage1_5']['model_file']} not found and no download URL set")
            artifacts["stage1_5"] = ImagingModel(path, cfg["stage1_5"])
            log.info("stage1_5 loaded from %s", path.name)
        except Exception as e:                           # noqa: BLE001
            artifacts["stage1_5"] = None
            artifacts["errors"]["stage1_5"] = f"{type(e).__name__}: {e}"
            log.warning("Stage 1.5 not available: %s", e)

    for stage in ("stage1", "stage2", "stage1_5"):
        if cfg[stage].get("threshold_source") == "PLACEHOLDER":
            log.warning("%s uses a PLACEHOLDER threshold (%s). Set the tuned value from the notebook.",
                        stage, cfg[stage]["threshold"])
