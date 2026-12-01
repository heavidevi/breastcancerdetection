"""
core/config.py
Loads models/model_config.json and applies environment-variable overrides.
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
CONFIG_PATH = MODELS_DIR / "model_config.json"

MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "25"))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
HF_TOKEN = os.getenv("HF_TOKEN", "")          # only needed if the Hugging Face repo is private
DISCLAIMER = ("Decision-support output from a student research project. "
              "It is not a diagnosis and must not replace review by a qualified clinician.")


def load_config() -> dict:
    cfg = json.loads(CONFIG_PATH.read_text())
    for stage, env_prefix in (("stage1", "STAGE1"), ("stage2", "STAGE2"), ("stage1_5", "STAGE1_5")):
        s = cfg[stage]
        if os.getenv(f"{env_prefix}_THRESHOLD"):
            s["threshold"] = float(os.environ[f"{env_prefix}_THRESHOLD"])
            s["threshold_source"] = "env"
        if os.getenv(f"{env_prefix}_MODEL_URL"):
            s["hf_url"] = os.environ[f"{env_prefix}_MODEL_URL"]
    return cfg
