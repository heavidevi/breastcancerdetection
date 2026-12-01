import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

# Work on a temp copy of models/ so tests can add a dummy Stage 1.5 ONNX file without touching the repo.
_tmp = Path(tempfile.mkdtemp(prefix="models_test_"))
for f in (ROOT / "models").iterdir():
    if f.is_file():
        shutil.copy(f, _tmp / f.name)
os.environ["MODELS_DIR"] = str(_tmp)

try:
    from make_dummy_onnx import build
    cfg = json.loads((_tmp / "model_config.json").read_text())
    build(_tmp / cfg["stage1_5"]["model_file"])
    HAVE_ONNX = True
except ImportError:
    HAVE_ONNX = False


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from api.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def have_onnx():
    return HAVE_ONNX
