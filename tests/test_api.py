import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from core import bcsc
from core.stage2_features import MODEL_COLUMNS, RAW_FEATURES, add_engineered

LOW = dict(sex="female", menopaus=0, agegrp=2, density=1, race=1, Hispanic=0, bmi=1,
           agefirst=0, nrelbc=0, brstproc=0, lastmamm=0, surgmeno=9, hrt=9)
HIGH = dict(sex="female", menopaus=1, agegrp=7, density=4, race=1, Hispanic=0, bmi=4,
            agefirst=1, nrelbc=2, brstproc=1, lastmamm=1, surgmeno=0, hrt=1)


def _wdbc_rows():
    """Real WDBC rows from scikit-learn's bundled copy (no network). sklearn codes malignant as 0."""
    from sklearn.datasets import load_breast_cancer
    df = load_breast_cancer(as_frame=True).frame

    def conv(c):
        if c.startswith("mean "): return c[5:].replace(" ", "_") + "_mean"
        if c.endswith(" error"): return c[:-6].replace(" ", "_") + "_se"
        if c.startswith("worst "): return c[6:].replace(" ", "_") + "_worst"
        return c
    df = df.rename(columns={c: conv(c) for c in df.columns})
    mal = df[df["target"] == 0].iloc[0][RAW_FEATURES].to_dict()
    ben = df[df["target"] == 1].iloc[0][RAW_FEATURES].to_dict()
    return mal, ben


def _png(color, size=(300, 260)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


# ---------------- meta ----------------
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"]["stage1"] and body["models_loaded"]["stage2"]


def test_models_endpoint(client):
    body = client.get("/api/models").json()
    assert body["stage1"]["loaded"] and body["stage2"]["loaded"]
    assert body["stage1"]["threshold_source"] in ("PLACEHOLDER", "env", "notebook")


def test_stage1_options_match_trained_model(client):
    """The allowed codes in the API must equal the categories the model was trained on."""
    from api.dependencies import artifacts
    enc = artifacts["stage1"].named_steps["preprocessor"].named_transformers_["categorical"].named_steps["onehot"]
    trained = {f: sorted(int(c) for c in cats) for f, cats in zip(bcsc.FEATURE_ORDER, enc.categories_)}
    opts = client.get("/api/meta/stage1-options").json()
    for field in bcsc.FEATURE_ORDER:
        assert sorted(o["code"] for o in opts[field]["options"]) == trained[field], field
    assert list(artifacts["stage1"].feature_names_in_) == bcsc.FEATURE_ORDER


def test_stage2_columns_match_trained_model():
    from api.dependencies import artifacts
    assert list(artifacts["stage2"].feature_names_in_) == MODEL_COLUMNS


# ---------------- stage 1 ----------------
def test_stage1_happy_path(client):
    r = client.post("/api/predict_stage1", json=HIGH)
    assert r.status_code == 200, r.text
    b = r.json()
    assert 0 < b["probability"] < 1
    assert b["flag"] in ("HIGH_RISK_REFER_FOR_IMAGING", "LOW_RISK_ROUTINE_FOLLOWUP")
    assert len(b["top_drivers"]) == 5 and b["top_drivers"][0]["feature"] in bcsc.FEATURE_ORDER
    assert b["model_version"] and b["disclaimer"] and b["explanation_method"]


def test_stage1_high_risk_profile_scores_above_low_risk_profile(client):
    lo = client.post("/api/predict_stage1", json=LOW).json()["probability"]
    hi = client.post("/api/predict_stage1", json=HIGH).json()["probability"]
    assert hi > lo


def test_stage1_matches_direct_model_call(client):
    from api.dependencies import artifacts
    m = artifacts["stage1"]
    row = {k: v for k, v in HIGH.items() if k != "sex"}
    direct = float(m.predict_proba(pd.DataFrame([row])[list(m.feature_names_in_)])[0, 1])
    api = client.post("/api/predict_stage1", json=HIGH).json()["probability"]
    assert api == pytest.approx(direct, abs=1e-6)


def test_stage1_male_is_rejected(client):
    r = client.post("/api/predict_stage1", json={**HIGH, "sex": "male"})
    assert r.status_code == 422
    assert "women" in r.json()["detail"]


def test_stage1_invalid_code_is_rejected(client):
    r = client.post("/api/predict_stage1", json={**HIGH, "agegrp": 11})
    assert r.status_code == 422
    assert any(e["field"] == "agegrp" for e in r.json()["errors"])


def test_stage1_unknown_field_and_missing_field_rejected(client):
    assert client.post("/api/predict_stage1", json={**HIGH, "age": 50}).status_code == 422
    bad = {k: v for k, v in HIGH.items() if k != "density"}
    r = client.post("/api/predict_stage1", json=bad)
    assert r.status_code == 422 and any(e["field"] == "density" for e in r.json()["errors"])


def test_stage1_premenopausal_normalisation(client):
    messy = {**LOW, "surgmeno": 1, "hrt": 1}
    r = client.post("/api/predict_stage1", json=messy).json()
    clean = client.post("/api/predict_stage1", json=LOW).json()
    assert r["normalized_inputs"]["surgmeno"] == 9 and r["normalized_inputs"]["hrt"] == 9
    assert any("set to 9" in w for w in r["warnings"])
    assert r["probability"] == pytest.approx(clean["probability"], abs=1e-9)


def test_stage1_many_unknowns_lowers_confidence(client):
    unk = {**HIGH, "density": 9, "race": 9, "Hispanic": 9, "bmi": 9, "agefirst": 9}
    r = client.post("/api/predict_stage1", json=unk).json()
    assert r["confidence_band"] == "low_confidence_review_needed"
    assert any("density" in w.lower() for w in r["warnings"])


# ---------------- stage 2 ----------------
def test_stage2_malignant_and_benign_examples(client):
    mal, ben = _wdbc_rows()
    rm = client.post("/api/predict_stage2", json=mal)
    rb = client.post("/api/predict_stage2", json=ben)
    assert rm.status_code == 200 and rb.status_code == 200, rm.text + rb.text
    assert rm.json()["flag"] == "MALIGNANT" and rm.json()["probability"] > 0.9
    assert rb.json()["flag"] == "BENIGN" and rb.json()["probability"] < 0.3
    assert len(rm.json()["top_drivers"]) == 5


def test_stage2_matches_direct_model_call(client):
    from api.dependencies import artifacts
    mal, _ = _wdbc_rows()
    direct = float(artifacts["stage2"].predict_proba(add_engineered(pd.DataFrame([mal])[RAW_FEATURES]))[0, 1])
    api = client.post("/api/predict_stage2", json=mal).json()["probability"]
    assert api == pytest.approx(direct, abs=1e-6)


def test_stage2_validation(client):
    mal, _ = _wdbc_rows()
    assert client.post("/api/predict_stage2", json={k: v for k, v in mal.items() if k != "area_mean"}).status_code == 422
    assert client.post("/api/predict_stage2", json={**mal, "radius_mean": 0}).status_code == 422
    assert client.post("/api/predict_stage2", json={**mal, "concavity_mean": -0.1}).status_code == 422
    assert client.post("/api/predict_stage2", json={**mal, "extra_col": 1}).status_code == 422
    assert client.post("/api/predict_stage2", json={**mal, "radius_mean": "abc"}).status_code == 422


def test_stage2_far_out_of_range_value_warns(client):
    mal, _ = _wdbc_rows()
    r = client.post("/api/predict_stage2", json={**mal, "area_mean": 90000.0}).json()
    assert any("area_mean" in w for w in r["warnings"])


# ---------------- stage 1.5 ----------------
def test_stage1_5_image_flow(client, have_onnx):
    if not have_onnx:
        pytest.skip("onnx/onnxruntime not installed")
    dark = client.post("/api/predict_stage1_5", files={"file": ("a.png", _png((0, 0, 0)), "image/png")})
    bright = client.post("/api/predict_stage1_5", files={"file": ("b.png", _png((255, 255, 255)), "image/png")})
    assert dark.status_code == 200 and bright.status_code == 200, dark.text
    assert bright.json()["probability"] > dark.json()["probability"]
    assert bright.json()["flag"] == "SUSPICIOUS_REFER_FOR_BIOPSY"
    assert dark.json()["flag"] == "LIKELY_BENIGN_MONITOR"


def test_stage1_5_bad_uploads(client, have_onnx):
    if not have_onnx:
        pytest.skip("onnx/onnxruntime not installed")
    assert client.post("/api/predict_stage1_5", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/api/predict_stage1_5", files={"file": ("a.png", b"not an image", "image/png")}).status_code == 422
    big = b"0" * (26 * 1024 * 1024)
    assert client.post("/api/predict_stage1_5", files={"file": ("a.png", big, "image/png")}).status_code == 413
    assert client.post("/api/predict_stage1_5").status_code == 422


def test_stage1_5_returns_503_when_model_missing(client, monkeypatch):
    from api import dependencies
    monkeypatch.setitem(dependencies.artifacts, "stage1_5", None)
    r = client.post("/api/predict_stage1_5", files={"file": ("a.png", _png((9, 9, 9)), "image/png")})
    assert r.status_code == 503


# ---------------- misc ----------------
def test_ocr_is_honest_about_not_being_implemented(client):
    r = client.post("/api/ocr-extract", files={"file": ("r.png", _png((1, 1, 1)), "image/png")})
    assert r.status_code == 501


def test_sha256_check_refuses_a_modified_model_file(tmp_path, monkeypatch):
    from api import dependencies
    f = tmp_path / "m.bin"
    f.write_bytes(b"abc")
    monkeypatch.setattr(dependencies, "MODELS_DIR", tmp_path)
    with pytest.raises(RuntimeError):
        dependencies.ensure_file({"model_file": "m.bin", "sha256": "0" * 64})


def test_blob_url_is_converted_to_resolve_url():
    from api.dependencies import blob_to_resolve
    assert blob_to_resolve("https://huggingface.co/u/r/blob/main/x.pkl") == "https://huggingface.co/u/r/resolve/main/x.pkl"


def test_home_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Breast Cancer Risk Screening" in r.text
    assert "/api/predict_stage1" in r.text


# ---------------- stage 1.5 preprocessing ----------------
def test_resize_matches_tensorflow_golden_values():
    """Expected values were produced by tf.image.resize (TensorFlow 2.21) on the same input."""
    from core.imaging import tf_bilinear_resize
    a = np.arange(35, dtype=np.float32).reshape(7, 5) ** 1.3
    expected = np.array([[5.6245, 7.9329, 10.5344, 13.3354],
                         [34.1699, 37.8887, 41.69, 45.57],
                         [71.9546, 76.3414, 80.7852, 85.2842]], dtype=np.float32)
    assert np.allclose(tf_bilinear_resize(a, 3, 4), expected, atol=1e-3)


def test_preprocessing_shape_range_and_gray_copy(client, have_onnx):
    if not have_onnx:
        pytest.skip("onnx/onnxruntime not installed")
    from api.dependencies import artifacts
    rng = np.random.default_rng(0)
    big = Image.fromarray(rng.integers(0, 256, (1500, 1100), dtype=np.uint8), "L")   # large, grayscale
    buf = io.BytesIO(); big.save(buf, format="JPEG"); data = buf.getvalue()
    x = artifacts["stage1_5"]._prepare(data)
    assert x.shape == (1, 224, 224, 3) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 255.0 and x.max() > 1.0            # raw 0-255, not rescaled
    assert np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 1], x[..., 2])


def test_full_size_mammogram_upload_and_colour_upload(client, have_onnx):
    if not have_onnx:
        pytest.skip("onnx/onnxruntime not installed")
    rng = np.random.default_rng(1)
    gray = Image.fromarray(rng.integers(0, 256, (3000, 2400), dtype=np.uint8), "L")
    b = io.BytesIO(); gray.save(b, format="JPEG", quality=85)
    r = client.post("/api/predict_stage1_5", files={"file": ("m.jpg", b.getvalue(), "image/jpeg")})
    assert r.status_code == 200, r.text
    assert "full mammogram" in r.json()["warnings"][0]
    assert client.post("/api/predict_stage1_5", files={"file": ("c.png", _png((200, 30, 30)), "image/png")}).status_code == 200


def test_16_bit_images_are_rejected_clearly(client, have_onnx):
    if not have_onnx:
        pytest.skip("onnx/onnxruntime not installed")
    b = io.BytesIO(); Image.fromarray(np.full((40, 40), 5000, dtype=np.uint16)).save(b, format="PNG")
    r = client.post("/api/predict_stage1_5", files={"file": ("x.png", b.getvalue(), "image/png")})
    assert r.status_code == 422 and "16-bit" in r.json()["detail"]


def test_stage1_5_threshold_comes_from_the_notebook(client):
    m = client.get("/api/models").json()["stage1_5"]
    assert m["threshold"] == pytest.approx(0.20543016)
    assert m["threshold_source"] == "notebook"
    assert m["validation"]["FN"] == 10 and m["validation"]["TP"] == 196
