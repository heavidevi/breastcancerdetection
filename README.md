# Breast Cancer Risk Stratification — Backend (FastAPI)

Three-stage decision-support API for a university project. It is **not** a diagnostic device.

| Stage | Route | Model | Input | Status |
|---|---|---|---|---|
| 1 | `POST /api/predict_stage1` | XGBoost pipeline (Ali), BCSC Risk Estimation data | 12 questionnaire codes + sex | live |
| 1.5 | `POST /api/predict_stage1_5` | EfficientNet (Hunza), exported to ONNX | full mammogram upload | available when ONNX Runtime is installed |
| 2 | `POST /api/predict_stage2` | SVM pipeline (Salman), WDBC data | 30 FNA measurements | live |

Frontend developers: read **`docs/ROUTES.md`**. Hunza: read **`docs/STAGE1_5_HANDOFF.md`**.

## Run it on your laptop (the website is included)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn api.app:app --port 8000
```
The original single-file demo is available at **http://localhost:8000/**. The React frontend is in `frontend/` and can
be run separately during development; see its README for the Vite instructions. After building React, FastAPI serves
the React app from `/` and keeps the original demo as a fallback when no React build is present.

* The ONNX image model is included at `models/stage1_5_efficientnet_v1.onnx`. The page shows which models loaded at the top.
  The health endpoint reports `degraded` if any configured model fails to load.
* API docs with a "try it" button: http://localhost:8000/docs . Model status: http://localhost:8000/api/health
* Use Python 3.11 or 3.12 (tested on 3.12; the pinned scikit-learn 1.6.1 matches the version the models were saved with).
* The page is one file, `static/index.html`. Edit it freely. A separate Next.js frontend is optional; build it from `docs/ROUTES.md`.

## Test it

```bash
pytest -q          # 28 tests, run against the real Stage 1 and Stage 2 models
```
**Postman:** import `postman/BreastCancerAPI.postman_collection.json` and `postman/local.postman_environment.json`,
select the environment, run the collection. Every request has tests (16 requests, 36-38 checks).
For the image requests, the collection points at `postman/sample_lesion.png` (a synthetic image, not a mammogram);
if Postman cannot find it, click the file field and pick any PNG. Without a Stage 1.5 model those two requests expect 503, which is correct.
The pytest suite, the Postman collection and the web page (in a simulated browser, 16 checks) were all run against a live server before packaging.

## Configuration

* `models/model_config.json`: version, sha256, download URL and threshold per model.
* **Stage 1.5 threshold is set** (0.20543016, from Hunza's validation set, recall >= 0.95).
* **Replace the two PLACEHOLDER thresholds** (Stage 1: 0.01, Stage 2: 0.30) with the values tuned in the notebooks
  (recall targets: Stage 1 and 1.5 >= 0.95, Stage 2 >= 0.98), or set `STAGE1_THRESHOLD`, `STAGE2_THRESHOLD`, `STAGE1_5_THRESHOLD`.
  Until then those two responses say `"threshold_source": "PLACEHOLDER"`.
* Copy `.env.example` to `.env` to use optional local settings (`CORS_ORIGINS`, `MAX_IMAGE_MB`, `HF_TOKEN`, ...).

## How models are loaded

At startup, for each model: use the file in `models/` if present; otherwise download it from the Hugging Face URL in
`model_config.json`; check its sha256; load it into memory once. A model that fails to load does not stop the API:
its route answers 503 and `/api/health` shows the reason. The two small tabular models are included in this zip.

## Deploy on Render (no Docker)

1. Push this folder to its own GitHub repo.
2. Render: New > Web Service > connect the repo, instance type Free.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn api.app:app --host 0.0.0.0 --port $PORT`
5. Environment: set `CORS_ORIGINS` to your Vercel URL, and the thresholds if you do not edit the JSON.
6. Check `https://<service>.onrender.com/api/health`, then run the Postman collection with `baseUrl` set to that URL.

Free-tier facts (Render docs): 512 MB RAM, 0.1 CPU, sleeps after 15 minutes idle (first request slow). Measured here: about
220 MB RAM with all routes active using a stand-in image model; verify on Render once the real ONNX file is added.

## What changed from the earlier skeleton

* Real model loading, strict input checking (the model silently ignores unknown codes, so the API rejects them), explanations
  for Stage 1 (XGBoost contributions) and Stage 2 (occlusion), sha256 checking, confidence bands, health/meta routes.
* Stage 1 now uses the 12 BCSC questions the model was trained on (the old placeholder had age, BMI, density, family history).
* The three engineered Stage 2 columns are computed by the server, so the client sends only the 30 raw measurements.
* OCR is not implemented (returns 501) because the trained Stage 1 model does not use blood-test values. See `docs/ROUTES.md` section 8.

## Safety notes

* Pickle/joblib files execute code when loaded. Load only files from your own repository (the sha256 check guards against swaps).
* The male-patient check is a scope check, not a medical rule: the training data are women's screening mammograms.
* Output is decision support. Show the disclaimer and the warnings in the UI.

## Layout

```
api/            app.py, dependencies.py (model loading), schemas.py, routers/
core/           bcsc.py (codes), stage2_features.py, validation.py, explain.py, imaging.py, config.py
models/         the two tabular models, model_config.json, README
tests/          pytest suite (+ dummy ONNX builder)
postman/        collection, environment, sample image
docs/           ROUTES.md (frontend), STAGE1_5_HANDOFF.md (Hunza)
```
