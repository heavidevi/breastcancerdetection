# API Routes — for the Frontend

Base URL: `http://localhost:8000` locally, `https://<your-service>.onrender.com` in production.
All routes live under `/api`. Interactive docs: `/docs` (Swagger) and `/openapi.json`.
Requests and responses are JSON, except the image route (multipart form).

> Every example below is real output from the running server unless marked "shape only".

---

## 1. The flow the UI should follow

```
page load ──► GET /api/health            (also wakes a sleeping free-tier server)
          └─► GET /api/meta/stage1-options   (build the Stage 1 form from this)

Step 1  Questionnaire form ──► POST /api/predict_stage1
          flag = LOW_RISK_ROUTINE_FOLLOWUP   → show result, stop
          flag = HIGH_RISK_REFER_FOR_IMAGING → offer Step 2

Step 2  Mammogram image upload ──► POST /api/predict_stage1_5   (multipart)
          flag = LIKELY_BENIGN_MONITOR       → show result, stop
          flag = SUSPICIOUS_REFER_FOR_BIOPSY → offer Step 3

Step 3  FNA measurements (30 numbers, entered by a lab) ──► POST /api/predict_stage2
          flag = BENIGN | MALIGNANT          → show result for the pathologist
```

Always show `disclaimer`, `model_version`, `confidence_band` and `warnings` next to a result.
Never present a flag as a diagnosis.

---

## 2. Endpoint summary

| Method | Path | Purpose | Status |
|---|---|---|---|
| GET | `/api/health` | Server + model status | live |
| GET | `/api/models` | Model versions and thresholds | live |
| GET | `/api/meta/stage1-options` | Every Stage 1 question with allowed codes and labels | live |
| GET | `/api/meta/stage2-fields` | The 30 Stage 2 field names | live |
| POST | `/api/predict_stage1` | Risk-factor screening (BCSC) | live |
| POST | `/api/predict_stage1_5` | Mammogram image | live once `models/stage1_5_efficientnet_v1.onnx` is present; until then 503 |
| POST | `/api/predict_stage2` | FNA cytology diagnostic support | live |
| POST | `/api/ocr-extract` | Blood-report OCR | **not implemented**, always 501 (see section 8) |

---

## 3. Meta routes

### `GET /api/health`
```json
{ "status": "ok",
  "models_loaded": { "stage1": true, "stage2": true, "stage1_5": false },
  "errors": { "stage1_5": "FileNotFoundError: models/stage1_5_efficientnet_v1.onnx not found and no download URL set" },
  "sklearn_version": "1.6.1" }
```
`models_loaded.stage1_5 = false` means the image step should be hidden or shown as "coming soon".

### `GET /api/meta/stage1-options`
Returns 13 entries (`sex` plus the 12 questions). Build one dropdown per entry.
Shape (excerpt):
```json
{
  "sex":      { "label": "Sex", "options": [ {"code":"female","label":"Female"}, {"code":"male","label":"Male"} ] },
  "menopaus": { "label": "Menopausal status",
                "options": [ {"code":0,"label":"Premenopausal"},
                             {"code":1,"label":"Postmenopausal, or age 55 or older"},
                             {"code":9,"label":"Unknown"} ] },
  "agegrp":   { "label": "Age group (years)",
                "options": [ {"code":1,"label":"35-39"}, "... up to", {"code":10,"label":"80-84"} ] }
}
```
Send back the **`code`** (a number, except `sex`), not the label.

### `GET /api/meta/stage2-fields`
```json
{ "fields": ["radius_mean", "texture_mean", "...30 names..."],
  "must_be_greater_than_zero": ["area_mean", "area_se", "area_worst", "perimeter_mean", "..."],
  "computed_by_server": ["concavity_to_radius", "area_to_perimeter", "worst_to_mean_radius"],
  "note": "Send the 30 raw measurements only. The server computes the 3 engineered features." }
```

---

## 4. `POST /api/predict_stage1`

Request (all 13 fields required, no extra fields allowed):
```json
{ "sex": "female", "menopaus": 1, "agegrp": 7, "density": 3, "race": 1, "Hispanic": 0,
  "bmi": 2, "agefirst": 0, "nrelbc": 1, "brstproc": 0, "lastmamm": 0, "surgmeno": 0, "hrt": 0 }
```

| Field | Allowed values |
|---|---|
| `sex` | `"female"`, `"male"` (male is rejected, see errors) |
| `menopaus` | 0 premenopausal, 1 postmenopausal or 55+, 9 unknown |
| `agegrp` | 1=35-39, 2=40-44, 3=45-49, 4=50-54, 5=55-59, 6=60-64, 7=65-69, 8=70-74, 9=75-79, 10=80-84 |
| `density` | BI-RADS 1 fatty, 2 scattered, 3 heterogeneously dense, 4 extremely dense, 9 unknown |
| `race` | 1 White, 2 Asian/Pacific Islander, 3 Black, 4 Native American, 5 Other/mixed, 9 unknown |
| `Hispanic` | 0 no, 1 yes, 9 unknown |
| `bmi` | 1 = 10-24.99, 2 = 25-29.99, 3 = 30-34.99, 4 = 35+, 9 unknown |
| `agefirst` | 0 under 30, 1 30 or older, 2 no births, 9 unknown |
| `nrelbc` | first-degree relatives with breast cancer: 0, 1, 2 (= two or more), 9 unknown |
| `brstproc` | previous breast procedure: 0 no, 1 yes, 9 unknown |
| `lastmamm` | last mammogram result: 0 negative, 1 false positive, 9 unknown |
| `surgmeno` | 0 natural, 1 surgical, 9 unknown or not menopausal |
| `hrt` | current hormone therapy: 0 no, 1 yes, 9 unknown or not menopausal |

Rule: if `menopaus` is 0 or 9 the server forces `surgmeno` and `hrt` to 9 (BCSC coding) and says so in `warnings`.
The UI can hide those two questions when the patient is premenopausal and send 9.

Response `200` (real output; `top_drivers` shortened, normally 5 items):
```json
{
  "stage": "stage1",
  "probability": 0.012671,
  "flag": "HIGH_RISK_REFER_FOR_IMAGING",
  "threshold": 0.01,
  "threshold_source": "PLACEHOLDER",
  "confidence_band": "high",
  "top_drivers": [
    { "feature": "agegrp", "question": "Age group (years)", "answer_code": 7, "answer": "65-69",
      "contribution": 0.2899, "direction": "raises risk" },
    { "feature": "nrelbc", "question": "First-degree relatives with breast cancer", "answer_code": 1,
      "answer": "One", "contribution": 0.2807, "direction": "raises risk" }
  ],
  "explanation_method": "xgboost_contributions_log_odds",
  "warnings": [],
  "normalized_inputs": { "menopaus": 1, "agegrp": 7, "density": 3, "...": "..." },
  "model_version": "stage1-xgboost-v1",
  "disclaimer": "Decision-support output from a student research project. ..."
}
```
Flags: `HIGH_RISK_REFER_FOR_IMAGING`, `LOW_RISK_ROUTINE_FOLLOWUP`.
`contribution` is in log-odds: positive raises the score, negative lowers it. Show `answer` and `direction`, not the raw number.

---

## 5. `POST /api/predict_stage1_5` (multipart)

Send `multipart/form-data` with one file field named **`file`** (PNG or JPEG, up to 25 MB):
```js
const fd = new FormData();
fd.append("file", fileInput.files[0]);
const res = await fetch(`${API}/api/predict_stage1_5`, { method: "POST", body: fd });   // no Content-Type header!
```
Do **not** set the `Content-Type` header yourself; the browser adds the multipart boundary.
**This model was trained on full mammogram images. Upload a full mammogram, not a cropped lesion.**
The server resizes the full mammogram to 224x224 the same way training did (grayscale, then a 3-channel copy). Upload an 8-bit JPEG or PNG; 16-bit files get a 422.

Response `200` (shape from the live test model):
```json
{ "stage": "stage1_5", "probability": 0.997871, "flag": "SUSPICIOUS_REFER_FOR_BIOPSY",
  "threshold": 0.20543016, "threshold_source": "notebook", "confidence_band": "high",
  "warnings": ["This model was trained on full mammogram images. Upload a full mammogram, not a cropped lesion."],
  "gradcam_image": null, "model_version": "stage1_5-efficientnet-v1", "disclaimer": "..." }
```
Flags: `SUSPICIOUS_REFER_FOR_BIOPSY`, `LIKELY_BENIGN_MONITOR`. `gradcam_image` is always `null` for now.

---

## 6. `POST /api/predict_stage2`

Request: the 30 raw measurements (all numbers, no extra fields):
`radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, compactness_mean, concavity_mean,
concave_points_mean, symmetry_mean, fractal_dimension_mean` and the same ten names ending `_se` and `_worst`.
`radius_*`, `texture_*`, `perimeter_*` and `area_*` must be greater than 0; the rest cannot be negative.

Response `200` (real output; probability and flags for a malignant WDBC row):
```json
{ "stage": "stage2", "probability": 0.999983, "flag": "MALIGNANT", "threshold": 0.3,
  "threshold_source": "PLACEHOLDER", "confidence_band": "high",
  "top_drivers": [
    { "feature": "radius_mean", "value": 17.99, "training_median": 13.34,
      "effect_on_probability": 0.015, "direction": "towards malignant" } ],
  "explanation_method": "occlusion_replace_with_training_median",
  "warnings": [], "model_version": "stage2-svm-v1", "disclaimer": "..." }
```
Flags: `MALIGNANT`, `BENIGN`. `warnings` lists any value far outside the training range (probably a typo or wrong unit).
`top_drivers` effects look tiny when the model is very sure, because replacing one value at a time barely moves a saturated
score. Use them for ranking ("which values mattered most"), not as percentages.

---

## 7. Errors the UI must handle

| Status | When | Body |
|---|---|---|
| 422 | scope error (male patient) | `{ "detail": "This model was trained on screening data from women ..." }` |
| 422 | field validation (bad code, missing or extra field, bad number) | `{ "detail": "Validation failed", "errors": [ { "field": "agegrp", "message": "Input should be 1, 2, ... or 10" } ] }` |
| 422 | unreadable image | `{ "detail": "The uploaded file is not a readable image ..." }` |
| 413 | image over the size limit | `{ "detail": "Image larger than 25 MB." }` |
| 415 | file is not PNG/JPEG | `{ "detail": "Unsupported file type ..." }` |
| 501 | OCR route | `{ "detail": "OCR is not implemented ..." }` |
| 503 | a model is not loaded | `{ "detail": "Stage 1.5 imaging model is not available on this server: ..." }` |

Handling rule: if `body.errors` exists, map each `field` to its input and show `message`; otherwise show `body.detail` in a banner.

TypeScript types:
```ts
export type Band = "high" | "borderline" | "low_confidence_review_needed";
export interface Prediction {
  stage: "stage1" | "stage1_5" | "stage2";
  probability: number; flag: string; threshold: number; threshold_source: string;
  confidence_band: Band; warnings: string[]; model_version: string; disclaimer: string;
  top_drivers?: Record<string, unknown>[]; explanation_method?: string;
  normalized_inputs?: Record<string, number> | null; gradcam_image?: string | null;
}
export interface ApiError { detail: string; errors?: { field: string; message: string }[] }
```

---

## 8. Things the frontend team must know

1. **Free-tier cold start.** Render's free instance sleeps after 15 minutes idle; the first request can take 30-60 s. Call `/api/health` when the page loads and show a "waking up the server" message.
2. **CORS.** The backend only accepts browser calls from the origins in its `CORS_ORIGINS` setting. After deploying the frontend, add its Vercel URL there.
3. **Thresholds:** Stage 1.5 uses the notebook value (0.20543016, `threshold_source: "notebook"`). Stage 1 and Stage 2 stay `PLACEHOLDER` until their notebook values are set. Flags with a placeholder are not final. At the Stage 1.5 threshold, validation specificity is only 0.178, so most benign images are flagged too; do not describe this step as a strong filter.
4. **Stage 1 probabilities are small numbers** (about 0.1% to 13% over typical inputs) because the screening population has few cancers. Do not show "1.3% chance of cancer" as a personal risk; show the flag, the confidence band and the drivers.
5. **There is no blood-report OCR.** The trained Stage 1 model asks questionnaire and mammography-report fields (menopausal status, BI-RADS density, family history, ...). A blood test report contains none of them. `/api/ocr-extract` therefore returns 501. If you still want OCR, it could read a *previous mammography report* to fill `density` and `lastmamm`, but that is new work.
6. **Breast density normally comes from a previous mammogram.** Users without one should choose "Unknown" (9). The API then warns and lowers confidence.
7. **Scope.** The Stage 1 data covers women aged 35-84 with no earlier breast cancer who had a mammogram in the previous five years. Women outside that group are outside what the model learned.
8. Never log or store patient inputs on the client or in analytics without consent.
