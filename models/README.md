# Model files

| File | Stage | Trained by | Notes |
|---|---|---|---|
| `stage1_xgboost_v1.joblib` | 1 | Ali | sklearn Pipeline: one-hot encoder + XGBoost. Input: 12 BCSC codes. |
| `stage2_svm_v1.pkl` | 2 | Salman | sklearn Pipeline: imputer + RobustScaler + SVM. Input: 33 columns (30 raw + 3 engineered, computed by the server). |
| `stage1_5_efficientnet_v1.onnx` | 1.5 | Hunza | Included; SHA-256 is recorded in `model_config.json`. Export and validation notes: `docs/STAGE1_5_HANDOFF.md`. |

Both pickles were created with **scikit-learn 1.6.1** and NumPy 2.x, so `requirements.txt` pins them.
Pickle files run code when loaded: only ever load files from your own repository.

`model_config.json` holds each model's version, sha256 checksum, download URL and decision threshold.
Every threshold marked `PLACEHOLDER` must be replaced with the value chosen in the training notebook.

Not used by the API: `stage1_logistic_regression_v1.joblib` (Ali's baseline) and Hunza's
`raw_cnn_baseline.weights.h5` / `.keras` / `.pkl` files stay on Hugging Face for the report.
