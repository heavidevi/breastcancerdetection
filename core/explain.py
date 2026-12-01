"""
core/explain.py
Per-prediction explanations that need no extra libraries.

Stage 1 (XGBoost): XGBoost's own SHAP-style contributions (pred_contribs), summed back from
    one-hot columns to the 12 original questions. Units: log-odds. Positive = pushes risk up.
Stage 2 (SVM): occlusion. Each measurement is replaced by the training median (stored in the
    pipeline's imputer) and we measure how much the malignancy probability drops.
    Positive = this value pushed the case towards malignant. This is a sensitivity check,
    not SHAP, and the response labels it that way.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from core import bcsc
from core.stage2_features import MODEL_COLUMNS, RAW_FEATURES, add_engineered


def stage1_drivers(pipeline, row: pd.DataFrame, top_n: int = 5) -> list:
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    Xt = pre.transform(row)
    contribs = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0]   # last value = bias
    names = pre.get_feature_names_out()
    grouped: dict = {}
    for name, value in zip(names, contribs[:-1]):
        field = name.split("__", 1)[-1].rsplit("_", 1)[0]
        grouped[field] = grouped.get(field, 0.0) + float(value)
    out = []
    for field, value in sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]:
        code = int(row.iloc[0][field])
        out.append({
            "feature": field,
            "question": bcsc.FIELDS[field][0],
            "answer_code": code,
            "answer": bcsc.option_label(field, code),
            "contribution": round(value, 4),
            "direction": "raises risk" if value > 0 else "lowers risk" if value < 0 else "neutral",
        })
    return out


def stage2_drivers(pipeline, raw_row: pd.DataFrame, p_orig: float, top_n: int = 5) -> list:
    medians = dict(zip(MODEL_COLUMNS, pipeline.named_steps["imputer"].statistics_))
    variants = []
    for feat in RAW_FEATURES:
        v = raw_row.copy()
        v[feat] = medians[feat]
        variants.append(v)
    batch = add_engineered(pd.concat(variants, ignore_index=True))
    p_without = pipeline.predict_proba(batch)[:, 1]
    deltas = p_orig - p_without
    order = np.argsort(-np.abs(deltas))[:top_n]
    out = []
    for i in order:
        feat = RAW_FEATURES[i]
        out.append({
            "feature": feat,
            "value": float(raw_row.iloc[0][feat]),
            "training_median": round(float(medians[feat]), 5),
            "effect_on_probability": round(float(deltas[i]), 4),
            "direction": "towards malignant" if deltas[i] > 0 else "towards benign" if deltas[i] < 0 else "neutral",
        })
    return out
