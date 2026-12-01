"""
core/stage2_features.py
Stage 2 input definition: the 30 raw WDBC measurements, plus the three engineered
features the trained SVM pipeline was fitted with (33 columns in total).

Engineered features (verified against the medians stored in the trained pipeline's imputer):
    concavity_to_radius  = concavity_mean / radius_mean
    area_to_perimeter    = area_mean / perimeter_mean
    worst_to_mean_radius = radius_worst / radius_mean
"""
import pandas as pd

BASE = ["radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension"]
RAW_FEATURES = ([f"{b}_mean" for b in BASE] + [f"{b}_se" for b in BASE]
                + [f"{b}_worst" for b in BASE])
ENGINEERED = ["concavity_to_radius", "area_to_perimeter", "worst_to_mean_radius"]
MODEL_COLUMNS = RAW_FEATURES + ENGINEERED          # exact order of the trained pipeline

# These must be strictly positive (they are used as denominators or are physical sizes)
MUST_BE_POSITIVE = {f"{b}_{s}" for b in ("radius", "texture", "perimeter", "area")
                    for s in ("mean", "se", "worst")}


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["concavity_to_radius"] = df["concavity_mean"] / df["radius_mean"]
    df["area_to_perimeter"] = df["area_mean"] / df["perimeter_mean"]
    df["worst_to_mean_radius"] = df["radius_worst"] / df["radius_mean"]
    return df[MODEL_COLUMNS]
