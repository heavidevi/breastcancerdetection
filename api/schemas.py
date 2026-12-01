"""
api/schemas.py
Request/response contracts. These ARE the API contract the frontend builds against (see docs/ROUTES.md).
Unknown fields are rejected (extra="forbid") so a typo can never be silently ignored.
Stage 1 answers are restricted to the exact codes the model was trained on: the model's
OneHotEncoder ignores unseen codes, so without this check a wrong code would give a quietly wrong score.
"""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.stage2_features import MUST_BE_POSITIVE, RAW_FEATURES


class Stage1Request(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "sex": "female", "menopaus": 1, "agegrp": 7, "density": 3, "race": 1, "Hispanic": 0,
        "bmi": 2, "agefirst": 0, "nrelbc": 1, "brstproc": 0, "lastmamm": 0, "surgmeno": 0, "hrt": 0}})

    sex: Literal["female", "male"] = Field(..., description="Used only for the scope check. The model is for women.")
    menopaus: Literal[0, 1, 9] = Field(..., description="0 premenopausal, 1 postmenopausal or age 55+, 9 unknown")
    agegrp: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] = Field(..., description="1=35-39 ... 10=80-84")
    density: Literal[1, 2, 3, 4, 9] = Field(..., description="BI-RADS density 1-4, 9 unknown")
    race: Literal[1, 2, 3, 4, 5, 9] = Field(..., description="1 white, 2 Asian/PI, 3 black, 4 Native American, 5 other, 9 unknown")
    Hispanic: Literal[0, 1, 9] = Field(..., description="0 no, 1 yes, 9 unknown")
    bmi: Literal[1, 2, 3, 4, 9] = Field(..., description="1=10-24.99, 2=25-29.99, 3=30-34.99, 4=35+, 9 unknown")
    agefirst: Literal[0, 1, 2, 9] = Field(..., description="0 <30, 1 30+, 2 nulliparous, 9 unknown")
    nrelbc: Literal[0, 1, 2, 9] = Field(..., description="First-degree relatives with breast cancer: 0, 1, 2+, 9 unknown")
    brstproc: Literal[0, 1, 9] = Field(..., description="Previous breast procedure")
    lastmamm: Literal[0, 1, 9] = Field(..., description="Last mammogram result: 0 negative, 1 false positive, 9 unknown")
    surgmeno: Literal[0, 1, 9] = Field(..., description="0 natural, 1 surgical, 9 unknown or not menopausal")
    hrt: Literal[0, 1, 9] = Field(..., description="Current hormone therapy; 9 unknown or not menopausal")


def _stage2_example() -> dict:
    return {"radius_mean": 17.99, "texture_mean": 10.38, "perimeter_mean": 122.8, "area_mean": 1001.0,
            "smoothness_mean": 0.1184, "compactness_mean": 0.2776, "concavity_mean": 0.3001,
            "concave_points_mean": 0.1471, "symmetry_mean": 0.2419, "fractal_dimension_mean": 0.07871,
            "radius_se": 1.095, "texture_se": 0.9053, "perimeter_se": 8.589, "area_se": 153.4,
            "smoothness_se": 0.006399, "compactness_se": 0.04904, "concavity_se": 0.05373,
            "concave_points_se": 0.01587, "symmetry_se": 0.03003, "fractal_dimension_se": 0.006193,
            "radius_worst": 25.38, "texture_worst": 17.33, "perimeter_worst": 184.6, "area_worst": 2019.0,
            "smoothness_worst": 0.1622, "compactness_worst": 0.6656, "concavity_worst": 0.7119,
            "concave_points_worst": 0.2654, "symmetry_worst": 0.4601, "fractal_dimension_worst": 0.1189}


class Stage2Request(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": _stage2_example()})

    radius_mean: float; texture_mean: float; perimeter_mean: float; area_mean: float
    smoothness_mean: float; compactness_mean: float; concavity_mean: float
    concave_points_mean: float; symmetry_mean: float; fractal_dimension_mean: float
    radius_se: float; texture_se: float; perimeter_se: float; area_se: float
    smoothness_se: float; compactness_se: float; concavity_se: float
    concave_points_se: float; symmetry_se: float; fractal_dimension_se: float
    radius_worst: float; texture_worst: float; perimeter_worst: float; area_worst: float
    smoothness_worst: float; compactness_worst: float; concavity_worst: float
    concave_points_worst: float; symmetry_worst: float; fractal_dimension_worst: float

    @model_validator(mode="after")
    def physical_limits(self):
        bad = []
        for name in RAW_FEATURES:
            v = getattr(self, name)
            if v != v or v in (float("inf"), float("-inf")):
                bad.append(f"{name} must be a finite number")
            elif name in MUST_BE_POSITIVE and v <= 0:
                bad.append(f"{name} must be greater than 0")
            elif v < 0:
                bad.append(f"{name} cannot be negative")
        if bad:
            raise ValueError("; ".join(bad))
        return self


class Driver(BaseModel):
    model_config = ConfigDict(extra="allow")
    feature: str
    direction: str


class PredictionResponse(BaseModel):
    stage: str
    probability: float = Field(..., description="Model probability for the positive class, 0-1")
    flag: str
    threshold: float
    threshold_source: str = Field(..., description='"PLACEHOLDER" until the tuned value is set in models/model_config.json')
    confidence_band: Literal["high", "borderline", "low_confidence_review_needed"]
    top_drivers: List[Dict[str, Any]]
    explanation_method: str
    warnings: List[str]
    normalized_inputs: Optional[Dict[str, Any]] = None
    model_version: str
    disclaimer: str


class ImagingResponse(BaseModel):
    stage: str
    probability: float
    flag: str
    threshold: float
    threshold_source: str
    confidence_band: Literal["high", "borderline", "low_confidence_review_needed"]
    warnings: List[str]
    gradcam_image: Optional[str] = None
    model_version: str
    disclaimer: str
