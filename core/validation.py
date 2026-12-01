"""
core/validation.py
Safety layer. Runs BEFORE any model call.
Hard failures raise ScopeError (HTTP 422). Soft problems become warnings in the response.
"""
from typing import Dict, List, Tuple

from core import bcsc


class ScopeError(ValueError):
    pass


def check_stage1_scope(sex: str) -> None:
    if sex.lower() != "female":
        raise ScopeError(
            "This model was trained on screening data from women (BCSC) and gives no meaningful "
            "result for male patients. Please refer the patient to a clinician directly.")


def normalize_stage1(data: dict) -> Tuple[dict, List[str]]:
    """Apply BCSC coding rules and return (model_row, warnings)."""
    row = {k: data[k] for k in bcsc.FEATURE_ORDER}
    warnings: List[str] = []

    # BCSC codes surgmeno and hrt as 9 whenever the woman is not postmenopausal (menopaus 0 or 9).
    if row["menopaus"] in (0, 9) and (row["surgmeno"] != 9 or row["hrt"] != 9):
        row["surgmeno"], row["hrt"] = 9, 9
        warnings.append("surgmeno and hrt were set to 9 because BCSC codes them as 9 when the patient "
                        "is not postmenopausal.")
    if row["menopaus"] == 0 and row["agegrp"] >= 5:
        warnings.append("Premenopausal is unusual at age 55 or older (BCSC defines premenopausal as under 55).")
    if row["menopaus"] == 1 and row["agegrp"] <= 2:
        warnings.append("Postmenopausal under age 45 was excluded from the training data, so the result is less reliable.")
    if row["density"] == 9:
        warnings.append("Breast density is unknown. Density normally comes from a previous mammogram and is one of "
                        "the strongest inputs, so treat this result with extra caution.")
    return row, warnings


def count_unknown(row: Dict[str, int]) -> int:
    # surgmeno/hrt are 9 by design for non-postmenopausal women, so they are not counted as missing answers
    skip = {"surgmeno", "hrt"} if row["menopaus"] in (0, 9) else set()
    return sum(1 for k, v in row.items() if v == bcsc.UNKNOWN and k not in skip)


def confidence_band(prob: float, threshold: float, fraction: float, n_unknown: int = 0) -> str:
    if n_unknown >= 4:
        return "low_confidence_review_needed"
    if abs(prob - threshold) <= fraction * threshold:
        return "borderline"
    return "high"


def stage2_range_warnings(raw_row, center, scale, names, limit: float = 10.0) -> List[str]:
    """Warn when a value is very far from the training data (robust z-score = (x - median) / IQR)."""
    out = []
    for name, c, s in zip(names, center, scale):
        if s and abs((float(raw_row[name]) - c) / s) > limit:
            out.append(f"{name}={float(raw_row[name]):g} is far outside the range seen in training "
                       f"(check units or typing).")
    return out
