"""
core/bcsc.py
Single source of truth for the Stage 1 (BCSC Risk Estimation) inputs.

Codes and labels are copied from the BCSC "Risk Estimation Dataset Documentation"
(W. Barlow, 2006): https://www.bcsc-research.org/datasets/rfdataset/dataset
The field names are EXACTLY the column names the trained pipeline expects.
"""
from typing import Dict, List, Tuple

UNKNOWN = 9

# field -> (human label, [(code, option label), ...])
FIELDS: Dict[str, Tuple[str, List[Tuple[int, str]]]] = {
    "menopaus": ("Menopausal status", [
        (0, "Premenopausal"), (1, "Postmenopausal, or age 55 or older"), (9, "Unknown")]),
    "agegrp": ("Age group (years)", [
        (1, "35-39"), (2, "40-44"), (3, "45-49"), (4, "50-54"), (5, "55-59"),
        (6, "60-64"), (7, "65-69"), (8, "70-74"), (9, "75-79"), (10, "80-84")]),
    "density": ("BI-RADS breast density", [
        (1, "Almost entirely fat"), (2, "Scattered fibroglandular densities"),
        (3, "Heterogeneously dense"), (4, "Extremely dense"),
        (9, "Unknown or different measurement system")]),
    "race": ("Race", [
        (1, "White"), (2, "Asian/Pacific Islander"), (3, "Black"),
        (4, "Native American"), (5, "Other/mixed"), (9, "Unknown")]),
    "Hispanic": ("Hispanic", [(0, "No"), (1, "Yes"), (9, "Unknown")]),
    "bmi": ("Body mass index group", [
        (1, "10-24.99"), (2, "25-29.99"), (3, "30-34.99"), (4, "35 or more"), (9, "Unknown")]),
    "agefirst": ("Age at first birth", [
        (0, "Younger than 30"), (1, "30 or older"), (2, "Nulliparous (no births)"), (9, "Unknown")]),
    "nrelbc": ("First-degree relatives with breast cancer", [
        (0, "None"), (1, "One"), (2, "Two or more"), (9, "Unknown")]),
    "brstproc": ("Previous breast procedure", [(0, "No"), (1, "Yes"), (9, "Unknown")]),
    "lastmamm": ("Result of last mammogram before this one", [
        (0, "Negative"), (1, "False positive"), (9, "Unknown")]),
    "surgmeno": ("Surgical menopause", [
        (0, "Natural"), (1, "Surgical"), (9, "Unknown, or not menopausal")]),
    "hrt": ("Current hormone therapy", [
        (0, "No"), (1, "Yes"), (9, "Unknown, or not menopausal")]),
}

FEATURE_ORDER = list(FIELDS.keys())


def option_label(field: str, code: int) -> str:
    for c, label in FIELDS[field][1]:
        if c == code:
            return label
    return str(code)


def options_payload() -> dict:
    """Shape used by GET /api/meta/stage1-options so the frontend can build its form from the API."""
    return {
        field: {
            "label": label,
            "options": [{"code": c, "label": l} for c, l in opts],
        }
        for field, (label, opts) in FIELDS.items()
    }
