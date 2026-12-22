from __future__ import annotations

import re
from typing import Any

_DIGIT_TABLE = str.maketrans(
    {
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٫": ".", "٬": ",",
    }
)

_FREE_VALUES = {"free", "مجاني", "مجانا", "مجانًا", "no fees", "none", "waived"}
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_digits(text: str) -> str:
    return text.translate(_DIGIT_TABLE)


def parse_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    if value.strip().lower() in _FREE_VALUES:
        return 0.0

    cleaned = normalize_digits(value).replace(",", "")
    match = _NUM_RE.search(cleaned)
    return float(match.group(0)) if match else None
