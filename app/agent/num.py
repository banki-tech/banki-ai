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

_FREE_VALUES = {
    "free", "zero", "مجاني", "مجانا", "مجانًا", "مجانية",
    "بدون رسوم", "بدون", "بلا", "لا يوجد", "صفر", "no fees", "none", "waived",
}
_THOUSAND_SPACE_RE = re.compile(r"(?<=\d)[ \u00A0\u202F\u2009](?=\d{3}(?!\d))")
# Match numeric value with optional shorthand scale (k/K/thousand/ألف or m/M/mn/million/مليون)
# without accidentally treating "6 Months" / "12 Mo" as millions.
_SHORTHAND_NUM_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(k(?![a-z])|thousand|الف|ألف|آلاف|الاف|alf|mn(?![a-z])|million|مليون|ملايين|m(?![a-z]))?",
    re.IGNORECASE,
)
_MILLION_UNIT_RE = re.compile(r"^(?:m|mn|million|مليون|ملايين)$", re.IGNORECASE)
_THOUSAND_UNIT_RE = re.compile(r"^(?:k|thousand|الف|ألف|آلاف|الاف|alf)$", re.IGNORECASE)


def normalize_digits(text: str) -> str:
    return text.translate(_DIGIT_TABLE)


def parse_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None

    stripped = value.strip()
    if stripped.lower() in _FREE_VALUES:
        return 0.0

    cleaned = _THOUSAND_SPACE_RE.sub("", normalize_digits(stripped).replace(",", ""))
    match = _SHORTHAND_NUM_RE.search(cleaned)
    if not match:
        return None

    num = float(match.group(1))
    unit = (match.group(2) or "").strip()
    if unit:
        if _MILLION_UNIT_RE.match(unit):
            num *= 1_000_000.0
        elif _THOUSAND_UNIT_RE.match(unit):
            num *= 1_000.0
    return num
