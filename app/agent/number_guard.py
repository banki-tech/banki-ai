from __future__ import annotations

import re

from app.agent.num import normalize_digits

_THOUSAND_SPACE_RE = re.compile(r"(?<=\d)[ \u00A0\u202F\u2009](?=\d{3}(?!\d))")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_SCALE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ألف|الف|آلاف|الاف|alf|thousand|k(?![a-z])|مليون|ملايين|million|mn(?![a-z])|m(?![a-z]))",
    re.IGNORECASE,
)
_MILLION_RE = re.compile(r"^(?:مليون|ملايين|million|mn|m)$", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[%٪]")

_CURRENCIES = r"(?:EGP|USD|EUR|GBP|SAR|AED|KWD|QAR|جنيه(?:\s+مصري)?|ج\.م|دولار|يورو)"
_CURRENCY_BEFORE_RE = re.compile(rf"(?<![\w])(?:{_CURRENCIES})\s*\d+(?:\.\d+)?(?![%٪])", re.IGNORECASE)
_CURRENCY_AFTER_RE = re.compile(rf"\d+(?:\.\d+)?\s*(?:{_CURRENCIES})(?![\w])", re.IGNORECASE)


def _without_separators(text: str) -> str:
    cleaned = normalize_digits(text).replace(",", "")
    return _THOUSAND_SPACE_RE.sub("", cleaned)


def _canonical_number(n: str) -> str:
    if "." in n:
        return n.rstrip("0").rstrip(".") or "0"
    return n.lstrip("0") or "0"


def extract_numbers(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for match in _NUMBER_RE.findall(_without_separators(text)):
        seen[_canonical_number(match)] = None
    return list(seen.keys())


def _expand_scales(text: str) -> str:
    cleaned = _without_separators(text)

    def _expand(match: re.Match[str]) -> str:
        multiplier = 1_000_000 if _MILLION_RE.match(match.group(2)) else 1_000
        value = float(match.group(1)) * multiplier
        return f"{value:.2f}".rstrip("0").rstrip(".")

    return _SCALE_RE.sub(_expand, cleaned)


def _percentages(text: str) -> set[str]:
    matches = _PERCENT_RE.findall(_without_separators(text))
    return set(extract_numbers(" ".join(matches)))


def _without_currency_amounts(text: str) -> str:
    cleaned = _without_separators(text)
    cleaned = _CURRENCY_BEFORE_RE.sub(" ", cleaned)
    return _CURRENCY_AFTER_RE.sub(" ", cleaned)


def _is_small_count(number: str) -> bool:
    return number.isdigit() and int(number) <= 10


def ungrounded_numbers(reply: str, corpus: str) -> list[str]:
    expanded = _expand_scales(reply)
    known = set(extract_numbers(_expand_scales(corpus)))
    known_percentages = set(extract_numbers(_without_currency_amounts(corpus)))
    percentages = _percentages(expanded)

    missing: dict[str, None] = {}
    for num in extract_numbers(expanded):
        if num == "0":
            continue
        if num in percentages:
            if num not in known_percentages:
                missing[num] = None
            continue
        if num in known or _is_small_count(num):
            continue
        missing[num] = None

    return list(missing.keys())
