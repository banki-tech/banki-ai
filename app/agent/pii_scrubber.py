from __future__ import annotations

import re

from app.agent.num import normalize_digits

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_IBAN_RE = re.compile(r"(?<![A-Z0-9])EG(?:[\s\-]?[0-9٠-٩۰-۹]){27}(?![0-9٠-٩۰-۹])", re.IGNORECASE)
_NATIONAL_ID_RE = re.compile(r"(?<![0-9٠-٩۰-۹])[23٢٣۲۳](?:[\s\-]?[0-9٠-٩۰-۹]){13}(?![0-9٠-٩۰-۹])")
_NATIONAL_ID_VALID = re.compile(r"^[23]\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{7}$")
_CARD_RE = re.compile(r"(?<![0-9٠-٩۰-۹])[0-9٠-٩۰-۹](?:[\s\-]?[0-9٠-٩۰-۹]){12,18}(?![0-9٠-٩۰-۹])")
_PHONE_RE = re.compile(
    r"(?<![0-9٠-٩۰-۹])(?:(?:\+|00|٠٠|۰۰)?[2٢۲][0٠۰][\s\-]?[0٠۰]?|[0٠۰])[1١۱][0125٠١٢٥۰۱۲۵](?:[\s\-]?[0-9٠-٩۰-۹]){8}(?![0-9٠-٩۰-۹])"
)
_PHONE_VALID = re.compile(r"^(?:(?:00)?200?|0)1[0125]\d{8}$")


def _to_ascii_digits(value: str) -> str:
    return re.sub(r"\D+", "", normalize_digits(value))


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    double = False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        double = not double
    return total % 10 == 0


def scrub_pii(text: str) -> str:
    if not text:
        return ""

    text = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = _IBAN_RE.sub("[REDACTED_IBAN]", text)

    def _replace_nid(match: re.Match[str]) -> str:
        digits = _to_ascii_digits(match.group(0))
        return "[REDACTED_NATIONAL_ID]" if _NATIONAL_ID_VALID.match(digits) else match.group(0)

    text = _NATIONAL_ID_RE.sub(_replace_nid, text)

    def _replace_card(match: re.Match[str]) -> str:
        digits = _to_ascii_digits(match.group(0))
        return "[REDACTED_CARD]" if _passes_luhn(digits) else match.group(0)

    text = _CARD_RE.sub(_replace_card, text)

    def _replace_phone(match: re.Match[str]) -> str:
        digits = _to_ascii_digits(match.group(0))
        return "[REDACTED_PHONE]" if _PHONE_VALID.match(digits) else match.group(0)

    text = _PHONE_RE.sub(_replace_phone, text)
    return text
