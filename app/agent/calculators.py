from __future__ import annotations

from typing import Any

from app.agent.num import parse_number


def loan_installment(args: dict[str, Any]) -> dict[str, Any]:
    amount = parse_number(args.get("amount"))
    rate = parse_number(args.get("annual_rate_percent"))
    months_raw = parse_number(args.get("months"))
    months = int(months_raw) if months_raw is not None else 0

    if amount is None or amount <= 0 or rate is None or rate < 0 or months < 1 or months > 600:
        return {"error": "amount, annual_rate_percent and months (1-600) are required numbers."}

    if rate == 0.0:
        monthly = amount / months
    else:
        r = rate / 1200.0
        monthly = amount * r / (1.0 - (1.0 + r) ** (-months))

    return {
        "monthly_installment": round(monthly, 2),
        "total_paid": round(monthly * months, 2),
        "total_interest": round(monthly * months - amount, 2),
        "note": "Declining-balance estimate, excluding fees and insurance.",
    }


def deposit_return(args: dict[str, Any]) -> dict[str, Any]:
    amount = parse_number(args.get("amount"))
    rate = parse_number(args.get("annual_rate_percent"))
    years = parse_number(args.get("years"))

    if amount is None or amount <= 0 or rate is None or rate < 0 or years is None or years <= 0 or years > 50:
        return {"error": "amount, annual_rate_percent and years (0-50) are required numbers."}

    yearly = amount * rate / 100.0

    return {
        "yearly_interest": round(yearly, 2),
        "total_interest": round(yearly * years, 2),
        "total_after_term": round(amount + yearly * years, 2),
        "note": "Simple interest before tax; actual payout depends on frequency and the bank.",
    }
