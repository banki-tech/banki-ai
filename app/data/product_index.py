from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

from app.agent.num import normalize_digits, parse_number
from app.config import DEFAULT_RATE_ATTRIBUTES

_MAX_TEXT = 220
_TEXT_FIELDS = {"title", "description", "about", "features", "bank", "eligibility", "text", "keyword"}
_PRIORITY_ELIGIBILITY = [
    "minimum_salary",
    "minimum_income",
    "min_age",
    "max_age",
    "salary_transfer_required",
    "loan_amount",
    "loan_tenure",
    "minimum_opening_amount",
    "minimum_balance",
    "opening_fees",
    "maintenance_fees",
]
_FILTER_RE = re.compile(r"^\s*(\S+)\s+(eq|contains|not\s+contains|not_contains|gte|lte|between)\s+(.+?)\s*$", re.IGNORECASE)
_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0640]")
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_ARABIC_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})


def _normalize(text: str) -> str:
    text = normalize_digits(text).lower()
    text = _TASHKEEL_RE.sub("", text)
    text = text.translate(_ARABIC_NORM)
    return _NON_WORD_RE.sub(" ", text).strip()


class ProductIndex:
    def __init__(
        self,
        products: list[dict[str, Any]],
        rate_attributes: dict[str, str] | None = None,
        locale: str = "ar",
        max_results: int = 8,
    ) -> None:
        self._products = products
        self._rate_attributes = rate_attributes if rate_attributes is not None else dict(DEFAULT_RATE_ATTRIBUTES)
        self._locale = locale
        self._max_results = max_results

    def rate_attribute(self, category: str | None) -> str | None:
        if not category:
            return None
        return self._rate_attributes.get(category)

    def categories(self) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for p in self._products:
            slug = p.get("category_slug") or ""
            grouped.setdefault(slug, []).append(p)

        cat_rows = []
        for slug, items in grouped.items():
            counts: Counter[str] = Counter()
            for item in items:
                for attr in (item.get("attrs") or {}):
                    counts[attr] += 1
            cat_rows.append(
                {
                    "slug": slug,
                    "title": self._localized(items[0].get("category_title") or {}),
                    "products": len(items),
                    "banks": len({i.get("bank_slug") for i in items if i.get("bank_slug")}),
                    "rate_attribute": self.rate_attribute(slug),
                    "attributes": [k for k, _ in counts.most_common(40)],
                }
            )
        cat_rows.sort(key=lambda r: r["products"], reverse=True)
        return {"categories": cat_rows, "banks": self.banks()}

    def banks(self) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for p in self._products:
            slug = p.get("bank_slug")
            if isinstance(slug, str) and slug:
                grouped.setdefault(slug, []).append(p)

        rows = [
            {
                "slug": slug,
                "name": self._localized(items[0].get("bank_title") or {}),
                "products": len(items),
            }
            for slug, items in grouped.items()
        ]
        rows.sort(key=lambda r: r["products"], reverse=True)
        return rows

    def resolve_bank(self, user_input: str) -> str | None:
        needle = _normalize(user_input)
        if not needle:
            return None

        seen: dict[str, dict[str, Any]] = {}
        for p in self._products:
            slug = p.get("bank_slug")
            if isinstance(slug, str) and slug and slug not in seen:
                seen[slug] = p

        for slug in seen:
            if _normalize(slug) == needle:
                return slug

        for slug, p in seen.items():
            titles = p.get("bank_title") or {}
            title_values = titles.values() if isinstance(titles, dict) else (titles if isinstance(titles, list) else [])
            for title in title_values:
                name = _normalize(str(title))
                if name and (needle in name or name in needle):
                    return slug

        return None

    def search(self, args: dict[str, Any]) -> dict[str, Any]:
        category = self._string_arg(args, "category_slug")
        raw_banks = args.get("bank_slugs") or []
        banks = [b for b in raw_banks if isinstance(b, str)] if isinstance(raw_banks, list) else []
        raw_filters = args.get("filters") or []
        filters = self._parse_filters(raw_filters if isinstance(raw_filters, list) else [])
        limit = max(1, min(int(args.get("limit") or 5), self._max_results))

        products = list(self._products)

        if category is not None:
            products = [p for p in products if p.get("category_slug") == category]
            if not products:
                return {"error": f"Unknown category_slug '{category}'. Call list_categories to see valid slugs."}

        if banks:
            resolved_slugs: list[str] = []
            for bank in banks:
                slug = self.resolve_bank(bank)
                if slug is None:
                    return {
                        "error": f"Unknown bank '{bank}'. Use a slug or name from list_categories.banks.",
                        "banks": self.banks(),
                    }
                resolved_slugs.append(slug)
            slug_set = set(resolved_slugs)
            products = [p for p in products if p.get("bank_slug") in slug_set]

        grouped_text: dict[str, list[dict[str, Any]]] = {}
        other_filters: list[dict[str, Any]] = []
        for f in filters:
            attr = str(f.get("attribute") or "")
            op = str(f.get("op") or "eq")
            if attr in _TEXT_FIELDS and op == "contains":
                needle = _normalize(str(f.get("value") or ""))
                grouped_text.setdefault(needle, []).append(f)
            else:
                other_filters.append(f)

        for needle_filters in grouped_text.values():
            products = [
                p
                for p in products
                if any(self._matches(p, f["attribute"], f["op"], f["value"]) for f in needle_filters)
            ]

        for f in other_filters:
            attr = self._resolve_attribute(str(f.get("attribute") or ""), category)
            if attr is None:
                return {"error": 'A filter needs category_slug when it uses the generic attribute "rate".'}
            op = str(f.get("op") or "eq")
            val = f.get("value")
            products = [p for p in products if self._matches(p, attr, op, val)]

        sort_by = self._string_arg(args, "sort_by")
        if sort_by is not None:
            attr = self._resolve_attribute(sort_by, category)
            if attr is None:
                return {"error": 'sort_by "rate" needs category_slug.'}
            descending = args.get("sort_dir", "asc") == "desc"
            products = self._sorted(products, attr, descending)
        elif not banks:
            products = self._diversify_by_bank(products)

        total = len(products)
        rows = [self._row(p, category) for p in products[:limit]]
        result: dict[str, Any] = {"total_matches": total, "shown": len(rows), "products": rows}

        rate_types = {r["rate_type"] for r in rows if r.get("rate_type")}
        if len(rate_types) > 1:
            result["rate_note"] = (
                "These products calculate interest in different ways (see rate_type), "
                "so their rate numbers are not directly comparable."
            )

        if total > len(rows) and total <= 60:
            result["all_titles"] = {
                p["slug"]: self._localized(p.get("title") or {})[:70] for p in products
            }

        if total == 0 and filters:
            samples = self._sample_values(category, filters)
            result["hint"] = (
                "No product matched. Drop or loosen a filter (one distinctive word, in Arabic or English). "
                "Values that exist for the filtered attributes: "
                + json.dumps(samples, ensure_ascii=False)
            )

        return result

    def details(self, slug: str) -> dict[str, Any]:
        product = next((p for p in self._products if p.get("slug") == slug), None)
        if product is None:
            return {"error": f"No product with slug '{slug}'."}

        row = self._row(product, None)
        row.update(
            {
                "description": self._localized(product.get("description") or {})[:600],
                "features": [self._localized(f) for f in (product.get("features") or []) if isinstance(f, dict)],
                "attributes": self._facts(product.get("attrs") or {}, None),
            }
        )
        return row

    def compare(self, slugs: list[str]) -> dict[str, Any]:
        unique_slugs = list(dict.fromkeys(s for s in slugs if isinstance(s, str) and s))
        if not (2 <= len(unique_slugs) <= 4):
            return {"error": "compare_products needs 2 to 4 product slugs."}

        slug_set = set(unique_slugs)
        products = [p for p in self._products if p.get("slug") in slug_set]
        if len(products) < 2:
            return {"error": "Fewer than two of those slugs exist."}

        shared: Counter[str] = Counter()
        for p in products:
            for attr in (p.get("attrs") or {}):
                shared[attr] += 1
        top_attrs = [k for k, _ in shared.most_common(24)]

        return {
            "products": [self._row(p, None) for p in products],
            "comparison": {
                attr: {
                    p["slug"]: self._text(p["attrs"][attr]) if attr in (p.get("attrs") or {}) else None
                    for p in products
                }
                for attr in top_attrs
            },
        }

    def _row(self, product: dict[str, Any], category: str | None) -> dict[str, Any]:
        cat = category or product.get("category_slug")
        rate_attr = self.rate_attribute(product.get("category_slug"))
        attrs = product.get("attrs") or {}
        rate_type = self._rate_type(attrs)

        row: dict[str, Any] = {}
        if rate_type is not None:
            row["rate_type"] = rate_type
        row.update(
            {
                "slug": product["slug"],
                "title": self._localized(product.get("title") or {}),
                "bank_slug": product.get("bank_slug"),
                "bank": self._localized(product.get("bank_title") or {}),
                "category": cat,
                "url": f"/products/{product['slug']}",
                "about": self._localized(product.get("description") or {})[:220],
                "rate_attribute": rate_attr,
                "facts": self._facts(attrs, rate_attr, max_items=9),
            }
        )
        return row

    def _rate_type(self, attrs: dict[str, dict[str, Any]]) -> str | None:
        for slug, attr in attrs.items():
            if slug.endswith("interest_type"):
                val = self._text(attr)
                if val.lower().startswith("decreasing"):
                    return "declining balance" + val[len("decreasing"):]
                return val
        return None

    def _facts(
        self,
        attrs: dict[str, dict[str, Any]],
        first: str | None,
        max_items: int | None = None,
    ) -> dict[str, str]:
        facts: dict[str, str] = {}
        if first and first in attrs:
            facts[first] = self._text(attrs[first])

        for key in _PRIORITY_ELIGIBILITY:
            if key in attrs and key not in facts:
                facts[key] = self._text(attrs[key])

        for slug, attr in attrs.items():
            if slug in facts:
                continue
            text = self._text(attr)
            if max_items is not None and len(text) > 60:
                continue
            facts[slug] = text
            if max_items is not None and len(facts) >= max_items:
                break

        return facts

    def _text(self, attribute: dict[str, Any]) -> str:
        value = attribute.get("v")
        if isinstance(value, (str, int, float, bool)):
            raw = str(value)
        else:
            raw = json.dumps(value, ensure_ascii=False)
        text = re.sub(r"\s+", " ", raw).strip()
        if len(text) > _MAX_TEXT:
            text = text[:_MAX_TEXT] + "…"
        suffix = attribute.get("s")
        is_num = isinstance(value, (int, float)) or (
            isinstance(value, str) and bool(re.fullmatch(r"-?\d+(?:\.\d+)?", value.strip()))
        )
        return f"{text}{suffix}" if isinstance(suffix, str) and suffix and is_num else text

    def _matches(self, product: dict[str, Any], attribute: str, op: str, expected: Any) -> bool:
        if attribute in _TEXT_FIELDS:
            matched = self._matches_text(product, attribute, str(expected) if isinstance(expected, (str, int, float)) else "")
            return not matched if op == "not_contains" else matched

        entry = (product.get("attrs") or {}).get(attribute)
        if entry is None:
            return False

        value = entry.get("v")

        if op == "not_contains":
            haystack = (str(value) if isinstance(value, (str, int, float, bool)) else json.dumps(value, ensure_ascii=False)).lower()
            needle = str(expected).strip().lower() if isinstance(expected, (str, int, float)) else ""
            return needle == "" or needle not in haystack

        if op in {"gte", "lte", "between"}:
            num = parse_number(value)
            if num is None:
                return False
            if op == "gte":
                target = parse_number(expected)
                return num >= (target if target is not None else math.inf)
            if op == "lte":
                target = parse_number(expected)
                return num <= (target if target is not None else -math.inf)
            if isinstance(expected, list) and len(expected) == 2:
                lo, hi = parse_number(expected[0]), parse_number(expected[1])
                return num >= (lo if lo is not None else math.inf) and num <= (hi if hi is not None else -math.inf)
            return False

        haystack = (str(value) if isinstance(value, (str, int, float, bool)) else json.dumps(value, ensure_ascii=False)).lower()
        needle = str(expected).strip().lower() if isinstance(expected, (str, int, float)) else ""
        if op == "contains":
            return needle != "" and needle in haystack

        wanted = parse_number(expected)
        actual = parse_number(value)
        return haystack == needle or (wanted is not None and actual is not None and abs(wanted - actual) < 0.00001)

    def _sorted(self, products: list[dict[str, Any]], attribute: str, descending: bool) -> list[dict[str, Any]]:
        with_num: list[tuple[float, dict[str, Any]]] = []
        without: list[dict[str, Any]] = []
        for p in products:
            entry = (p.get("attrs") or {}).get(attribute)
            num = parse_number(entry.get("v")) if entry is not None else None
            if num is not None:
                with_num.append((num, p))
            else:
                without.append(p)
        with_num.sort(key=lambda pair: pair[0], reverse=descending)
        return [p for _, p in with_num] + without

    def _diversify_by_bank(self, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for p in products:
            slug = p.get("bank_slug")
            key = slug if isinstance(slug, str) and slug else "__none__"
            buckets.setdefault(key, []).append(p)

        interleaved: list[dict[str, Any]] = []
        round_idx = 0
        while True:
            added = False
            for items in buckets.values():
                if round_idx < len(items):
                    interleaved.append(items[round_idx])
                    added = True
            if not added:
                break
            round_idx += 1
        return interleaved

    def _parse_filters(self, raw: list[Any]) -> list[dict[str, Any]]:
        parsed: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, str):
                m = _FILTER_RE.match(item)
                if m:
                    parsed.append(
                        {
                            "attribute": m.group(1),
                            "op": re.sub(r"\s+", "_", m.group(2).lower()),
                            "value": m.group(3),
                        }
                    )
            elif isinstance(item, dict) and item.get("attribute"):
                parsed.append(
                    {
                        "attribute": str(item["attribute"]),
                        "op": re.sub(r"\s+", "_", str(item.get("op") or "eq").lower()),
                        "value": item.get("value"),
                    }
                )
        return parsed

    def _sample_values(self, category: str | None, filters: list[dict[str, Any]]) -> dict[str, list[str]]:
        pool = [p for p in self._products if p.get("category_slug") == category] if category else self._products
        samples: dict[str, list[str]] = {}
        for f in filters:
            attr = self._resolve_attribute(str(f.get("attribute") or ""), category)
            if not attr:
                continue
            vals: list[str] = []
            seen: set[str] = set()
            for p in pool:
                entry = (p.get("attrs") or {}).get(attr)
                if entry is not None:
                    t = self._text(entry)
                    if t and t not in seen:
                        seen.add(t)
                        vals.append(t)
                        if len(vals) >= 8:
                            break
            samples[attr] = vals
        return samples

    def _matches_text(self, product: dict[str, Any], field: str, needle: str) -> bool:
        norm_needle = _normalize(needle)
        if not norm_needle:
            return False

        if field == "title":
            sources: list[Any] = [product.get("title") or {}]
        elif field == "bank":
            sources = [product.get("bank_title") or {}, [product.get("bank_slug") or ""]]
        elif field == "features":
            sources = list(product.get("features") or [])
        else:
            sources = [product.get("description") or {}, product.get("title") or {}, *(product.get("features") or [])]

        for source in sources:
            values = source.values() if isinstance(source, dict) else (source if isinstance(source, list) else [source])
            for text in values:
                if isinstance(text, str) and norm_needle in _normalize(text):
                    return True
        return False

    def _resolve_attribute(self, name: str, category: str | None) -> str | None:
        cleaned = name.strip()
        return self.rate_attribute(category) if cleaned == "rate" else cleaned

    def _string_arg(self, args: dict[str, Any], key: str) -> str | None:
        val = args.get(key)
        return val.strip() if isinstance(val, str) and val.strip() else None

    def _localized(self, mapping: dict[str, Any] | list[Any]) -> str:
        if not isinstance(mapping, dict) or not mapping:
            return ""
        val = mapping.get(self._locale) or mapping.get("en")
        if val:
            return str(val)
        for v in mapping.values():
            if v:
                return str(v)
        return ""
