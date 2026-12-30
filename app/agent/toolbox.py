from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.agent.calculators import deposit_return, loan_installment
from app.agent.num import normalize_digits
from app.data.knowledge_index import KnowledgeIndex
from app.data.product_index import ProductIndex

logger = logging.getLogger(__name__)
_CUSTOMER_SCALE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(الف|ألف|آلاف|الاف|alf|k(?![a-z])|thousand|مليون|ملايين|million|mn(?![a-z])|m(?![a-z]))",
    re.IGNORECASE,
)
_MILLION_SCALE_RE = re.compile(r"^(?:مليون|ملايين|million|mn|m)$", re.IGNORECASE)
_YEAR_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?|سنة|سنه|سنوات|سنين|عام|أعوام|اعوام)\b", re.IGNORECASE)
_ARABIC_PHRASE_AMOUNTS = (
    (re.compile(r"مليون\s+ونص(?:ف)?"), "1500000"),
    (re.compile(r"نص(?:ف)?\s+مليون"), "500000"),
    (re.compile(r"ربع\s+مليون"), "250000"),
    (re.compile(r"(?:مية|ميه|مائة|مائه)\s*(?:ألف|الف)"), "100000"),
)


class AgentToolbox:
    def __init__(self, products: ProductIndex, knowledge: KnowledgeIndex, locale: str | None = None) -> None:
        self._products = products
        self._knowledge = knowledge
        self._locale = locale
        self._shown: list[str] = []
        self._shown_rows: dict[str, dict[str, Any]] = {}
        self._latest: list[str] = []
        self._last_category: str | None = None
        self._corpus: str = ""

    def definitions(self) -> list[dict[str, Any]]:
        string_t = {"type": "string"}
        return [
            self._tool(
                "list_categories",
                "List every product category and every bank (slug and name). Call this only if the customer asks for a category not already listed in the system instructions.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            self._tool(
                "search_products",
                'Search and rank bank products. Never read the product-level rating as an interest rate; to sort or filter by interest use the attribute "rate" together with category_slug. Numeric ops parse values like "19,999 EGP". Besides attributes you can filter the text fields title, description, features and bank with "contains" or "not_contains", for example "title contains pension" or "title not_contains doctors".',
                {
                    "type": "object",
                    "properties": {
                        "category_slug": string_t,
                        "bank_slugs": {
                            "type": "array",
                            "items": string_t,
                            "description": "Bank slugs or names (any language)",
                        },
                        "filters": {
                            "type": "array",
                            "items": string_t,
                            "description": 'Each filter is one string "attribute op value" where op is eq, contains, not_contains, gte or lte.',
                        },
                        "sort_by": {"type": "string", "description": 'attribute slug, or "rate"'},
                        "sort_dir": {"type": "string", "enum": ["asc", "desc"]},
                        "limit": {"type": "integer"},
                    },
                    "additionalProperties": False,
                },
            ),
            self._tool(
                "get_product",
                "Full details of one product by slug.",
                {
                    "type": "object",
                    "properties": {"slug": string_t},
                    "required": ["slug"],
                    "additionalProperties": False,
                },
            ),
            self._tool(
                "compare_products",
                "Compare 2 to 4 products side by side by slug.",
                {
                    "type": "object",
                    "properties": {"slugs": {"type": "array", "items": string_t}},
                    "required": ["slugs"],
                    "additionalProperties": False,
                },
            ),
            self._tool(
                "loan_installment",
                "Monthly installment, total paid and total interest of a declining-balance loan. Use this for any installment question instead of computing yourself.",
                {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number", "description": "loan amount in EGP"},
                        "annual_rate_percent": {"type": "number"},
                        "months": {"type": "integer"},
                    },
                    "required": ["amount", "annual_rate_percent", "months"],
                    "additionalProperties": False,
                },
            ),
            self._tool(
                "deposit_return",
                "Simple-interest return of a deposit or certificate before tax: returns monthly_interest, quarterly_interest, yearly_interest, total_interest, and total_after_term. Pass either years (e.g. 3) OR months (e.g. 6). Use this instead of computing yourself.",
                {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "annual_rate_percent": {"type": "number"},
                        "years": {"type": "number"},
                        "months": {"type": "number"},
                    },
                    "required": ["amount", "annual_rate_percent"],
                    "additionalProperties": False,
                },
            ),
            self._tool(
                "search_knowledge",
                "Search the portal FAQs, glossary and articles to explain banking concepts (for example the difference between a fixed and a variable rate).",
                {
                    "type": "object",
                    "properties": {"query": string_t},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        logger.debug("Agent tool call: %s(%s)", name, arguments)
        try:
            if name == "search_products":
                cat_arg = arguments.get("category_slug")
                if isinstance(cat_arg, str) and cat_arg.strip():
                    self._last_category = cat_arg.strip()

            if name == "list_categories":
                result = self._products.categories(self._locale)
            elif name == "search_products":
                result = self._remember(self._products.search(arguments, self._locale))
            elif name == "get_product":
                result = self._remember(self._products.details(str(arguments.get("slug") or ""), self._locale))
            elif name == "compare_products":
                slugs = arguments.get("slugs") or []
                result = self._remember(self._products.compare(slugs if isinstance(slugs, list) else [], self._locale))
            elif name == "loan_installment":
                result = loan_installment(arguments)
            elif name == "deposit_return":
                result = deposit_return(arguments)
            elif name == "search_knowledge":
                result = self._knowledge.search(str(arguments.get("query") or ""))
            else:
                result = {"error": f"Unknown tool '{name}'."}
        except Exception as exc:
            logger.exception("Tool %s failed: %s", name, exc)
            result = {"error": "The tool failed. Answer without it or say the data is unavailable."}

        self._corpus += " " + json.dumps(result, ensure_ascii=False)
        return self._slim_for_model(result) if name == "search_products" else result

    def note_customer_text(self, text: str) -> None:
        cleaned = normalize_digits(text).replace(",", "")
        self._corpus += " " + cleaned
        for match in _CUSTOMER_SCALE_RE.finditer(cleaned):
            mult = 1_000_000 if _MILLION_SCALE_RE.match(match.group(2)) else 1_000
            expanded = f"{float(match.group(1)) * mult:.2f}".rstrip("0").rstrip(".")
            self._corpus += f" {expanded}"
        for pattern, val in _ARABIC_PHRASE_AMOUNTS:
            if pattern.search(cleaned):
                self._corpus += f" {val}"
        for ymatch in _YEAR_DURATION_RE.finditer(cleaned):
            months = f"{float(ymatch.group(1)) * 12:.2f}".rstrip("0").rstrip(".")
            self._corpus += f" {months}"

    @property
    def corpus(self) -> str:
        return self._corpus

    @property
    def last_category(self) -> str | None:
        return self._last_category

    def shown_products(self, limit: int = 5, latest_only: bool = False) -> list[dict[str, Any]]:
        slugs = self._latest if (latest_only and self._latest) else self._shown
        return [self._shown_rows[s] for s in slugs[:limit] if s in self._shown_rows]

    def _remember(self, result: dict[str, Any]) -> dict[str, Any]:
        if isinstance(result.get("products"), list):
            rows = result["products"]
        elif "slug" in result:
            rows = [result]
        else:
            rows = []

        if rows:
            self._latest = [r["slug"] for r in rows if isinstance(r, dict) and r.get("slug")]
            for row in rows:
                if isinstance(row, dict):
                    cat = row.get("category")
                    if isinstance(cat, str) and cat:
                        self._last_category = cat
                    if row.get("slug"):
                        slug = row["slug"]
                        if slug not in self._shown_rows:
                            self._shown.append(slug)
                        self._shown_rows[slug] = row
        return result

    @staticmethod
    def _slim_for_model(result: dict[str, Any]) -> dict[str, Any]:
        products = result.get("products")
        if not isinstance(products, list) or not products:
            return result

        cats = list({r.get("category") for r in products if isinstance(r, dict) and r.get("category")})
        single_cat = len(cats) == 1
        slimmed = dict(result)
        if single_cat and products[0].get("rate_attribute"):
            slimmed["rate_attribute"] = products[0]["rate_attribute"]

        slim_rows: list[dict[str, Any]] = []
        for row in products:
            if not isinstance(row, dict):
                continue
            r = {k: v for k, v in row.items() if k not in {"url", "bank_slug", "rate_attribute"}}
            if single_cat:
                r.pop("category", None)
            about = r.get("about")
            if isinstance(about, str) and len(about) > 140:
                r["about"] = about[:140] + "…"
            facts = r.get("facts")
            if isinstance(facts, dict) and len(facts) > 11:
                r["facts"] = dict(list(facts.items())[:11])
            slim_rows.append(r)

        slimmed["products"] = slim_rows
        return slimmed

    @staticmethod
    def _tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
