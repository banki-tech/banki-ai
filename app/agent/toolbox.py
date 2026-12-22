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
_CUSTOMER_SCALE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(الف|ألف|k|thousand|مليون|million)", re.IGNORECASE)


class AgentToolbox:
    def __init__(self, products: ProductIndex, knowledge: KnowledgeIndex) -> None:
        self._products = products
        self._knowledge = knowledge
        self._shown: list[str] = []
        self._shown_rows: dict[str, dict[str, Any]] = {}
        self._latest: list[str] = []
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
                "Simple-interest return of a deposit or certificate before tax: yearly interest and total after the term. Use this instead of computing yourself.",
                {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "annual_rate_percent": {"type": "number"},
                        "years": {"type": "number"},
                    },
                    "required": ["amount", "annual_rate_percent", "years"],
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
            if name == "list_categories":
                result = self._products.categories()
            elif name == "search_products":
                result = self._remember(self._products.search(arguments))
            elif name == "get_product":
                result = self._remember(self._products.details(str(arguments.get("slug") or "")))
            elif name == "compare_products":
                slugs = arguments.get("slugs") or []
                result = self._remember(self._products.compare(slugs if isinstance(slugs, list) else []))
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
        return result

    def note_customer_text(self, text: str) -> None:
        cleaned = normalize_digits(text).replace(",", "")
        self._corpus += " " + cleaned
        for match in _CUSTOMER_SCALE_RE.finditer(cleaned):
            mult = 1_000_000 if match.group(2).lower() in {"مليون", "million"} else 1_000
            self._corpus += f" {float(match.group(1)) * mult}"

    @property
    def corpus(self) -> str:
        return self._corpus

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
                if isinstance(row, dict) and row.get("slug"):
                    slug = row["slug"]
                    if slug not in self._shown_rows:
                        self._shown.append(slug)
                    self._shown_rows[slug] = row
        return result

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
