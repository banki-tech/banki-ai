from __future__ import annotations

import hashlib
import re
from typing import Any

from app.agent.num import normalize_digits

_SNIPPET = 600
_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0640]")
_ARABIC_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})
_TOKEN_RE = re.compile(r"[\w]{3,}", re.UNICODE)
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_PREFIX_RE = re.compile(r"^(وال|بال|لل|ال)")
_SUFFIX_RE = re.compile(r"(ات|ون|ين|ه)$")


def _stem(token: str) -> str:
    if not _ARABIC_RE.search(token):
        return token
    token = _PREFIX_RE.sub("", token)
    return _SUFFIX_RE.sub("", token) if len(token) > 4 else token


def tokenize(text: str) -> list[str]:
    text = normalize_digits(text).lower()
    text = _TASHKEEL_RE.sub("", text).translate(_ARABIC_NORM)
    seen: dict[str, None] = {}
    for word in _TOKEN_RE.findall(text):
        word = word.replace("_", "")
        if len(word) >= 3:
            seen[_stem(word)] = None
    return list(seen.keys())


class KnowledgeIndex:
    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self._documents = documents

    def search(self, query: str, limit: int = 4) -> dict[str, Any]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return {"error": "query is empty."}

        seen_keys: set[str] = set()
        scored: list[tuple[int, dict[str, Any]]] = []

        for doc in self._documents:
            title = str(doc.get("title") or "")
            text = str(doc.get("text") or "")
            digest = hashlib.md5(f"{title}|{text}".encode()).hexdigest()
            if digest in seen_keys:
                continue
            seen_keys.add(digest)

            score = self._score(query_tokens, title, text)
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        capped = max(1, min(limit, 6))

        return {
            "results": [
                {
                    "type": doc.get("type"),
                    "title": str(doc.get("title") or ""),
                    "text": str(doc.get("text") or "")[:_SNIPPET],
                    "url": doc.get("url"),
                }
                for _, doc in scored[:capped]
            ]
        }

    def _score(self, query_tokens: list[str], title: str, text: str) -> int:
        title_tokens = set(tokenize(title))
        text_tokens = set(tokenize(text))
        total = 0
        for tok in query_tokens:
            if tok in title_tokens:
                total += 3
            if tok in text_tokens:
                total += 1
        return total
