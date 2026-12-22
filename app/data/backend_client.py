from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.config import DEFAULT_RATE_ATTRIBUTES, Settings

logger = logging.getLogger(__name__)


@dataclass
class CatalogData:
    products: list[dict[str, Any]]
    rate_attributes: dict[str, str]


class BackendDataClient:
    """Fetches & TTL-caches read-only catalog and knowledge from Laravel `/internal/ai/*`
    or optional local JSON snapshots (for offline AI development)."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._http = http_client
        self._catalog_cache: dict[str, tuple[float, CatalogData]] = {}
        self._knowledge_cache: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}

    async def get_catalog(self, tenant: str) -> CatalogData:
        now = time.monotonic()
        cached = self._catalog_cache.get(tenant)
        if cached and (now - cached[0]) < self._settings.catalog_cache_ttl:
            return cached[1]

        if self._settings.catalog_snapshot_path:
            data = self._load_catalog_snapshot(self._settings.catalog_snapshot_path)
            self._catalog_cache[tenant] = (now, data)
            return data

        payload = await self._fetch_json("/internal/ai/catalog", tenant=tenant, locale="ar")
        inner = payload.get("data", payload) if isinstance(payload, dict) else {}
        products = inner.get("products") or []
        rate_attributes = inner.get("rate_attributes") or dict(DEFAULT_RATE_ATTRIBUTES)

        catalog = CatalogData(products=products, rate_attributes=rate_attributes)
        if products:
            self._catalog_cache[tenant] = (now, catalog)
        return catalog

    async def get_knowledge(self, tenant: str, locale: str) -> list[dict[str, Any]]:
        key = (tenant, locale)
        now = time.monotonic()
        cached = self._knowledge_cache.get(key)
        if cached and (now - cached[0]) < self._settings.knowledge_cache_ttl:
            return cached[1]

        if self._settings.knowledge_snapshot_path:
            docs = self._load_knowledge_snapshot(self._settings.knowledge_snapshot_path)
            self._knowledge_cache[key] = (now, docs)
            return docs

        try:
            payload = await self._fetch_json("/internal/ai/knowledge", tenant=tenant, locale=locale)
            inner = payload.get("data", payload) if isinstance(payload, dict) else {}
            docs = inner.get("documents") or []
            if docs:
                self._knowledge_cache[key] = (now, docs)
            return docs
        except Exception as exc:
            logger.warning("Failed to fetch knowledge documents from backend: %s", exc)
            return cached[1] if cached else []

    async def _fetch_json(self, path: str, tenant: str, locale: str) -> dict[str, Any]:
        url = f"{self._settings.backend_api_url.rstrip('/')}{path}"
        headers = {
            "Accept": "application/json",
            "X-tenant": tenant,
            "Accept-Language": locale,
        }
        if self._settings.internal_token:
            headers["X-Internal-Token"] = self._settings.internal_token

        if self._http is not None:
            resp = await self._http.get(url, headers=headers, timeout=10.0)
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.json()

    def _load_catalog_snapshot(self, path: str) -> CatalogData:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        inner = raw.get("data", raw) if isinstance(raw, dict) else {}
        if isinstance(raw, list):
            return CatalogData(products=raw, rate_attributes=dict(DEFAULT_RATE_ATTRIBUTES))
        return CatalogData(
            products=inner.get("products") or [],
            rate_attributes=inner.get("rate_attributes") or dict(DEFAULT_RATE_ATTRIBUTES),
        )

    def _load_knowledge_snapshot(self, path: str) -> list[dict[str, Any]]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw
        inner = raw.get("data", raw) if isinstance(raw, dict) else {}
        return inner.get("documents") or []
