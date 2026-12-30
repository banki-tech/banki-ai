from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


class LlmClient:
    """Async OpenAI-compatible Chat Completions client for FreeLLMAPI / LiteLLM / OpenRouter / Groq."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._http = http_client

    @property
    def is_available(self) -> bool:
        return bool(self._settings.llm_api_key.strip() and self._settings.llm_base_url.strip())

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.llm_api_key}",
            "Content-Type": "application/json",
        }

        body: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": self._settings.llm_temperature,
        }
        if self._settings.llm_max_tokens > 0:
            body["max_completion_tokens"] = self._settings.llm_max_tokens
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self._settings.llm_reasoning_effort.strip():
            body["reasoning_effort"] = self._settings.llm_reasoning_effort.strip()

        req_timeout = timeout if timeout is not None else float(self._settings.llm_request_timeout)

        last_exc: Exception | None = None
        for attempt in range(2):
            attempt_started = time.monotonic()
            try:
                if self._http is not None:
                    response = await self._http.post(url, headers=headers, json=body, timeout=req_timeout)
                else:
                    async with httpx.AsyncClient(timeout=req_timeout) as client:
                        response = await client.post(url, headers=headers, json=body)

                if response.status_code == 503 and attempt == 0:
                    logger.warning("LLM router returned 503, retrying once...")
                    continue

                response.raise_for_status()
                routed_via = response.headers.get("X-Routed-Via", "")
                if routed_via:
                    logger.debug(
                        "LLM router selected upstream: requested=%s routed_via=%s cache=%s",
                        self._settings.llm_model,
                        routed_via,
                        response.headers.get("X-FreeLLM-Cache", ""),
                    )
                return response.json()
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                elapsed = time.monotonic() - attempt_started
                if attempt == 0 and elapsed < 12.0 and req_timeout >= 6.0:
                    logger.warning("Fast transient LLM error after %.1fs (%s), retrying once...", elapsed, exc)
                    continue
                raise

        assert last_exc is not None
        raise last_exc
