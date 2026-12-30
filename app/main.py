from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException

from app.agent.loop import AgentLoopService, detect_locale
from app.config import Settings, get_settings
from app.data.backend_client import BackendDataClient
from app.data.knowledge_index import KnowledgeIndex
from app.data.product_index import ProductIndex
from app.llm.client import LlmClient
from app.schemas import ChatRequest, ChatResponse

logging.basicConfig(
    level=get_settings().log_level,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.backend = BackendDataClient(settings)
    app.state.llm = LlmClient(settings)
    app.state.agent = AgentLoopService(settings, app.state.llm)
    yield


app = FastAPI(
    title="BankiHub AI Service (Ask Nour)",
    version="0.2.0",
    lifespan=lifespan,
)


def verify_internal_token(
    x_internal_token: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    expected = settings.internal_token.strip()
    if not expected:
        return
    provided = (x_internal_token or "").strip()
    if not provided or not hmac.compare_digest(expected, provided):
        raise HTTPException(status_code=401, detail="Unauthorized internal AI request.")


def _parse_locale(accept_language: str | None) -> str:
    if not accept_language:
        return "ar"
    primary = accept_language.split(",")[0].strip().lower()
    return "en" if primary.startswith("en") else "ar"


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {
        "status": "ok",
        "model": settings.llm_model,
        "llm_configured": bool(settings.llm_api_key.strip()),
    }


@app.post("/v1/chat", response_model=ChatResponse, dependencies=[Depends(verify_internal_token)])
async def chat(
    payload: ChatRequest,
    x_tenant: str | None = Header(default=None),
    accept_language: str | None = Header(default="ar"),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    tenant = (x_tenant or settings.default_tenant).strip().lower() or settings.default_tenant
    page_locale = _parse_locale(accept_language)
    chat_locale = detect_locale(payload.message.strip(), payload.history, page_locale)

    backend: BackendDataClient = app.state.backend
    agent: AgentLoopService = app.state.agent

    try:
        catalog = await backend.get_catalog(tenant)
        docs = await backend.get_knowledge(tenant, chat_locale)
    except Exception:
        return agent.unavailable(chat_locale)

    product_index = ProductIndex(
        products=catalog.products,
        rate_attributes=catalog.rate_attributes,
        locale=chat_locale,
        max_results=settings.max_results,
    )
    knowledge_index = KnowledgeIndex(docs)

    return await agent.answer(
        message=payload.message.strip(),
        history=payload.history,
        products=product_index,
        knowledge=knowledge_index,
        rate_attributes=catalog.rate_attributes,
        locale=chat_locale,
        tenant=tenant,
    )
