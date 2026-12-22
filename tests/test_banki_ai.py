from __future__ import annotations

import json

import httpx
import respx
from fastapi.testclient import TestClient

from app.agent.calculators import deposit_return, loan_installment
from app.agent.loop import AgentLoopService
from app.agent.number_guard import ungrounded_numbers
from app.agent.pii_scrubber import scrub_pii
from app.config import Settings
from app.data.backend_client import BackendDataClient
from app.data.knowledge_index import KnowledgeIndex
from app.data.product_index import ProductIndex
from app.llm.client import LlmClient
from app.main import app, get_settings

SAMPLE_PRODUCTS = [
    {
        "slug": "cib-loan",
        "title": {"en": "CIB Personal Loan", "ar": "قرض شخصي CIB"},
        "bank_slug": "cib",
        "bank_title": {"en": "CIB", "ar": "البنك التجاري الدولي"},
        "description": {"en": "For salaried private sector employees.", "ar": "لموظفي القطاع الخاص."},
        "features": [{"en": "Fast approval", "ar": "موافقة سريعة"}],
        "category_slug": "personal-loans",
        "category_title": {"en": "Personal Loans", "ar": "القروض الشخصية"},
        "attrs": {
            "loan_interest_rate": {"v": "19", "s": "%"},
            "interest_type": {"v": "Decreasing", "s": None},
            "annual_fee": {"v": "Free", "s": None},
            "minimum_salary": {"v": "5,000 EGP", "s": None},
        },
    },
    {
        "slug": "misr-doctors-loan",
        "title": {"en": "Banque Misr Doctors Loan", "ar": "قرض أطباء بنك مصر"},
        "bank_slug": "banque-misr",
        "bank_title": {"en": "Banque Misr", "ar": "بنك مصر"},
        "description": {"en": "Exclusive for doctors and clinics.", "ar": "للأطباء وأصحاب العيادات فقط."},
        "features": [],
        "category_slug": "personal-loans",
        "category_title": {"en": "Personal Loans", "ar": "القروض الشخصية"},
        "attrs": {
            "loan_interest_rate": {"v": "16.5", "s": "%"},
            "interest_type": {"v": "Fixed", "s": None},
            "annual_fee": {"v": "500 EGP", "s": None},
        },
    },
]

SAMPLE_DOCS = [
    {
        "type": "faq",
        "title": "ما الفرق بين الفائدة الثابتة والمتغيرة؟",
        "text": "الفائدة الثابتة لا تتغير طوال مدة الشهادة، بينما المتغيرة ترتبط بسعر البنك المركزي.",
        "url": None,
    },
    {
        "type": "faq",
        "title": "ما الفرق بين الفائدة الثابتة والمتغيرة؟",
        "text": "الفائدة الثابتة لا تتغير طوال مدة الشهادة، بينما المتغيرة ترتبط بسعر البنك المركزي.",
        "url": None,
    },
]


def test_pii_scrubber_masks_egyptian_pii_and_preserves_financial_numbers():
    raw = (
        "رقمي القومي 29501011234567 وتليفوني 01012345678 أو +20 011 2345 6789 "
        "و ٠١٢٣٤٥٦٧٨٩٠ وإيميلي user@bank.eg و IBAN EG380019000500000000263180002 "
        "وكارتي 4111 1111 1111 1111. معايا 200,000 جنيه ومرتبي 15000 بفائدة 22.5% على 3 سنين."
    )
    cleaned = scrub_pii(raw)
    assert "[REDACTED_NATIONAL_ID]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_IBAN]" in cleaned
    assert "[REDACTED_CARD]" in cleaned
    assert "29501011234567" not in cleaned
    assert "01012345678" not in cleaned
    assert "٠١٢٣٤٥٦٧٨٩٠" not in cleaned
    assert "user@bank.eg" not in cleaned
    assert "4111 1111 1111 1111" not in cleaned
    assert "200,000" in cleaned
    assert "15000" in cleaned
    assert "22.5%" in cleaned
    assert "3 سنين" in cleaned


def test_number_guard_catches_hallucinated_numbers_and_currency_percentage_leak():
    corpus = '[{"rate": "19%", "min_deposit": "100 EGP", "amount": 200000}]'
    assert ungrounded_numbers("الفائدة 19% لمبلغ 200 ألف جنيه و 3 خيارات.", corpus) == []
    assert ungrounded_numbers("الفائدة 25% ورسوم 750 جنيه.", corpus) == ["25", "750"]
    # Currency amount "100 EGP" must NOT ground hallucinated "100%"
    assert ungrounded_numbers("العائد 100%", corpus) == ["100"]


def test_calculators():
    loan = loan_installment({"amount": 100000, "annual_rate_percent": 18, "months": 12})
    assert loan["monthly_installment"] == 9168.0
    assert loan["total_paid"] == 110015.99

    dep = deposit_return({"amount": 200000, "annual_rate_percent": 20, "years": 3})
    assert dep["yearly_interest"] == 40000.0
    assert dep["total_interest"] == 120000.0
    assert dep["total_after_term"] == 320000.0

    assert "error" in loan_installment({"amount": -5, "annual_rate_percent": 10, "months": 12})


def test_product_index_search_sort_filter_and_bank_resolution():
    idx = ProductIndex(SAMPLE_PRODUCTS, locale="ar")
    assert idx.resolve_bank("البنك التجاري الدولي") == "cib"
    assert idx.resolve_bank("banque misr") == "banque-misr"

    res = idx.search(
        {
            "category_slug": "personal-loans",
            "filters": ["title not_contains أطباء", "annual_fee lte 0"],
            "sort_by": "rate",
            "sort_dir": "asc",
        }
    )
    assert res["total_matches"] == 1
    assert res["products"][0]["slug"] == "cib-loan"
    assert res["products"][0]["rate_type"] == "declining balance"

    comp = idx.compare(["cib-loan", "misr-doctors-loan"])
    assert len(comp["products"]) == 2
    assert comp["comparison"]["loan_interest_rate"]["cib-loan"] == "19%"


def test_knowledge_index_deduplicates_and_matches_arabic_stems():
    kb = KnowledgeIndex(SAMPLE_DOCS)
    res = kb.search("يعني ايه فائدة ثابتة")
    assert len(res["results"]) == 1
    assert "الفائدة الثابتة" in res["results"][0]["title"]


@respx.mock
def test_chat_endpoint_tool_calling_pii_and_auth():
    settings = Settings(
        internal_token="secret-123",
        backend_api_url="http://laravel.test/api/v1",
        llm_base_url="http://freellmapi.test:3001/v1",
        llm_api_key="freellmapi-test-key",
        llm_model="auto:bankihub-chat",
        llm_reasoning_effort="low",
    )

    respx.get("http://laravel.test/api/v1/internal/ai/catalog").mock(
        return_value=httpx.Response(
            200,
            json={
                "code": 200,
                "status": "success",
                "data": {
                    "tenant": "eg",
                    "rate_attributes": {"personal-loans": "loan_interest_rate"},
                    "products": SAMPLE_PRODUCTS,
                },
            },
        )
    )
    respx.get("http://laravel.test/api/v1/internal/ai/knowledge").mock(
        return_value=httpx.Response(
            200,
            json={"code": 200, "status": "success", "data": {"tenant": "eg", "locale": "ar", "documents": SAMPLE_DOCS}},
        )
    )

    llm_route = respx.post("http://freellmapi.test:3001/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                headers={"X-Routed-Via": "groq/openai/gpt-oss-120b"},
                json={
                    "id": "r1",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_products",
                                            "arguments": json.dumps(
                                                {
                                                    "category_slug": "personal-loans",
                                                    "filters": ["title not_contains أطباء"],
                                                    "sort_by": "rate",
                                                    "sort_dir": "asc",
                                                    "limit": 2,
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            ),
            httpx.Response(
                200,
                headers={"X-Routed-Via": "groq/openai/gpt-oss-120b"},
                json={
                    "id": "r2",
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "أفضل قرض شخصي لموظفي القطاع الخاص هو قرض شخصي CIB بفائدة 19% متناقص.\nSLUGS: cib-loan",
                            },
                        }
                    ],
                },
            ),
        ]
    )

    app.dependency_overrides[get_settings] = lambda: settings
    try:
        with TestClient(app) as client:
            app.state.backend = BackendDataClient(settings)
            app.state.llm = LlmClient(settings)
            app.state.agent = AgentLoopService(settings, app.state.llm)

            # Reject missing token
            unauth = client.post("/v1/chat", json={"message": "أرخص قرض"})
            assert unauth.status_code == 401

            # Authorized call with PII in message
            resp = client.post(
                "/v1/chat",
                headers={"X-Internal-Token": "secret-123", "X-Tenant": "eg", "Accept-Language": "ar"},
                json={"message": "رقمي 01099887766 عايز أرخص قرض شخصي لموظف قطاع خاص"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["response_mode"] == "agent_answer"
            assert body["grounded"] is True
            assert "19%" in body["reply"]
            assert body["products"][0]["slug"] == "cib-loan"

            assert llm_route.call_count == 2
            for call in llm_route.calls:
                sent = json.loads(call.request.content)
                assert sent["model"] == "auto:bankihub-chat"
                assert sent["reasoning_effort"] == "low"
                assert "01099887766" not in json.dumps(sent, ensure_ascii=False)
    finally:
        app.dependency_overrides.clear()
