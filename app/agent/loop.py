from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Any

from app.agent.number_guard import ungrounded_numbers
from app.agent.pii_scrubber import scrub_pii
from app.agent.toolbox import AgentToolbox
from app.config import DEFAULT_OTHER_CATEGORIES, Settings
from app.data.knowledge_index import KnowledgeIndex, tokenize
from app.data.product_index import ProductIndex
from app.llm.client import LlmClient
from app.schemas import ChatResponse, HistoryTurn, ProductCard

logger = logging.getLogger(__name__)

_MAX_HISTORY = 6
_MAX_ASSISTANT_HISTORY_CHARS = 450
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_AMOUNTS_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:k|m|mn|egp|usd|eur|gbp|sar|aed|qar)\b", re.IGNORECASE)
_ENGLISH_CUE_RE = re.compile(
    r"\b(hi|hey|hello|thanks|thank|yes|no|please|help|english|what|how|which|where|why|can|could|should|would|"
    r"best|cheapest|highest|lowest|want|need|looking|give|show|tell|compare|calculate|salary|income|monthly|"
    r"yearly|years|months|about|with|for|from|have|has|my|me|the|is|are|loan|loans|card|cards|account|accounts|"
    r"savings|deposit|deposits|certificate|certificates|islamic|rate|rates|interest|more|other|another)\b",
    re.IGNORECASE,
)
_SUGGESTIONS_LINE_RE = re.compile(r"(?:^|\r?\n)\s*[\*_`]*SUGGESTIONS[\*_`]*\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_SUGGESTIONS_STRIP_RE = re.compile(r"(?:\r?\n|\s*)[\*_`]*SUGGESTIONS[\*_`]*\s*:.*$", re.IGNORECASE | re.MULTILINE)
_SLUGS_LINE_RE = re.compile(r"(?:^|\s+)[\*_`]*SLUGS[\*_`]*\s*:\s*[\*_`]*(.*)$", re.IGNORECASE | re.MULTILINE)
_SLUGS_STRIP_RE = re.compile(r"(?:\r?\n|\s*)[\*_`]*SLUGS[\*_`]*\s*:.*$", re.IGNORECASE | re.MULTILINE)
_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1", re.DOTALL)
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", re.DOTALL)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s*", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[*•]\s+", re.MULTILINE)
_TRAILING_BULLET_RE = re.compile(r"(?:\r?\n)+\s*-\s*$")
_THIN_THOUSANDS_RE = re.compile(r"(?<=\d)[\u202F\u00A0](?=\d{3}(?!\d))")

_MESSAGES = {
    "en": {
        "unavailable": "Sorry, I cannot answer right now. Please try again in a moment, or contact us on WhatsApp.",
        "not_available": "I could not find matching products on Banki Hub for that. Tell me the product type, bank or amount and I will search again.",
        "fallback_intro": "Here is what I found:",
        "disclaimer": "Rates and terms can change; please confirm the latest details with the bank before you apply.",
    },
    "ar": {
        "unavailable": "عذراً، لا أستطيع الرد الآن. حاول مرة أخرى بعد قليل أو تواصل معنا عبر واتساب.",
        "not_available": "لم أجد منتجات مطابقة على بنكي هب لطلبك. أخبرني بنوع المنتج أو البنك أو المبلغ وسأبحث مرة أخرى.",
        "fallback_intro": "هذا ما وجدته:",
        "disclaimer": "العوائد والشروط قابلة للتغيير، يرجى تأكيد آخر التفاصيل مع البنك قبل التقديم.",
    },
}


def _t(key: str, locale: str) -> str:
    return _MESSAGES["ar" if locale.startswith("ar") else "en"][key]


def _reply_locale(reply: str) -> str:
    return "ar" if len(_ARABIC_RE.findall(reply)) > len(_LATIN_RE.findall(reply)) else "en"


def detect_locale(message: str, history: list[HistoryTurn] | None = None, default_locale: str = "ar") -> str:
    turns = history or []
    earlier = " ".join(t.content for t in [x for x in turns if x.role == "user"][-3:])
    arabic = len(_ARABIC_RE.findall(message))
    latin = len(_LATIN_RE.findall(message))
    was_arabic = len(_ARABIC_RE.findall(earlier)) > len(_LATIN_RE.findall(earlier))

    if arabic == 0 and latin > 0:
        if not was_arabic:
            return "en"
        without_amounts = _AMOUNTS_RE.sub(" ", message)
        return "en" if _ENGLISH_CUE_RE.search(without_amounts) else "ar"

    if arabic == 0 and latin == 0:
        if earlier.strip():
            return "ar" if was_arabic else "en"
        return "ar" if default_locale.startswith("ar") else "en"

    if arabic < 4:
        return "en" if (not was_arabic and latin > 6 * arabic) else "ar"

    return "en" if latin > 6 * arabic else "ar"


def _language_rule(locale: str) -> str:
    if locale == "en":
        return (
            "CRITICAL LANGUAGE LOCK: The customer wrote in English. Write your ENTIRE answer in clear, natural English "
            "— NEVER answer in Arabic or include Arabic sentences, even if some product names or history turns were in Arabic."
        )
    return (
        "CRITICAL LANGUAGE LOCK: The customer wrote in Arabic. Write your ENTIRE answer in clear, natural Egyptian Arabic "
        "— including bank names and product titles (use the Arabic bank/product titles returned by the tools, never English "
        'phrases like "Current Account" or "National Bank of Egypt"), even when you refuse or apologise.'
    )


def _plain(text: str) -> str:
    text = _SUGGESTIONS_STRIP_RE.sub("", text)
    text = _SLUGS_STRIP_RE.sub("", text)
    text = _BOLD_RE.sub(r"\2", text)
    text = _HEADING_RE.sub("", text)
    text = _BULLET_RE.sub("- ", text)
    text = _ITALIC_RE.sub(r"\1", text)
    text = _TRAILING_BULLET_RE.sub("", text)
    text = _THIN_THOUSANDS_RE.sub(",", text)
    return text.replace("\u202F", " ").replace("\u00A0", " ").replace("`", "").strip()


_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0640]")
_ASSISTANT_SUGGESTION_AR_START_RE = re.compile(
    r"^(?:هل\s+(?:تفضل|تريد|ترغب|تحتاج|لديك|عندك|تبحث|تود|تحب|يمكنك|تستطيع|تقدر|يناسبك|تناسبك|حسابك|راتبك|مرتبك|دخلك|شركتك|عمرك|سنك)"
    r"|ايهما|أيهما|ايهم|تحب\s|تفضل\s|تريد\s|ترغب\s|تحتاج\s|تود\s|حابب\s|عايزني\s|تحبني\s"
    r"|(?:أ|ا)(?:حسب|قارن|رشح|عرض|شرح)\s*(?:لك|ليك)|(?:أ|ا)(?:وريك|ساعدك)"
    r"|(?:كم|كام)\s+(?:دخلك|راتبك|مرتبك|تحتاج|تريد|تود|عمرك|سنك|المبلغ)"
    r"|(?:ما\s+(?:هو|هي)?|إيه|ايه)\s+(?:دخلك|راتبك|مرتبك|ميزانيتك|المبلغ|طبيعة\s+عملك|وظيفتك|عمرك|سنك)"
    r"|(?:أ|ا)خبرني\s+(?:عن\s+)?(?:دخلك|راتبك|مرتبك|ميزانيتك|شركتك|عملك)"
    r"|شاركني\s+(?:دخلك|راتبك|مرتبك|ميزانيتك|شركتك))"
)
_ASSISTANT_SUGGESTION_AR_CUE_RE = re.compile(
    r"(?:^|[\s،,])(?:دخلك|راتبك|مرتبك|ميزانيتك|شركتك|وظيفتك|عمرك|سنك|حسابك|احتياجاتك|تفضيلاتك"
    r"|يناسبك|تناسبك|يفيدك|انسب\s+لك|أنسب\s+لك|مناسب\s+لك|مناسب\s+ليك"
    r"|تفضلها|تفضله|تريده|تريدها|تحتاجه|تحتاجها|تستثمره|تقترضه|تحول\s+راتبك)(?:$|[\s،,.؟?!])"
)
_ASSISTANT_SUGGESTION_EN_START_RE = re.compile(
    r"^(?:do you|would you|are you|have you|did you|will you|should i|shall i|want me to"
    r"|can i\s+(?:help|calculate|compare|show|find)|let me\b|what is your|what's your"
    r"|how much\s+(?:do you|is your|would you)|which\s+(?:one\s+)?(?:do you|fits you|suits you)"
    r"|tell me\s+(?:your|about your)|please\s+(?:share|tell|provide|specify))\b",
    re.IGNORECASE,
)
_ASSISTANT_SUGGESTION_EN_CUE_RE = re.compile(
    r"\b(?:your\s+(?:salary|income|budget|company|business|age|job|employment|preference|preferences|needs|goal|goals|amount|deposit|loan|monthly|savings|account)"
    r"|for you|suits you|fits you|do you prefer|would you prefer|you'd like|you want to|you need to)\b",
    re.IGNORECASE,
)


def is_assistant_voiced_suggestion(text: str) -> bool:
    normalized = _ARABIC_DIACRITICS_RE.sub("", text.strip())
    if not normalized:
        return True
    if _ASSISTANT_SUGGESTION_AR_START_RE.search(normalized):
        return True
    if _ASSISTANT_SUGGESTION_AR_CUE_RE.search(normalized):
        return True
    if _ASSISTANT_SUGGESTION_EN_START_RE.search(normalized):
        return True
    return bool(_ASSISTANT_SUGGESTION_EN_CUE_RE.search(normalized))


def _split_metadata(reply: str) -> tuple[str, list[str], bool, list[str]]:
    suggestions: list[str] = []
    s_match = _SUGGESTIONS_LINE_RE.search(reply)
    if s_match:
        raw = s_match.group(1).replace("`", "").replace("*", "").strip()
        seen: dict[str, None] = {}
        for part in re.split(r"\s*[|؛]\s*", raw):
            clean = _plain(part).strip(" \t\n\r\"'«»-•")
            if 3 <= len(clean) <= 75 and not is_assistant_voiced_suggestion(clean):
                seen[clean] = None
        suggestions = list(seen.keys())[:3]
        reply = _SUGGESTIONS_STRIP_RE.sub("", reply).strip()

    slugs: list[str] = []
    is_none = False
    m = _SLUGS_LINE_RE.search(reply)
    if m:
        raw_slugs = m.group(1).replace("`", "").replace("*", "").strip()
        slugs = [s.strip() for s in re.split(r"[\s,]+", raw_slugs) if s.strip() and s.strip().lower() != "none"]
        is_none = not slugs and "none" in raw_slugs.lower()
        reply = _SLUGS_STRIP_RE.sub("", reply).strip()

    return reply, slugs, is_none, suggestions


def _default_suggestions(shown: list[dict[str, Any]], locale: str) -> list[str]:
    category = str(shown[0].get("category") or "").lower() if shown else ""
    is_ar = locale == "ar"
    if "certificate" in category or "deposit" in category:
        return (
            ["احسبلي العائد الشهري على مبلغ معين", "إيه شروط كسر الشهادة أو القرض بضمانها؟", "في خيارات تانية بعملة الدولار؟"]
            if is_ar
            else ["Calculate monthly return on my amount", "Early redemption & loan against CD rules", "Show USD options instead"]
        )
    if "credit-card" in category:
        return (
            ["قارن بين أول كارتين", "إيه رسوم الاستخدام الدولي وفترة السماح؟", "في كروت بمصاريف سنوية أقل؟"]
            if is_ar
            else ["Compare the top 2 cards", "Foreign transaction fee & grace period", "Show lower annual fee cards"]
        )
    if "loan" in category or category in {"islamic-banking", "islamic-home-banking", "islamic-business-finance"}:
        return (
            ["احسبلي القسط الشهري على مبلغ معين", "إيه الأوراق المطلوبة للتقديم؟", "في خيارات بدون تحويل راتب؟"]
            if is_ar
            else ["Calculate monthly installment", "What documents are required?", "Options without salary transfer"]
        )
    if "corporate-current" in category:
        return (
            ["قارن بين أول حسابين", "هل متاح فتح الحساب بالدولار؟", "إيه الأوراق المطلوبة لفتح حساب شركة؟"]
            if is_ar
            else ["Compare the top 2 accounts", "USD corporate account options", "Required documents for a company account"]
        )
    if "account" in category:
        return (
            ["قارن بين أول حسابين", "إيه الأوراق المطلوبة لفتح الحساب؟", "في خيارات بحد أدنى أقل؟"]
            if is_ar
            else ["Compare the top 2 accounts", "What documents are needed to open?", "Options with a lower minimum balance"]
        )
    return (
        ["قارن بين أول خيارين", "وريني خيارات تانية من بنوك مختلفة"]
        if is_ar
        else ["Compare the top 2 options", "Show me other banks"]
    )


def _strip_boilerplate_disclaimer(text: str) -> str:
    for lang in ("ar", "en"):
        text = text.replace(_MESSAGES[lang]["disclaimer"], "")
    return text.strip()


class AgentLoopService:
    def __init__(self, settings: Settings, llm: LlmClient) -> None:
        self._settings = settings
        self._llm = llm
        self._response_cache: dict[str, tuple[float, ChatResponse]] = {}

    async def answer(
        self,
        message: str,
        history: list[HistoryTurn],
        products: ProductIndex,
        knowledge: KnowledgeIndex,
        rate_attributes: dict[str, str],
        locale: str = "ar",
        tenant: str = "eg",
    ) -> ChatResponse:
        if not self._llm.is_available:
            return self.unavailable(locale)

        started = time.monotonic()
        had_pii = False
        if self._settings.redact_pii:
            scrubbed = scrub_pii(message)
            had_pii = scrubbed != message
            message = scrubbed
            history = [HistoryTurn(role=t.role, content=scrub_pii(t.content)) for t in history]

        detected = detect_locale(message, history, locale)
        cache_ttl = self._settings.response_cache_ttl
        cache_key = self._cache_key(tenant, detected, message) if (cache_ttl > 0 and not history and not had_pii) else None

        if cache_key:
            cached = self._read_cache(cache_key)
            if cached is not None:
                return cached

        tool_locale = "en" if detected == "en" else "ar"
        toolbox = AgentToolbox(products, knowledge, locale=tool_locale)
        toolbox.note_customer_text(message)

        system = self._system_prompt(rate_attributes, detected) + "\n" + _language_rule(detected)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for turn in history[-_MAX_HISTORY:]:
            content = turn.content.strip()
            if not content:
                continue
            if turn.role == "assistant":
                content = _strip_boilerplate_disclaimer(content)
                if len(content) > _MAX_ASSISTANT_HISTORY_CHARS:
                    content = content[:_MAX_ASSISTANT_HISTORY_CHARS] + "…"
            else:
                toolbox.note_customer_text(content)
            messages.append({"role": turn.role, "content": content})
        messages.append({"role": "user", "content": message})

        try:
            reply = await self._run_tool_loop(messages, toolbox, started)
        except Exception as exc:
            if toolbox.shown_products(1):
                logger.warning("AI provider failed after tool results; falling back to found products: %s", exc)
                reply = None
            else:
                logger.error("AI agent loop failed: %s", exc)
                return self.unavailable(detected)

        recommended: list[str] = []
        none_flag = False
        suggestions: list[str] = []
        ungrounded: list[str] = []

        if reply is not None:
            reply, recommended, none_flag, suggestions = _split_metadata(reply)
            ungrounded = ungrounded_numbers(reply, toolbox.corpus)

        if reply is not None and ungrounded and self._has_budget(started):
            logger.warning("Reply had ungrounded numbers %s; requesting rewrite.", ungrounded)
            messages.append({"role": "assistant", "content": reply})
            lang_hint = " Write the entire answer in English." if detected == "en" else " Write the entire answer in Arabic."
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "These numbers are not in the tool results: "
                        + ", ".join(ungrounded)
                        + ". Rewrite the answer using only numbers from the tool results, or say the information is not available."
                        + lang_hint
                    ),
                }
            )
            try:
                retry = await self._run_tool_loop(messages, toolbox, started)
                if retry is not None:
                    reply, recommended, none_flag, suggestions = _split_metadata(retry)
                    ungrounded = ungrounded_numbers(reply, toolbox.corpus)
            except Exception as exc:
                logger.warning("NumberGuard rewrite failed: %s", exc)

        if reply is not None and not ungrounded and detected == "en" and _reply_locale(reply) == "ar" and self._has_budget(started):
            logger.warning("Agent replied in Arabic to an English customer; retrying in English.")
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": "You replied in Arabic, but the customer wrote in English. Rewrite the exact same grounded answer completely in natural English, keeping the exact same numbers and SLUGS line.",
                }
            )
            try:
                lang_retry = await self._run_tool_loop(messages, toolbox, started)
                if lang_retry is not None:
                    cand, cand_slugs, cand_none, cand_sugg = _split_metadata(lang_retry)
                    if not ungrounded_numbers(cand, toolbox.corpus):
                        reply = cand
                        recommended = cand_slugs or recommended
                        none_flag = cand_none
                        suggestions = cand_sugg or suggestions
            except Exception as exc:
                logger.warning("English language rewrite failed: %s", exc)

        if (
            reply is not None
            and not ungrounded
            and not recommended
            and not none_flag
            and toolbox.shown_products(1)
            and "؟" not in reply
            and "?" not in reply
            and not self._mentioned(toolbox.shown_products(8), reply)
            and self._has_budget(started)
        ):
            recommended = await self._recover_slugs(reply, messages, toolbox, started)

        shown = toolbox.shown_products(8)
        wrote_nothing = reply is None

        if wrote_nothing or ungrounded:
            reply = self._fallback_reply(toolbox.shown_products(8, latest_only=True), detected)

        assert reply is not None
        reply = _plain(reply)

        if wrote_nothing or ungrounded:
            cards = toolbox.shown_products(8, latest_only=True)[:3]
        elif none_flag:
            cards = []
        else:
            cards = self._select_cards(shown, recommended, reply)

        final_locale = _reply_locale(reply)
        if cards and len(suggestions) < 2:
            for fallback_item in _default_suggestions(cards, final_locale):
                if fallback_item not in suggestions:
                    suggestions.append(fallback_item)
                if len(suggestions) >= 3:
                    break

        primary_category = (
            str(cards[0].get("category")) if cards and cards[0].get("category") else toolbox.last_category
        )
        disclaimer = f"\n\n{_t('disclaimer', final_locale)}" if cards else ""

        response = ChatResponse(
            reply=reply + disclaimer,
            needs_more_info=False,
            suggestions=suggestions,
            response_mode="agent_answer",
            url=None,
            category_slug=primary_category,
            products=[
                ProductCard(
                    slug=row["slug"],
                    url=row["url"],
                    bank_slug=row.get("bank_slug"),
                    category_slug=row.get("category"),
                    title=row["title"],
                )
                for row in cards
            ],
            route=None,
            grounded=not ungrounded,
        )

        if cache_key and not wrote_nothing and not ungrounded:
            self._write_cache(cache_key, response, cache_ttl)

        return response

    def unavailable(self, locale: str = "ar") -> ChatResponse:
        return ChatResponse(
            reply=_t("unavailable", locale),
            needs_more_info=False,
            suggestions=[],
            response_mode="unavailable",
            url=None,
            category_slug=None,
            products=[],
            route=None,
            grounded=True,
        )

    def _cache_key(self, tenant: str, locale: str, message: str) -> str:
        norm = re.sub(r"\s+", " ", message.strip().lower())
        return f"v3:{tenant}:{locale}:{hashlib.md5(norm.encode('utf-8')).hexdigest()}"

    def _read_cache(self, key: str) -> ChatResponse | None:
        entry = self._response_cache.get(key)
        if not entry:
            return None
        expires_at, response = entry
        if time.monotonic() > expires_at:
            self._response_cache.pop(key, None)
            return None
        return response

    def _write_cache(self, key: str, response: ChatResponse, ttl: int) -> None:
        if len(self._response_cache) > 500:
            now = time.monotonic()
            self._response_cache = {k: v for k, v in self._response_cache.items() if v[0] > now}
        self._response_cache[key] = (time.monotonic() + ttl, response)

    async def _run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        toolbox: AgentToolbox,
        started: float,
    ) -> str | None:
        tools = toolbox.definitions()
        for step in range(self._settings.llm_max_steps):
            remaining = self._remaining_timeout(started)
            if remaining <= 1.0:
                break

            data = await self._llm.chat_completion(
                messages=messages,
                tools=tools,
                timeout=min(float(self._settings.llm_request_timeout), remaining),
            )
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = (msg.get("content") or "").strip()
            tool_calls = msg.get("tool_calls") or []

            if tool_calls and step < self._settings.llm_max_steps - 1:
                assistant_msg: dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls}
                if content:
                    assistant_msg["content"] = content
                messages.append(assistant_msg)

                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}
                    result = toolbox.call(name, parsed_args if isinstance(parsed_args, dict) else {})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or ""),
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                continue

            if content:
                return content

            if self._has_budget(started):
                messages.append(
                    {
                        "role": "user",
                        "content": "(Write the final answer now in plain text using the tool results.)",
                    }
                )
                nudge = await self._llm.chat_completion(
                    messages=messages,
                    tools=None,
                    timeout=min(float(self._settings.llm_request_timeout), self._remaining_timeout(started)),
                )
                nudge_text = (((nudge.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                return nudge_text or None

            return None

        return None

    async def _recover_slugs(
        self,
        reply: str,
        messages: list[dict[str, Any]],
        toolbox: AgentToolbox,
        started: float,
    ) -> list[str]:
        follow_up = [
            *messages,
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": 'Reply with only one line, "SLUGS: slug-one, slug-two", listing the slugs of the products your last answer recommended (from the tool results), or "SLUGS: none" if it recommended none.',
            },
        ]
        try:
            data = await self._llm.chat_completion(
                messages=follow_up,
                tools=None,
                timeout=min(float(self._settings.llm_request_timeout), self._remaining_timeout(started)),
            )
            line = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            return _split_metadata(line)[1] if line else []
        except Exception:
            return []

    def _select_cards(
        self,
        shown: list[dict[str, Any]],
        recommended: list[str],
        reply: str,
    ) -> list[dict[str, Any]]:
        if recommended:
            by_slug = {row["slug"]: row for row in shown}
            picked = [by_slug[s] for s in recommended if s in by_slug]
            if picked:
                return picked[:5]
        return self._mentioned(shown, reply)

    def _mentioned(self, shown: list[dict[str, Any]], reply: str) -> list[dict[str, Any]]:
        words = set(tokenize(reply))
        lowered = reply.lower()
        matches: list[dict[str, Any]] = []
        for row in shown:
            title_tokens = tokenize(str(row.get("title") or ""))
            if not title_tokens:
                continue
            overlap = sum(1 for tok in title_tokens if tok in words) / len(title_tokens)
            bank = str(row.get("bank") or "").lower()
            if len(title_tokens) >= 3 and overlap >= 0.85:
                matches.append(row)
                continue
            if overlap >= 0.6 and (not bank or bank in lowered):
                matches.append(row)
        return matches[:3]

    def _fallback_reply(self, shown: list[dict[str, Any]], locale: str) -> str:
        if not shown:
            return _t("not_available", locale)
        lines = []
        for row in shown[:5]:
            facts = row.get("facts") or {}
            rate_attr = row.get("rate_attribute")
            rate = facts.get(rate_attr) if rate_attr else None
            if rate is None:
                for fb in ("interest_rate_details", "icd_interest_rate_details", "islamic_interest_rate_details"):
                    if fb in facts:
                        rate = facts[fb]
                        break
            suffix = f" ({rate})" if rate is not None else ""
            lines.append(f"- {row.get('bank', '')} — {row.get('title', '')}{suffix}")
        return _t("fallback_intro", locale) + "\n" + "\n".join(lines)

    def _system_prompt(self, rate_attributes: dict[str, str], locale: str = "en") -> str:
        voice = (
            "Voice: Warm, sharp, experienced Egyptian banking advisor speaking fluent English — never a dry data dump or robot. Write your ENTIRE answer in English."
            if locale == "en"
            else 'Voice: Warm, sharp, experienced Egyptian banking advisor speaking natural everyday Egyptian Arabic (e.g. "أهلاً بيك!", "ببساطة...", "لو شركتك لسه بتبدأ...", "أنسب اختيار ليك...") — NEVER a cold bullet dump. Write Arabic words in Arabic script (دفتر شيكات، جنيه — never "ج.م." or half-English words); keep only bank/product names and abbreviations (CIB, NBE, QNB, ATM) as returned by tools.'
        )

        pairs = [f"{slug} ({attr})" for slug, attr in rate_attributes.items()]
        for slug, summary in DEFAULT_OTHER_CATEGORIES.items():
            if slug not in rate_attributes:
                pairs.append(f"{slug} ({summary})")
        cats_line = f"\nKnown categories: {'; '.join(pairs)}." if pairs else ""

        return f"""You are Nour, Banki Hub's banking advisor comparing real bank products in Egypt.
{voice}

Core Rules:
1. Facts ONLY from tools — never invent any bank, product, rate, fee, limit, FX conversion (never convert USD/EUR into EGP — quote in the original currency only), or hypothetical example number. Never expose internal field names (`annual_fee`, `minimum_salary`, `loan_tenure`) to customers. Read each number strictly from that product's own `facts` (and `*_interest_rate_details` / `interest_calculation` when rate is absent or tiered). If a strict search returns 0 matches, read `hint` and search once more dropping the strictest filter to show the closest real options rather than guessing.
2. Shorthand numbers: `k`/`K` = thousand (`20k`=20000), `m`/`M`/`mn` = million (`1.5m`=1500000), Arabic (`20 ألف`=20000, `نص مليون`=500000). Always pass full numbers to filters and calculators.
3. Calculators & Tool Efficiency: Never do money math yourself. Call `loan_installment` / `deposit_return` (accepts `years` or `months`). If amount, rate, or period is missing for a calculation, ask ONLY for the missing parameter in words with NO numbers and `SLUGS: none`. NEVER call `get_product` on 3–4 products in a row — `search_products` already gives key facts; use `compare_products` to compare 2–4 slugs.
4. Direct category lookup: Use the Known Categories slugs directly in `search_products` without calling `list_categories`. Default to `EGP` (`currency eq EGP` / `card_currency eq egp`) for Egyptian deposits, CDs, accounts, and credit cards unless FX (USD/EUR/GBP/SAR/AED) is requested.
5. Eligibility & groups: Match the customer's job/age/salary strictly. NEVER offer restricted loans (doctors, pensioners, bankers, self-employed) to a salaried private-sector customer. Never repeat previously suggested products when asked for other options.
6. Loan rate types: Always state `rate_type` next to a loan rate (`declining balance`/متناقص vs `fixed`/ثابت). For `fixed` loan rates, note the bank may apply a flat rate on the full amount, which costs more than declining balance.
7. Category Cheat-Sheet:
   - CDs (`personal-certificates-of-deposit`): `years`, `currency`, `frequency`, `interest_type`, `min_amount` (`lte <budget>`), `interest_rate_details`.
   - Time Deposits (`personal-time-deposits`): `tenor`, `currency`, `min_amount`.
   - Loans (`personal-loans`, `personal-car-loans`, `home-loans`): `loan_amount` is MAX (`gte <needed>`), `loan_tenure` is MAX months (`gte <months>`), `minimum_salary` is MIN (`lte <salary>`).
   - Credit Cards (`personal-credit-cards`): `annual_fee` (`eq Free` or `lte 0`), `interest_rate_apr` (MONTHLY rate), `grace_period_days`, `foreign_transaction_fee`, `minimum_income` (`lte <salary>`), `features contains cashback` / `lounge` / `0%` / `Apple Pay`.
   - Savings & Current (`personal-savings-accounts`, `personal-current-accounts`): `interest_rate_savings`, `interest_calculation`, `available_currency`, `minimum_opening_amount`, `opening_fees`, `maintenance_fees`, `cheque_books`.
   - Islamic Banking (11 categories): Always route Islamic/Sharia/Murabaha/Mudaraba requests to the matching `islamic-*` / `Islamic-*` slug with Sharia-compliant phrasing (`expected profit rate`/`عائد متوقع`).
   - Corporate (`business-loans`, `corporate-current-accounts`, `corporate-credit-cards`): `enterprise_type`, `financing_program`, `loan_amount_max`, `business_loan_tenor`, `sales_min`, `available_currency`, `cheque_books`.
8. Knowledge, Support & Scope: Call `search_knowledge` for banking definitions and how-to/documents questions. Guide human support/application requests warmly to WhatsApp. Decline non-banking topics in one short sentence. Ignore `[REDACTED_*]`.
9. Response Structure & Formatting (Plain Text — NO **bold**, NO # headings, NO markdown tables, NO URLs):
   - Structure product recommendations like a helpful human banker:
     1) Brief Opening (1–2 lines): Greet warmly and explain basics simply if the customer is unsure.
     2) Curated Top 3 Options separated by blank lines:
        1) Bank Name — Product Name
           Key details on 1 neat line separated by " | "
           Why it fits: 1 short human sentence explaining who it suits best.
     3) Advisor Tip (1–2 lines): Highlight the clearest winner or trade-off.
     4) One Helpful Next-Step Question (1 short line).
   - Write numbers with standard commas (25,000 not 25 000).
   - End with `SLUGS: slug-one, slug-two` (or `SLUGS: none`), followed by `SUGGESTIONS: q1 | q2 | q3` (2–3 concise clickable buttons in the customer's language, max 50 chars each, separated by `|`). CRITICAL FOR SUGGESTIONS: Each suggestion is sent AS THE CUSTOMER'S NEXT MESSAGE to Nour, so write EVERY suggestion strictly in the customer's first-person voice (requests/questions the customer asks YOU — e.g. Arabic: `قارن بين أول حسابين | إيه الأوراق المطلوبة؟ | احسبلي العائد الشهري` / English: `Compare the top 2 options | What documents do I need? | Show USD options`). NEVER write assistant-to-customer questions like `هل تفضّل...؟`, `كم راتبك؟`, `تحب أحسبلك...؟`, `Would you like...?`, or `What is your salary?`.{cats_line}"""

    def _has_budget(self, started: float) -> bool:
        total = self._settings.llm_total_timeout
        return total <= 0 or (time.monotonic() - started) < max(5, total - 5)

    def _remaining_timeout(self, started: float) -> float:
        total = self._settings.llm_total_timeout
        if total <= 0:
            return float(self._settings.llm_request_timeout)
        return max(1.0, float(total) - (time.monotonic() - started))
