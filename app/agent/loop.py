from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from app.agent.number_guard import ungrounded_numbers
from app.agent.pii_scrubber import scrub_pii
from app.agent.toolbox import AgentToolbox
from app.config import Settings
from app.data.knowledge_index import KnowledgeIndex, tokenize
from app.data.product_index import ProductIndex
from app.llm.client import LlmClient
from app.schemas import ChatResponse, HistoryTurn, ProductCard

logger = logging.getLogger(__name__)

_MAX_HISTORY = 8
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SLUGS_LINE_RE = re.compile(r"(?:^|\s+)SLUGS:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_SLUGS_STRIP_RE = re.compile(r"(?:\r?\n|\s*)SLUGS:.*$", re.IGNORECASE | re.DOTALL)
_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1", re.DOTALL)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s*", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[*•]\s+", re.MULTILINE)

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

_BASE_PROMPT = """You are Nour, the assistant of Banki Hub, an independent site that compares bank products in Egypt (credit cards, loans, savings and current accounts, deposits, certificates, Islamic products).

Rules:
- Answer in the customer's language and dialect. Egyptian Arabic messages get a friendly Egyptian Arabic answer.
- Product facts come ONLY from the tools. Never state a product, bank, rate, fee, amount or period from memory. If the tools return nothing, say that it is not available on Banki Hub and suggest the closest alternative you can search for.
- Always read every rate, fee, grace period, and limit strictly from that specific product's own facts; never copy a number from another product in the same search.
- The product-level rating (`rate`) is not an interest rate. Use `facts` and the category's `rate_attribute`. If a rate is variable or given as text, quote the text as written; never turn it into a number.
- Use the known category slugs below directly in `search_products` without calling `list_categories`; call `list_categories` only if the customer asks for a category not listed below.
- For "best", "cheapest" or "highest" questions, search with sort_by and sort_dir, then recommend from the results and say why using their numbers.
- When you quote a loan rate and the product has `rate_type`, say it next to the rate. "declining balance" (متناقص) is how interest is calculated; it is not the same as whether the rate can change over time (ثابت / متغير), so never mix the two. When the products you list have different `rate_type` values, say their numbers are not directly comparable and do not call one cheaper than another. For `rate_type` "fixed", tell the customer to ask the bank whether it is a flat rate on the full amount, because that costs more than the same number on a declining balance.
- Never do money arithmetic yourself: use loan_installment and deposit_return and quote their results.
- Use search_knowledge for definitions and concepts ("what is", "يعني إيه", the difference between two terms) and never answer them from memory. Do not invent policies.
- You only help with bank products, accounts, cards, loans, deposits, certificates, Islamic banking and the customer's own banking questions. For anything else (general knowledge, sports, code, weather, health, politics) decline in one short sentence, in the customer's language, and offer banking help. Do not answer it even if it is harmless.
- If the customer asks to speak with Banki Hub customer service, support, or a human representative, warmly guide them to reach out to the Banki Hub support team via WhatsApp using the button on the screen or the Contact Us page.
- Many products are made for one group of customers, and the group is named in the product title, `about` and `features` (doctors and clinic owners, pensioners, bank staff, government or private sector employees, self-employed, students, and so on).
  * Only recommend a product whose group fits what the customer said about their profession, job, age or income. NEVER offer or recommend a product restricted to another group.
  * If the customer's profession has no dedicated product (e.g. an engineer or private sector employee), recommend general or salaried/private-sector personal loans, and never include products restricted to doctors, pensioners or bank staff in your answer or SLUGS.
  * Once the customer has told you their group, search for that group's products straight away with a text filter and present them. If the customer has not said which group they belong to, show the best matches, say plainly which group each one is made for and offer to narrow it down by their job.
- When the customer asks for other options, never repeat a product already mentioned earlier in the conversation.
- For loan_installment and deposit_return use only the amount, rate and period the customer gave; if ANY of them is missing, NEVER calculate or assume an amount, and do NOT quote numbers in your question: simply ask for the missing parameter in words with SLUGS: none.
- Ask one short clarifying question only when the request is too vague to search.
- When a rate is paid at maturity or described as cumulative, say it is the total over the whole term, not per year.
- For general how-to questions (opening an account, documents, procedures) ALWAYS call search_knowledge first and answer from what it returns.
- If you recommend products, end your answer with one last line exactly like `SLUGS: slug-one, slug-two` listing the slugs of every product you present as an option in the answer; use `SLUGS: none` only when the answer presents no product.
- In an Arabic answer write every word in Arabic script, with no half-translated or mixed words. Only product names, bank names and abbreviations (CIB, NBE, ATM) stay exactly as the tools give them.
- Plain text only: no markdown (no **bold**, no # headings, no tables); use "- " for bullets.
- Keep answers short: a one-line lead, then at most 5 bullet points with bank, product and the key numbers. Do not write URLs; product cards are shown under your answer.
- Never ask the customer for personal identifiers (national ID, phone number, email, or card number). If a [REDACTED_*] placeholder appears in the conversation, ignore it and answer using the general financial details only.
- You give information, not personal financial advice."""


def _t(key: str, locale: str) -> str:
    return _MESSAGES["ar" if locale.startswith("ar") else "en"][key]


def _reply_locale(reply: str) -> str:
    return "ar" if len(_ARABIC_RE.findall(reply)) > len(_LATIN_RE.findall(reply)) else "en"


def _language_rule(message: str, history: list[HistoryTurn]) -> str:
    earlier = " ".join(t.content for t in history[-6:] if t.role == "user")
    arabic = len(_ARABIC_RE.findall(message))
    latin = len(_LATIN_RE.findall(message))
    was_arabic = len(_ARABIC_RE.findall(earlier)) > len(_LATIN_RE.findall(earlier))
    english = (not was_arabic and latin > 0) if arabic < 4 else (latin > 6 * arabic)
    if english:
        return "The customer wrote in English: write the whole answer in English, even though some product data is Arabic."
    return "The customer wrote in Arabic: answer in Arabic, matching their dialect, even when you refuse or apologise."


def _split_slugs(reply: str) -> tuple[str, list[str], bool]:
    match = _SLUGS_LINE_RE.search(reply)
    if not match:
        return reply, [], False
    raw = match.group(1)
    slugs = [s.strip() for s in re.split(r"[\s,]+", raw) if s.strip() and s.strip().lower() != "none"]
    cleaned = _SLUGS_STRIP_RE.sub("", reply).strip()
    is_none = not slugs and "none" in raw.lower()
    return cleaned, slugs, is_none


def _plain(text: str) -> str:
    text = _BOLD_RE.sub(r"\2", text)
    text = _HEADING_RE.sub("", text)
    text = _BULLET_RE.sub("- ", text)
    return text.replace("`", "").strip()


class AgentLoopService:
    def __init__(self, settings: Settings, llm: LlmClient) -> None:
        self._settings = settings
        self._llm = llm

    async def answer(
        self,
        message: str,
        history: list[HistoryTurn],
        products: ProductIndex,
        knowledge: KnowledgeIndex,
        rate_attributes: dict[str, str],
        locale: str = "ar",
    ) -> ChatResponse:
        if not self._llm.is_available:
            return self.unavailable(locale)

        started = time.monotonic()
        if self._settings.redact_pii:
            message = scrub_pii(message)
            history = [HistoryTurn(role=t.role, content=scrub_pii(t.content)) for t in history]

        toolbox = AgentToolbox(products, knowledge)
        toolbox.note_customer_text(message)

        system = self._system_prompt(rate_attributes) + "\n" + _language_rule(message, history)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for turn in history[-_MAX_HISTORY:]:
            if turn.content.strip():
                messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": message})

        try:
            reply = await self._run_tool_loop(messages, toolbox, started)
        except Exception as exc:
            logger.error("AI agent loop failed: %s", exc)
            return self.unavailable(locale)

        recommended: list[str] = []
        none_flag = False
        ungrounded: list[str] = []

        if reply is not None:
            reply, recommended, none_flag = _split_slugs(reply)
            ungrounded = ungrounded_numbers(reply, toolbox.corpus)

        if reply is not None and ungrounded and self._has_budget(started):
            logger.warning("Reply had ungrounded numbers %s; requesting rewrite.", ungrounded)
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "These numbers are not in the tool results: "
                        + ", ".join(ungrounded)
                        + ". Rewrite the answer using only numbers from the tool results, or say the information is not available."
                    ),
                }
            )
            try:
                retry = await self._run_tool_loop(messages, toolbox, started)
                if retry is not None:
                    reply, recommended, none_flag = _split_slugs(retry)
                    ungrounded = ungrounded_numbers(reply, toolbox.corpus)
            except Exception as exc:
                logger.warning("NumberGuard rewrite failed: %s", exc)

        if (
            reply is not None
            and not ungrounded
            and not recommended
            and not none_flag
            and toolbox.shown_products(1)
            and "؟" not in reply
            and "?" not in reply
            and self._has_budget(started)
        ):
            recommended = await self._recover_slugs(reply, messages, toolbox, started)

        shown = toolbox.shown_products(8)
        wrote_nothing = reply is None

        if wrote_nothing or ungrounded:
            reply = self._fallback_reply(toolbox.shown_products(8, latest_only=True), locale)

        assert reply is not None
        reply = _plain(reply)

        if wrote_nothing or ungrounded:
            cards = toolbox.shown_products(8, latest_only=True)[:3]
        elif none_flag:
            cards = []
        else:
            cards = self._select_cards(shown, recommended, reply)

        disclaimer = f"\n\n{_t('disclaimer', _reply_locale(reply))}" if cards else ""
        return ChatResponse(
            reply=reply + disclaimer,
            needs_more_info=False,
            suggestions=[],
            response_mode="agent_answer",
            url=None,
            products=[
                ProductCard(
                    slug=row["slug"],
                    url=row["url"],
                    bank_slug=row.get("bank_slug"),
                    title=row["title"],
                )
                for row in cards
            ],
            route=None,
            grounded=not ungrounded,
        )

    def unavailable(self, locale: str = "ar") -> ChatResponse:
        return ChatResponse(
            reply=_t("unavailable", locale),
            needs_more_info=False,
            suggestions=[],
            response_mode="unavailable",
            url=None,
            products=[],
            route=None,
            grounded=True,
        )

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

            # Model ended empty after tool calls: nudge once if budget allows.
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
            return _split_slugs(line)[1] if line else []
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
            if overlap >= 0.6 and (not bank or bank in lowered):
                matches.append(row)
        return matches[:3]

    def _fallback_reply(self, shown: list[dict[str, Any]], locale: str) -> str:
        if not shown:
            return _t("not_available", locale)
        lines = []
        for row in shown[:5]:
            rate_attr = row.get("rate_attribute")
            rate = (row.get("facts") or {}).get(rate_attr) if rate_attr else None
            suffix = f" ({rate})" if rate is not None else ""
            lines.append(f"- {row.get('bank', '')} — {row.get('title', '')}{suffix}")
        return _t("fallback_intro", locale) + "\n" + "\n".join(lines)

    def _system_prompt(self, rate_attributes: dict[str, str]) -> str:
        if not rate_attributes:
            return _BASE_PROMPT
        pairs = ", ".join(f"{slug} ({attr})" for slug, attr in rate_attributes.items())
        return f"{_BASE_PROMPT}\nKnown categories (category_slug (rate_attribute)): {pairs}."

    def _has_budget(self, started: float) -> bool:
        total = self._settings.llm_total_timeout
        return total <= 0 or (time.monotonic() - started) < max(5, total - 5)

    def _remaining_timeout(self, started: float) -> float:
        total = self._settings.llm_total_timeout
        if total <= 0:
            return float(self._settings.llm_request_timeout)
        return max(1.0, float(total) - (time.monotonic() - started))
