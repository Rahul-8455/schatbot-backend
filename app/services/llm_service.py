"""LLM service — fixed."""
import re
import logging
from typing import List, Dict, Iterator
from openai import OpenAI
from app.config import get_settings

from app.Prompts.main_prompt import MAIN_PROMPT
from app.Prompts.new_customer_prompt import NEW_CUSTOMER_PROMPT
from app.Prompts.existing_customer_prompt import EXISTING_CUSTOMER_PROMPT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OpenAI client
# ---------------------------------------------------------------------------

def get_client() -> OpenAI:
    settings = get_settings()
    if not settings.openai_api_key:
        logger.error("[LLM] OPENAI_API_KEY is not set — all LLM calls will fail!")
    return OpenAI(api_key=settings.openai_api_key)


# ---------------------------------------------------------------------------
# Customer type normalisation helpers
# ---------------------------------------------------------------------------

_EXISTING_TYPES = {"existing", "existing_customer", "existingcustomer"}
_NEW_TYPES      = {"new", "new_customer", "newcustomer"}
_SERVICE_TYPES  = {"support", "service", "service_issue", "technical_support"}
_SALES_TYPES    = {"sales", "product", "product_information", "machine_selection",
                   "pricing_quote", "demo_request"}


def _normalize_llm_customer_type(value: str | None) -> str:
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")

    if raw in _EXISTING_TYPES:
        return "existing_customer"
    if "existing" in raw:
        return "existing_customer"

    if raw in _NEW_TYPES:
        return "new_customer"

    if raw in _SERVICE_TYPES:
        return "existing_customer"

    if raw in _SALES_TYPES:
        return "new_customer"

    return raw or "new_customer"


def _is_existing_llm_customer(value: str | None) -> bool:
    return _normalize_llm_customer_type(value) == "existing_customer"


# ---------------------------------------------------------------------------
# Token limits
# ---------------------------------------------------------------------------

def get_max_tokens(customer_type: str) -> int:
    return 1024 if _is_existing_llm_customer(customer_type) else 1536


# ---------------------------------------------------------------------------
# Assistant ID helper
# ---------------------------------------------------------------------------

def _get_assistant_id(settings, customer_type: str) -> str | None:
    if _is_existing_llm_customer(customer_type):
        return getattr(settings, "openai_assistant_id", None)
    return getattr(settings, "openai_new_customer_assistant_id", None)


# ---------------------------------------------------------------------------
# Customer type inference from system prompt text
# ---------------------------------------------------------------------------

def _infer_customer_type_from_system_prompt(system_prompt: str | None) -> str | None:
    prompt = (system_prompt or "").lower()

    existing_markers = [
        "existing customer support mode",
        "existing customer = support first",
        "customer experience and technical support",
        "request engineer",
        "schedule calibration",
        "order spare parts",
        "software help",
    ]

    new_markers = [
        "new customer advisor mode",
        "new customer = product advisor",
        "senior technical sales advisor",
        "product discovery",
        "book a demo",
        "get a quote",
        "compare models",
        "product advisor mode",
    ]

    if any(marker in prompt for marker in existing_markers):
        if any(marker in prompt for marker in ["product advisor mode", "guided buying flow"]):
            return "new_customer"
        return "existing_customer"

    if any(marker in prompt for marker in new_markers):
        return "new_customer"

    return None


# ---------------------------------------------------------------------------
# KB enforcement block
# ---------------------------------------------------------------------------

_KB_RULE = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
KNOWLEDGE BASE ENFORCEMENT — ALWAYS APPLY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Use the KB CONTEXT as the source of truth for product-specific information.
2. Never invent prices, discounts, delivery dates, accuracy values, dimensions,
   model numbers, part numbers, warranty terms, AMC terms or certifications.
3. Never mix details from one SIPCON machine into another.
4. If exact product information is missing, ask a useful clarification question
   or offer team confirmation instead of guessing.
5. If exact existing-customer service procedure is missing, give safe basic checks
   and offer support/engineer escalation.
6. Do not answer service problems with product catalogue content.
7. Do not answer product-selection queries with troubleshooting content.
8. Never say only: "This information is not available."
9. Always follow the active mode.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# ---------------------------------------------------------------------------
# Bad-response detection
# ---------------------------------------------------------------------------

_BAD_RESPONSE_MARKERS: list[str] = [
    "this information is not available",
    "i don't have that information",
    "i don't have information about",
    "i cannot find information",
    "i'm unable to provide",
    "i cannot assist with that",
    "i'm not able to help with",
    "as an ai, i don't",
    "as an ai language model",
    "i'm just an ai",
    "i do not have access to",
    "i don't have access to",
    "i cannot access",
    "i'm unable to access",
    "i have no information",
    "no data available",
]


# ---------------------------------------------------------------------------
# Intent detection helpers
# ---------------------------------------------------------------------------

def _looks_like_selection_request(text: str) -> bool:
    t = (text or "").lower()
    return any(x in t for x in [
        "confused", "guide me", "suggest", "recommend", "which machine",
        "which one", "suitable", "buy", "purchase", "requirement",
        "not sure", "help me choose", "help me select",
    ])


def _looks_like_service_request(text: str) -> bool:
    t = (text or "").lower()
    return any(x in t for x in [
        "not working", "error", "issue", "problem", "repair", "service",
        "calibration", "certificate", "spare", "amc", "warranty", "engineer",
        "software not", "dongle", "license", "camera blurry", "axis stuck",
    ])


# ---------------------------------------------------------------------------
# BUG FIX: "Not Sure" dead-end — inject helpful redirect into system prompt
# ---------------------------------------------------------------------------

_NOT_SURE_RE = re.compile(
    r"\b(not\s+sure|unsure|don'?t\s+know|confused|no\s+idea|help\s+me\s+choose|help\s+me\s+select)\b",
    re.IGNORECASE,
)


def _user_is_unsure(message: str) -> bool:
    return bool(_NOT_SURE_RE.search(message or ""))


_NOT_SURE_GUIDANCE = """
## HANDLING UNSURE / CONFUSED CUSTOMERS
When the user says they are not sure, unsure, confused, or don't know what they need:
- DO NOT ask another open-ended question.
- Instead, present 2–3 specific SIPCON machine recommendations with one-line use cases.
- Show product cards or a short comparison so the user can make a tangible choice.
- End with a single focused question like: "Would any of these suit your application?"
"""


# ---------------------------------------------------------------------------
# Fallback messages
# ---------------------------------------------------------------------------

_FALLBACK_MESSAGES: dict[str, str] = {
    "existing_customer": (
        "Sorry, I'm having trouble reaching the AI service right now. "
        "Please try again shortly, or call SIPCON support for immediate assistance."
    ),
    "new_customer": (
        "Sorry, I'm having trouble reaching the AI service right now. "
        "Please try again shortly, or contact our sales team for help."
    ),
}
_FALLBACK_DEFAULT = (
    "Sorry, I'm having trouble connecting to the AI service right now. "
    "Please try again in a moment, or contact SIPCON directly."
)


def _safe_model_fallback(last_user_msg: str, customer_type: str) -> str:
    normalised = _normalize_llm_customer_type(customer_type)
    return _FALLBACK_MESSAGES.get(normalised, _FALLBACK_DEFAULT)


def _is_bad_llm_response(text: str | None) -> bool:
    if not text or not text.strip():
        return True
    low = text.strip().lower()
    return any(marker in low for marker in _BAD_RESPONSE_MARKERS)


# ---------------------------------------------------------------------------
# System prompt assembly
# ---------------------------------------------------------------------------

def _clean_final_system(
    system_prompt: str | None,
    customer_type: str,
    context_chunks: List[str] | None,
    last_user_msg: str,
    messages: List[Dict[str, str]],
) -> str:
    if system_prompt:
        final_system = system_prompt
        if "KNOWLEDGE BASE ENFORCEMENT" not in final_system:
            final_system += "\n\n" + _KB_RULE
        # BUG FIX: inject "not sure" guidance when user is unsure
        if _user_is_unsure(last_user_msg) and "HANDLING UNSURE" not in final_system:
            final_system += "\n\n" + _NOT_SURE_GUIDANCE
        return final_system

    logger.info("[LLM] No system prompt supplied — building from scratch")
    return build_system_prompt(
        customer_type,
        context_chunks,
        message=last_user_msg,
        conversation_history=messages,
    )


_HISTORY_SUMMARY_THRESHOLD = 6


def _summarise_history_for_prompt(history: List[Dict]) -> str:
    """Surface early conversation context (machine model, original problem)
    to the system prompt so the LLM retains it even after window truncation.
    Returns an empty string when history is short enough to not need it.
    """
    if not history or len(history) <= _HISTORY_SUMMARY_THRESHOLD:
        return ""
    head = history[:2]
    lines = []
    for m in head:
        role = m.get("role", "")
        content = str(m.get("content", "")).strip()[:300]
        if role and content:
            lines.append(f"{role.capitalize()}: {content}")
    if not lines:
        return ""
    return "\n\n---\n## EARLIER CONVERSATION CONTEXT\n" + "\n".join(lines)


def build_system_prompt(
    customer_type: str,
    context_chunks: List[str] | None = None,
    message: str = "",
    conversation_history: List[Dict] | None = None,
) -> str:
    customer_type = _normalize_llm_customer_type(customer_type)

    if _is_existing_llm_customer(customer_type):
        prompt = MAIN_PROMPT + "\n\n" + EXISTING_CUSTOMER_PROMPT
    else:
        prompt = MAIN_PROMPT + "\n\n" + NEW_CUSTOMER_PROMPT

    prompt += "\n\n" + _KB_RULE

    # BUG FIX: inject "not sure" guidance when applicable
    if _user_is_unsure(message):
        prompt += "\n\n" + _NOT_SURE_GUIDANCE
        logger.debug("[LLM] 'Not sure' guidance injected into system prompt")

    history_note = _summarise_history_for_prompt(conversation_history or [])
    if history_note:
        prompt += history_note
        logger.debug("[LLM] Early conversation context injected into system prompt")

    if context_chunks:
        formatted_chunks = [
            f"[Source {i + 1}]\n{chunk.strip()}"
            for i, chunk in enumerate(context_chunks)
            if chunk and chunk.strip()
        ]
        if formatted_chunks:
            formatted = "\n\n".join(formatted_chunks)
            prompt += (
                "\n\n---"
                "\n## KB CONTEXT — USE RELEVANT DETAILS CAREFULLY"
                "\nThe content below is retrieved from the SIPCON knowledge base."
                f"\n\n{formatted}"
            )
            logger.debug(f"[LLM] Embedded {len(formatted_chunks)} KB chunks in system prompt")
        else:
            logger.warning("[LLM] context_chunks passed but all were empty after stripping")
    else:
        logger.debug("[LLM] No context_chunks — system prompt built without KB context block")

    return prompt


# ---------------------------------------------------------------------------
# Customer type detection from raw message
# ---------------------------------------------------------------------------

def detect_customer_type(
    message: str,
    conversation_history: List[Dict] | None = None,
) -> str:
    history = conversation_history or []
    text = (message or "").lower()

    if re.search(r"\b(does|do|can|is|are)\b.{0,40}\b(support|have|include|come with|provide)\b", text):
        if any(k in text for k in [
            "cad", "dxf", "edge detection", "automatic", "software",
            "camera resolution", "report", "export",
        ]):
            return "new_customer"

    if _looks_like_selection_request(text) or any(k in text for k in [
        "quote", "price", "demo", "catalog", "catalogue", "buy", "purchase",
    ]):
        return "new_customer"

    existing_keywords = [
        "my machine", "our machine", "my model", "our model", "my vmm",
        "my cable genie", "my part genie", "my profile projector",
        "we have", "we purchased", "we bought", "installed", "using your machine",
        "error", "not working", "not opening", "not detecting", "edge", "edges",
        "camera blurry", "blurry", "axis", "stuck", "breakdown", "machine down",
        "service", "support", "engineer visit", "onsite support", "calibration",
        "certificate", "amc", "warranty", "spare parts", "dongle", "license",
        "software issue", "measurement drift", "wrong measurement", "complaint",
    ]

    new_keywords = [
        "price", "cost", "quote", "quotation", "buy", "purchase", "demo",
        "interested", "looking for", "what do you make", "what machines",
        "which machine", "recommend", "compare", "vs", "new customer",
        "first time", "your products", "do you have", "how does it work",
        "tell me about", "what is", "catalogue", "catalog", "brochure",
        "specification", "specs",
    ]

    existing_score = sum(1 for kw in existing_keywords if kw in text)
    new_score      = sum(1 for kw in new_keywords      if kw in text)

    if existing_score > new_score:
        return "existing_customer"
    if new_score > existing_score:
        return "new_customer"
    if len(history) <= 1:
        return "new_customer"
    return "unknown"


# ---------------------------------------------------------------------------
# Customer type resolution for LLM calls
# ---------------------------------------------------------------------------

def _resolve_customer_type_for_call(
    customer_type: str | None,
    system_prompt: str | None,
    last_user_msg: str,
    messages: List[Dict[str, str]],
) -> str:
    prompt_type = _infer_customer_type_from_system_prompt(system_prompt)
    if prompt_type:
        return prompt_type

    raw = str(customer_type or "").strip().lower()
    if not raw or raw in {"unknown", "none", "null"}:
        detected = detect_customer_type(last_user_msg, messages)
        return _normalize_llm_customer_type(detected)

    normalized = _normalize_llm_customer_type(customer_type)
    if normalized == "unknown":
        detected = detect_customer_type(last_user_msg, messages)
        return _normalize_llm_customer_type(detected)

    return normalized


# ---------------------------------------------------------------------------
# Message window — smart trim
# ---------------------------------------------------------------------------

_HISTORY_HEAD = 2
_HISTORY_TAIL = 8


def _trim_messages(messages: List[Dict]) -> List[Dict]:
    """Preserve early turns (machine model / original problem) while
    bounding the total window.
    """
    if len(messages) <= _HISTORY_HEAD + _HISTORY_TAIL:
        return messages
    return messages[:_HISTORY_HEAD] + messages[-_HISTORY_TAIL:]


# ---------------------------------------------------------------------------
# Public LLM call — non-streaming
# ---------------------------------------------------------------------------

def chat_completion(
    messages: List[Dict[str, str]],
    system_prompt: str | None = None,
    customer_type: str = "new_customer",
    context_chunks: List[str] | None = None,
) -> str:
    settings = get_settings()
    client   = get_client()

    last_user_msg = next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
        "",
    )

    customer_type = _resolve_customer_type_for_call(
        customer_type, system_prompt, last_user_msg, messages
    )

    final_system = _clean_final_system(
        system_prompt, customer_type, context_chunks, last_user_msg, messages
    )

    trimmed = _trim_messages(messages)

    try:
        response = client.chat.completions.create(
            model=settings.openai_chat_model,
            messages=[{"role": "system", "content": final_system}] + trimmed,
            temperature=0.2,
            max_tokens=get_max_tokens(customer_type),
        )
        candidate = response.choices[0].message.content or ""
        if _is_bad_llm_response(candidate):
            logger.warning("[LLM] Bad/empty response detected — returning fallback")
            return _safe_model_fallback(last_user_msg, customer_type)
        return candidate

    except Exception as e:
        status_code = getattr(e, "status_code", None)
        logger.error(
            f"[LLM] chat_completion error [{type(e).__name__}]"
            f"{f' HTTP {status_code}' if status_code else ''}: {e}",
            exc_info=True,
        )
        return _safe_model_fallback(last_user_msg, customer_type)


# ---------------------------------------------------------------------------
# Public LLM call — streaming
# ---------------------------------------------------------------------------

def chat_completion_stream(
    messages: List[Dict[str, str]],
    system_prompt: str | None = None,
    customer_type: str = "new_customer",
    context_chunks: List[str] | None = None,
) -> Iterator[str]:
    settings = get_settings()
    client   = get_client()

    last_user_msg = next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
        "",
    )

    customer_type = _resolve_customer_type_for_call(
        customer_type, system_prompt, last_user_msg, messages
    )

    final_system = _clean_final_system(
        system_prompt, customer_type, context_chunks, last_user_msg, messages
    )

    trimmed = _trim_messages(messages)

    logger.debug(
        f"[LLM] stream call | customer_type={customer_type} "
        f"| model={settings.openai_chat_model} | max_tokens={get_max_tokens(customer_type)}"
    )

    try:
        stream = client.chat.completions.create(
            model=settings.openai_chat_model,
            messages=[{"role": "system", "content": final_system}] + trimmed,
            temperature=0.2,
            max_tokens=get_max_tokens(customer_type),
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    except Exception as e:
        status_code = getattr(e, "status_code", None)
        logger.error(
            f"[LLM] chat_completion_stream error [{type(e).__name__}]"
            f"{f' HTTP {status_code}' if status_code else ''}: {e}",
            exc_info=True,
        )
        yield _safe_model_fallback(last_user_msg, customer_type)


# ---------------------------------------------------------------------------
# Suggested follow-up questions
# ---------------------------------------------------------------------------

def suggest_questions(
    *,
    user_question: str,
    assistant_answer: str,
    customer_type: str = "new_customer",
    sources: list[dict] | None = None,
    n: int = 3,
) -> list[str]:
    customer_type = _normalize_llm_customer_type(customer_type)

    if _is_existing_llm_customer(customer_type):
        style = (
            "support or troubleshooting follow-ups such as calibration, "
            "engineer visit, software help, spare parts, or warranty"
        )
    else:
        style = (
            "product exploration follow-ups such as features, demo, pricing, "
            "comparison, or application suitability"
        )

    prompt = (
        f"Generate exactly {n} concise follow-up questions a customer might ask next.\n"
        f"These should be {style}.\n\n"
        f"User asked: {user_question}\n"
        f"Assistant answered: {assistant_answer}\n\n"
        "Return questions only, one per line. No numbering, no bullet points."
    )

    res = chat_completion(
        messages=[{"role": "user", "content": prompt}],
        customer_type=customer_type,
    )

    return [q.strip() for q in res.splitlines() if q.strip()][:n]