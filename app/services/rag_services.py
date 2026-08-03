"""RAG orchestration — fixed."""
import os
import re
import logging
from typing import Iterator

from app.services.vector_store import get_raw_results_for_query
from app.services.llm_service import build_system_prompt, chat_completion_stream

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Product Models & Aliases
# ---------------------------------------------------------------------------

_MODEL_PRODUCT_ALIASES: dict[str, str] = {
    "svi-pq":     "Spring Genie",
    "svi-pq-16":  "Spring Genie",
    "svi-pq-36":  "Spring Genie",
    "svi-pq-64":  "Spring Genie",
    "svi-pq-80":  "Spring Genie",
    "svi-pq-120": "Spring Genie",
    "svi-pq-144": "Spring Genie",
    "svi-sg":     "Seal Genie",
    "svi-sg-64":  "Seal Genie",
    "svi-sg-80":  "Seal Genie",
    "svi-seg":    "Seal Genie",
    "svi-img":    "Video Measuring Machine",
    "svi-img-3d": "Video Measuring Machine",
    "svi-img-m3": "Video Measuring Machine",
    "svi-3d":     "Video Measuring Machine",
    "svi-3d-cnc": "Video Measuring Machine",
    "svi-trz":    "Video Measuring Machine",
    "svi-fov":    "Video Measuring Machine",
    "svi-pg":     "Part Genie",
    "svi-pg-15":  "Part Genie",
    "svi-pg-25":  "Part Genie",
    "svi-pg-35":  "Part Genie",
    "svi-cg":     "Cable Genie",
    "svi-cg-150": "Cable Genie",
    "svi-cg-300": "Cable Genie",
    "svi-cmm":    "Coordinate Measuring Machine",
    "svi-ocmm":   "Optical CMM",
    "svi-ti":     "Tool Inspector",
    "svi-tmm":    "Tool Maker's Microscope",
    "maxy":       "MAXY Digital Microscope",
}

# Ordered list instead of frozenset — deterministic iteration
_KNOWN_PRODUCTS: list[str] = list(dict.fromkeys(_MODEL_PRODUCT_ALIASES.values()))

# Pre-normalised alias lookup (hyphens → spaces) for message-text matching
_NORMALISED_ALIAS_MAP: dict[str, str] = {
    re.sub(r"[-_/]+", " ", k).lower(): v
    for k, v in _MODEL_PRODUCT_ALIASES.items()
}

# ---------------------------------------------------------------------------
# BUG FIX 6: _MIN_SCORE configurable via env — was hardcoded 0.45 (too strict)
# ---------------------------------------------------------------------------
_MIN_SCORE: float = float(os.getenv("RAG_MIN_SCORE", "0.30"))

# ---------------------------------------------------------------------------
# Urgency detection
# ---------------------------------------------------------------------------

_URGENCY_RE = re.compile(
    r"\b("
    r"production\s+stop(?:ped)?|line\s+down|machine\s+down|factory\s+stop(?:ped)?|"
    r"completely\s+stop(?:ped)?|cannot\s+produce|halted?\s+production|"
    r"everything\s+stop(?:ped)?|whole\s+line|plant\s+down|"
    r"line\s+halt(?:ed)?|production\s+halt(?:ed)?"
    r")\b",
    re.IGNORECASE,
)


def detect_urgency(message: str) -> bool:
    return bool(_URGENCY_RE.search(message or ""))


# ---------------------------------------------------------------------------
# BUG FIX 5: "Show all machines" interceptor — was missing entirely
# ---------------------------------------------------------------------------

_SHOW_ALL_MACHINES_RE = re.compile(
    r"\b(show|list|display|see|view)\b.{0,20}\b(all\s+)?(machines?|products?|models?|catalog(?:ue)?|range)\b",
    re.IGNORECASE,
)


def detect_show_all_machines(message: str) -> bool:
    """Returns True when the user wants to browse all SIPCON products.
    Use this in chat.py to bypass the LLM and return the full product card payload.
    """
    return bool(_SHOW_ALL_MACHINES_RE.search(message or ""))


# ---------------------------------------------------------------------------
# BUG FIX 7: Last-machine context tracker — "View Specs" was losing context
# ---------------------------------------------------------------------------

def extract_last_machine_from_history(
    conversation_history: list[dict] | None,
) -> str | None:
    """Scan recent conversation history (newest first) for the last mentioned
    SIPCON machine name.  Used to re-inject machine context when the user
    clicks a generic button like 'View Specs' with no machine name in the text.
    """
    if not conversation_history:
        return None
    for turn in reversed(conversation_history):
        content = str(turn.get("content") or "")
        detected = _detect_machine_in_message(content)
        if detected:
            return detected
    return None


def resolve_button_message(
    message: str,
    conversation_history: list[dict] | None = None,
) -> str:
    """If the user sends a bare button label like 'View Specs' or 'Book Demo'
    with no machine name, inject the last mentioned machine so the RAG layer
    can retrieve the right KB chunks.
    """
    normalised = message.strip().lower()

    # Only rewrite known bare button labels
    bare_labels = {
        "view specs":   "Tell me the full specifications of {machine}",
        "book demo":    "I want to book a demo for {machine}",
        "book a demo":  "I want to book a demo for {machine}",
        "get quote":    "I want a quote for {machine}",
        "get a quote":  "I want a quote for {machine}",
        "get price":    "What is the price of {machine}",
        "read more":    "Tell me more about {machine}",
        "view details": "Tell me more about {machine}",
    }

    template = bare_labels.get(normalised)
    if not template:
        return message  # not a bare button — return unchanged

    # Already has a machine name embedded — return unchanged
    if _detect_machine_in_message(message):
        return message

    last_machine = extract_last_machine_from_history(conversation_history)
    if last_machine:
        rewritten = template.format(machine=last_machine)
        logger.info(
            f"[RAG] Button message rewritten: '{message}' → '{rewritten}'"
        )
        return rewritten

    logger.warning(
        f"[RAG] Bare button '{message}' could not be enriched — no machine in history"
    )
    return message


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise_text(value: str) -> str:
    """Lowercase, collapse hyphens/underscores/slashes to spaces, strip."""
    cleaned = str(value or "").lower()
    cleaned = re.sub(r"[^\w\s/.'%-]", " ", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"[-_/]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _detect_machine_in_message(message: str) -> str | None:
    """Detect a SIPCON product from message text."""
    normalised_msg = _normalise_text(message)

    # Check normalised model codes first (longest match wins)
    for norm_alias, product in sorted(
        _NORMALISED_ALIAS_MAP.items(), key=lambda x: len(x[0]), reverse=True
    ):
        if norm_alias in normalised_msg:
            return product

    # Check full product names
    for product in _KNOWN_PRODUCTS:
        if product.lower() in normalised_msg:
            return product

    return None


def _resolve_product_from_context(message: str, customer_data: dict | None) -> str | None:
    if customer_data:
        model_num = (customer_data.get("model_number") or "").strip().lower()
        if model_num:
            product = _MODEL_PRODUCT_ALIASES.get(model_num)
            if product:
                logger.debug(f"[RAG] Product resolved from model_number '{model_num}' → '{product}'")
                return product

        machine_name = (customer_data.get("machine_name") or "").strip().lower()
        if machine_name:
            for product in _KNOWN_PRODUCTS:
                if product.lower() in machine_name or machine_name in product.lower():
                    logger.debug(f"[RAG] Product resolved from machine_name '{machine_name}' → '{product}'")
                    return product

    detected = _detect_machine_in_message(message)
    if detected:
        logger.debug(f"[RAG] Product resolved from message text → '{detected}'")
    return detected


def _filter_rows_for_product(rows: list[dict], product: str, limit: int = 10) -> list[dict]:
    """Strict product isolation — drops rows below _MIN_SCORE."""
    if not product:
        return [r for r in rows if r.get("score", 1.0) >= _MIN_SCORE][:limit]

    product_l = product.lower()
    filtered = []
    for row in rows:
        if row.get("score", 1.0) < _MIN_SCORE:
            continue
        content  = (row.get("content",  "") or "").lower()
        filename = (row.get("filename", "") or "").lower()
        if product_l in content or product_l in filename:
            filtered.append(row)
        if len(filtered) >= limit:
            break

    if not filtered:
        logger.warning(
            f"[RAG] No rows matched product '{product}' above score {_MIN_SCORE} "
            f"— returning empty (strict isolation)"
        )
    return filtered


def _filter_rows_general(rows: list[dict], limit: int = 10) -> list[dict]:
    """Apply score threshold to the general (no-product) retrieval path."""
    filtered = [r for r in rows if r.get("score", 1.0) >= _MIN_SCORE]
    if not filtered:
        logger.warning("[RAG] General path: no rows above score threshold — returning empty")
    return filtered[:limit]


# BUG FIX 1: _context_from_rows is now actually used in rag_query below
def _context_from_rows(rows: list[dict]) -> list[str]:
    """Extract non-empty content strings from scored rows."""
    return [
        str(row.get("content", "") or "").strip()
        for row in rows
        if str(row.get("content", "") or "").strip()
    ]


def get_fallback_buttons(customer_type: str) -> list[str]:
    if customer_type == "existing":
        return [
            "Request Engineer",
            "Order Spare Parts",
            "Schedule Calibration",
            "Call Support",
        ]
    return [
        "Get a Quote",
        "Book a Demo",
        "Compare Products",
        "Talk to Expert",
    ]


# ---------------------------------------------------------------------------
# Core RAG Logic
# ---------------------------------------------------------------------------

_HISTORY_HEAD = 2
_HISTORY_TAIL = 8


def _trim_messages(messages: list[dict]) -> list[dict]:
    """Preserve early context (machine type, original problem) while keeping
    the conversation window bounded.
    """
    if len(messages) <= _HISTORY_HEAD + _HISTORY_TAIL:
        return messages
    head = messages[:_HISTORY_HEAD]
    tail = messages[-_HISTORY_TAIL:]
    return head + tail


def rag_query(
    message: str,
    customer_type: str | None = None,
    support_intent: str | None = None,
    customer_data: dict | None = None,
    conversation_history: list[dict] | None = None,
) -> tuple[Iterator[str], list[dict], list[str]]:
    resolved_type = customer_type or "new"

    # BUG FIX 7: rewrite bare button messages before any processing
    message = resolve_button_message(message, conversation_history)

    # ── Step 1: Retrieve KB context ────────────────────────────────────────
    exact_product  = _resolve_product_from_context(message, customer_data)

    # BUG FIX 3: removed the misleading `sources = []` on the same line as raw_rows
    raw_rows = get_raw_results_for_query(message, 15)

    if exact_product:
        logger.info(f"[RAG] Resolved product '{exact_product}' | query='{message}'")
        logger.info(f"[RAG] Raw rows from store: {len(raw_rows)}")
        filtered_rows = _filter_rows_for_product(raw_rows, exact_product, limit=8)
        logger.info(f"[RAG] Filtered rows for '{exact_product}': {len(filtered_rows)}")
        # BUG FIX 1: use _context_from_rows consistently instead of inline list comp
        context_chunks = _context_from_rows(filtered_rows)
        sources = filtered_rows
    else:
        logger.info(f"[RAG] No product resolved — general retrieval | query='{message}'")
        filtered_general = _filter_rows_general(raw_rows, limit=8)
        # BUG FIX 1: use _context_from_rows consistently
        context_chunks = _context_from_rows(filtered_general)
        sources = filtered_general
        logger.info(f"[RAG] General context chunks after threshold: {len(context_chunks)}")

    if context_chunks:
        scores = [s.get("score", 0) for s in sources]
        if scores:
            logger.info(
                f"[RAG] Context ready — chunks={len(context_chunks)} "
                f"| score range={min(scores):.3f}–{max(scores):.3f}"
            )
    else:
        logger.warning(f"[RAG] No context retrieved for query='{message}'")

    # ── Step 2: Build system prompt ────────────────────────────────────────
    system_prompt = build_system_prompt(
        customer_type=resolved_type,
        context_chunks=context_chunks if context_chunks else None,
        message=message,
        conversation_history=conversation_history,
    )
    logger.info(
        f"[RAG] System prompt built — length={len(system_prompt)} chars "
        f"| customer_type={resolved_type}"
    )

    # ── Step 3: Build user prompt ─────────────────────────────────────────
    if context_chunks:
        user_prompt = (
            f"User Question: {message}\n\n"
            f"Use the KB CONTEXT in the system prompt as your primary source. "
            f"If a specific detail is not in the KB, follow your advisor role to guide the user."
        )
    else:
        user_prompt = (
            f"User Question: {message}\n\n"
            f"No specific KB data was retrieved for this query. "
            f"Use your product knowledge and advisor role to help the user."
        )

    # ── Step 4: Stream LLM response ──────────────────────────────────────
    history = _trim_messages(conversation_history or [])

    # BUG FIX 4: context_chunks=None here is intentional — context is already
    # embedded inside system_prompt by build_system_prompt() above.
    # Passing it again would duplicate the KB block in the prompt.
    token_iter = chat_completion_stream(
        messages=history + [{"role": "user", "content": user_prompt}],
        system_prompt=system_prompt,
        customer_type=resolved_type,
        context_chunks=None,  # intentional: context already in system_prompt
    )

    return token_iter, sources, get_fallback_buttons(resolved_type)


# ---------------------------------------------------------------------------
# RAGService wrapper
# ---------------------------------------------------------------------------

class RAGService:
    def search(self, query: str, customer_data: dict | None = None) -> list[dict]:
        product = _resolve_product_from_context(query, customer_data)
        rows    = get_raw_results_for_query(query, 15)
        if product:
            return _filter_rows_for_product(rows, product, limit=10)
        return _filter_rows_general(rows, limit=10)

    def query(
        self,
        message: str,
        customer_type: str | None = None,
        support_intent: str | None = None,
        customer_data: dict | None = None,
        conversation_history: list[dict] | None = None,
    ):
        return rag_query(message, customer_type, support_intent, customer_data, conversation_history)


rag_service = RAGService()