"""Agentic query processor for SIPCON chatbot.

Purpose:
- Rewrite short follow-ups for RAG search.
- Build safe context for the LLM fallback.
- Route to RAG or direct LLM.

Important:
- The main deterministic new-customer workflow is handled by workflow_router.py.
- This processor must not restart category/detail/frequency workflow after a
  final recommendation has already been shown.
"""

from __future__ import annotations

import re
from typing import Any, Dict

from app.models import ExtractedEntities
from app.services.rag_services import rag_service


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_FOLLOWUP_RE = re.compile(
    r"\b("
    r"it|that|this|those|them|the same|same issue|same problem|still|again|"
    r"as i said|as i told|which one|how about|what about|and also|also|"
    r"what if|what else|any other|more about|tell me more|explain more|"
    r"what does that mean|still not working|still happening|not fixed|"
    r"still facing|same error|same fault"
    r")\b",
    re.IGNORECASE,
)

_PROBLEM_RE = re.compile(
    r"\b("
    r"not working|not detect|detecting|edge|blur|blurry|focus|image|camera|"
    r"error|issue|problem|broken|crash|freeze|not respond|wrong result|"
    r"inaccurate|not measuring|bad result|software|dongle|license|not start|"
    r"stopped|production stop|machine down|calibrat|spare part|amc|warranty"
    r")\b",
    re.IGNORECASE,
)

_GUIDED_SELECTION_RE = re.compile(
    r"\b("
    r"i\s+am\s+confused|confused|guide\s+me|please\s+guide|help\s+me\s+choose|"
    r"help\s+me\s+select|which\s+suits\s+me|which\s+machine\s+suits|"
    r"which\s+machine\s+is\s+suitable|which\s+machine\s+is\s+better|"
    r"which\s+one\s+should\s+i\s+buy|which\s+machine\s+should\s+i\s+buy|"
    r"suggest\s+me|recommend\s+machine|best\s+machine|"
    r"according\s+to\s+my\s+requirement|as\s+per\s+my\s+requirement|not\s+sure|"
    r"i\s+don'?t\s+know|i\s+dont\s+know|right\s+machine|suitable\s+machine|"
    r"what\s+should\s+i\s+buy"
    r")\b",
    re.IGNORECASE,
)

_BUYING_CONTEXT_RE = re.compile(
    r"\b("
    r"buy|purchase|new\s+machine|another\s+machine|measuring\s+machine|"
    r"inspection\s+machine|product\s+range|catalog|catalogue|what\s+machines|"
    r"show\s+machines|quote|demo|specs|which\s+suits\s+me|recommend|"
    r"machine\s+selection"
    r")\b",
    re.IGNORECASE,
)

_FULL_CATALOG_RE = re.compile(
    r"\b("
    r"show|list|display|view|send|give"
    r")\b.{0,80}\b("
    r"all|complete|full|catalog|catalogue|portfolio|range|all\s+machines?|"
    r"all\s+products|details\s+of\s+all"
    r")\b|"
    r"\b(product\s+range|machine\s+range|complete\s+catalogue|full\s+catalogue|"
    r"complete\s+catalog|full\s+catalog)\b",
    re.IGNORECASE,
)

_POST_RECOMMENDATION_ACTION_RE = re.compile(
    r"\b("
    r"view\s+specs?|full\s+specs?|specification|specifications|technical\s+details|"
    r"quote|quotation|price|cost|get\s+quote|get\s+a\s+quote|demo|book\s+demo|"
    r"book\s+a\s+demo|compare|comparison|compare\s+models|compare\s+products|"
    r"talk\s+to\s+expert|expert|call\s+me|contact"
    r")\b",
    re.IGNORECASE,
)

_FREQUENCY_OR_STALE_DETAIL_RE = re.compile(
    r"\b("
    r"occasional|daily\s+qc|daily|high\s*volume|production|inline|in-line|100%|"
    r"manual|semi\s*automatic|automatic|fully\s*automatic|not\s+sure|"
    r"cross\s*section|insulation|concentricity|ovality|fibre|fiber|sample\s+preparation|"
    r"drills?|end\s+mills?|reamers?|angles?|edges?|tool\s+geometry|"
    r"surface\s+defects?|dimensional\s+measurement|magnification|documentation|reporting"
    r")\b",
    re.IGNORECASE,
)

_START_AGAIN_RE = re.compile(
    r"\b(start\s+again|restart|new\s+requirement|change\s+category|different\s+part|others?|other\s+machine|another\s+category)\b",
    re.IGNORECASE,
)


_CATEGORY_TO_PRODUCTS: dict[str, list[str]] = {
    "cable_wire": ["Cable Genie", "Fibre Genie", "Cable Slicing Solutions"],
    "spring": ["Spring Genie", "Part Genie"],
    "rubber_seal": ["Seal Genie", "Profile Projector", "Camera-Based Profile Projector"],
    "small_parts": ["Part Genie", "Video Measuring Machine", "Profile Projector"],
    "cutting_tool": ["Tool Inspector", "Tool Maker's Microscope", "MAXY Digital Microscope"],
    "three_d": ["Coordinate Measuring Machine", "Optical CMM", "Video Measuring Machine"],
    "electronics": ["MAXY Digital Microscope", "Video Measuring Machine", "Part Genie"],
}


# ---------------------------------------------------------------------------
# History parsing
# ---------------------------------------------------------------------------

def _extract_last_n_exchanges(history: str, n: int = 3) -> list[tuple[str, str]]:
    """Extract recent (user, assistant) pairs from plain text history."""
    exchanges: list[tuple[str, str]] = []
    lines = (history or "").strip().split("\n")

    current_user = ""
    current_ai = ""

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("User:"):
            if current_user or current_ai:
                exchanges.append((current_user.strip(), current_ai.strip()))
            current_user = stripped[5:].strip()
            current_ai = ""

        elif stripped.startswith("AI:") or stripped.startswith("Assistant:"):
            prefix_len = 3 if stripped.startswith("AI:") else len("Assistant:")
            current_ai += " " + stripped[prefix_len:].strip()

    if current_user or current_ai:
        exchanges.append((current_user.strip(), current_ai.strip()))

    return exchanges[-n:]


def _user_history_text(history: str = "") -> str:
    """Return only user lines from history."""
    lines: list[str] = []

    for line in (history or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("user:"):
            lines.append(stripped[5:].strip())

    return "\n".join(lines)


def _build_history_summary(exchanges: list[tuple[str, str]]) -> str:
    if not exchanges:
        return ""

    lines: list[str] = []

    for user_msg, ai_msg in exchanges:
        if user_msg:
            lines.append(f"Customer said: {user_msg}")

        if ai_msg:
            short_ai = ai_msg[:220].rstrip()
            if len(ai_msg) > 220:
                short_ai += "…"
            lines.append(f"Assistant replied: {short_ai}")

    return "\n".join(lines)


def _history_has_final_recommendation(history: str = "") -> bool:
    h = (history or "").lower()

    markers = [
        "recommended order:",
        "based on your requirement",
        "best sipcon direction",
        "which machine specifications would you like",
        "which recommended machine",
        "based on your cable",
        "based on your cutting tools",
        "based on your electronics",
        "based on your small precision parts",
    ]

    return any(marker in h for marker in markers)


def _history_indicates_buying_flow(history: str) -> bool:
    recent = " ".join(
        f"{user_msg} {ai_msg}"
        for user_msg, ai_msg in _extract_last_n_exchanges(history or "", 5)
    ).lower()

    return bool(_BUYING_CONTEXT_RE.search(recent))


# ---------------------------------------------------------------------------
# Product/category detection
# ---------------------------------------------------------------------------

def _detect_product_name(text: str) -> str:
    """Detect a product in text using app.models helpers if available."""
    try:
        from app.models import find_product_name

        found = find_product_name(text)
        if found:
            return found
    except Exception:
        pass

    try:
        from app.models import _PRODUCT_INFO

        value = (text or "").lower()

        aliases = {
            "vmm": "Video Measuring Machine",
            "video measuring": "Video Measuring Machine",
            "cmm": "Coordinate Measuring Machine",
            "ocmm": "Optical CMM",
            "part genie": "Part Genie",
            "cable genie": "Cable Genie",
            "fibre genie": "Fibre Genie",
            "fiber genie": "Fibre Genie",
            "cable slicing": "Cable Slicing Solutions",
            "spring genie": "Spring Genie",
            "seal genie": "Seal Genie",
            "tool inspector": "Tool Inspector",
            "tool maker": "Tool Maker's Microscope",
            "maxy": "MAXY Digital Microscope",
            "digital microscope": "MAXY Digital Microscope",
            "profile projector": "Profile Projector",
            "optical cmm": "Optical CMM",
        }

        for alias, product_name in aliases.items():
            if alias in value and product_name in _PRODUCT_INFO:
                return product_name

        for product_name, info in _PRODUCT_INFO.items():
            if product_name.lower() in value:
                return product_name

            for kw in info.get("keywords", []):
                kw_l = str(kw or "").lower().strip()
                if kw_l and kw_l in value:
                    return product_name

    except Exception:
        pass

    return ""


def _extract_machine_from_history(history: str) -> str:
    """Find the most recent product mentioned in history."""
    for line in reversed((history or "").splitlines()):
        product = _detect_product_name(line)
        if product:
            return product

    return ""


def _recommended_products_from_history(history: str = "") -> list[str]:
    """Extract recommended products from the latest recommendation window."""
    try:
        from app.models import _PRODUCT_INFO
    except Exception:
        return []

    h = history or ""
    h_lower = h.lower()

    marker_positions = [
        h_lower.rfind("recommended order:"),
        h_lower.rfind("best sipcon direction"),
        h_lower.rfind("based on your requirement"),
        h_lower.rfind("based on your"),
    ]
    idx = max(marker_positions)
    window = h[idx:] if idx >= 0 else h[-2500:]

    found: list[str] = []

    for product_name in _PRODUCT_INFO.keys():
        if re.search(r"\b" + re.escape(product_name) + r"\b", window, re.IGNORECASE):
            found.append(product_name)

    if not found:
        category = _latest_requirement_category_from_user_history(history)
        if category and category in _CATEGORY_TO_PRODUCTS:
            found.extend(_CATEGORY_TO_PRODUCTS[category])

    ordered: list[str] = []
    seen = set()

    for product_name in found:
        if product_name not in seen:
            ordered.append(product_name)
            seen.add(product_name)

    return ordered[:3]


def _detect_requirement_category(text: str) -> str | None:
    """Detect category from the current user text.

    Priority matters. For example, "3D Components" contains "components",
    so 3D must be detected before small parts.
    """
    t = (text or "").lower()

    strong_labels = {
        "cable_wire": ["cable / wire", "🔌 cable / wire"],
        "spring": ["springs", "🌀 springs"],
        "rubber_seal": ["rubber seals / profiles", "🟤 rubber seals / profiles"],
        "cutting_tool": ["cutting tools", "🔧 cutting tools"],
        "three_d": ["3d components", "📐 3d components"],
        "electronics": ["electronics / pcb", "🔬 electronics / pcb"],
        "small_parts": ["small precision parts", "🔩 small precision parts"],
    }

    for category, labels in strong_labels.items():
        if any(label in t for label in labels):
            return category

    if any(w in t for w in ["3d", "3d component", "3d components", "complex component", "coordinate", "free-form", "free form", "contact 3d", "non-contact 3d", "non contact 3d"]):
        return "three_d"

    if any(w in t for w in ["electronics", "pcb", "surface defect", "circuit", "solder"]):
        return "electronics"

    if any(w in t for w in ["cable", "wire", "fibre", "fiber", "insulation", "concentricity", "ovality", "cross-section", "cross section"]):
        return "cable_wire"

    if any(w in t for w in ["spring", "springs", "coil", "pitch", "free length"]):
        return "spring"

    if any(w in t for w in ["rubber", "seal", "seals", "o-ring", "oring", "gasket", "rubber profile", "rubber profiles", "extrusion"]):
        return "rubber_seal"

    if any(w in t for w in ["cutting tool", "cutting tools", "drill", "drills", "reamer", "reamers", "end mill", "end mills", "tool room", "toolroom"]):
        return "cutting_tool"

    if any(w in t for w in ["small part", "small parts", "precision part", "precision parts", "fastener", "fasteners", "gear", "gears", "shaft", "shop floor"]):
        return "small_parts"

    return None


def _latest_requirement_category_from_user_history(history: str = "") -> str | None:
    latest = None

    for line in _user_history_text(history).splitlines():
        category = _detect_requirement_category(line)
        if category:
            latest = category

    return latest


def _current_message_has_new_category(user_input: str) -> bool:
    return bool(_detect_requirement_category(user_input or ""))


def _is_post_recommendation_action(user_input: str) -> bool:
    return bool(_POST_RECOMMENDATION_ACTION_RE.search(user_input or ""))


def _is_stale_workflow_click_after_recommendation(user_input: str, history: str) -> bool:
    if not _history_has_final_recommendation(history):
        return False

    if _START_AGAIN_RE.search(user_input or ""):
        return False

    if _current_message_has_new_category(user_input):
        return False

    if _is_post_recommendation_action(user_input):
        return False

    return bool(_FREQUENCY_OR_STALE_DETAIL_RE.search(user_input or ""))


# ---------------------------------------------------------------------------
# Context building
# ---------------------------------------------------------------------------

def _guided_selection_context(category: str | None = None) -> str:
    base = [
        "[GUIDED MACHINE SELECTION CONTEXT]",
        "The user is trying to choose the right SIPCON machine.",
        "Use this only as supporting context. The deterministic workflow_router controls the sequence.",
        "Do not say the information is unavailable.",
        "Ask one natural requirement question at a time if the requirement is not clear.",
        "Do not show the full catalogue again unless the user explicitly asks for all machines.",
        "After enough detail is available, recommend only 1–3 machines.",
    ]

    if category and category in _CATEGORY_TO_PRODUCTS:
        products = _CATEGORY_TO_PRODUCTS[category]
        base.append(f"Detected current requirement category: {category}.")
        base.append("Likely suitable SIPCON machines: " + ", ".join(products) + ".")

        try:
            from app.models import _PRODUCT_INFO

            for product in products:
                info = _PRODUCT_INFO.get(product)
                if info:
                    base.append(
                        f"Product: {product}\n"
                        f"Description: {info.get('description', '')}\n"
                        f"Key Applications: {', '.join(info.get('applications', []))}"
                    )
        except Exception:
            pass

    return "\n".join(base)


def _post_recommendation_context(history: str = "") -> str:
    products = _recommended_products_from_history(history)

    if not products:
        products = ["the recommended SIPCON machines"]

    return (
        "[POST-RECOMMENDATION CONTEXT]\n"
        "A final recommendation has already been shown in this conversation.\n"
        "Do not repeat the same recommendation cards or restart category/detail/frequency questions.\n"
        "If the user clicks an old detail/frequency button, acknowledge briefly and ask the next action.\n"
        "Recommended products from latest context: " + ", ".join(products) + ".\n"
        "Next valid actions: view specs, compare, book demo, get quote, or talk to expert."
    )


def _product_catalog_context_for_query(query: str, category: str | None) -> str:
    try:
        from app.models import _PRODUCT_INFO

        query_lower = (query or "").lower()
        additions: list[str] = []

        for product_name, info in _PRODUCT_INFO.items():
            if product_name.lower() in query_lower or any(
                str(kw or "").lower() in query_lower
                for kw in info.get("keywords", [])
            ):
                additions.append(
                    f"Product: {product_name}\n"
                    f"Description: {info.get('description', '')}\n"
                    f"Key Applications: {', '.join(info.get('applications', []))}"
                )

        if not additions and category and category in _CATEGORY_TO_PRODUCTS:
            for product_name in _CATEGORY_TO_PRODUCTS[category]:
                info = _PRODUCT_INFO.get(product_name)
                if info:
                    additions.append(
                        f"Product: {product_name}\n"
                        f"Description: {info.get('description', '')}\n"
                        f"Key Applications: {', '.join(info.get('applications', []))}"
                    )

        if additions:
            return "[Product Catalog Fallback]\n" + "\n\n".join(additions)

    except Exception:
        pass

    return ""


# ---------------------------------------------------------------------------
# Query rewriter
# ---------------------------------------------------------------------------

class QueryRewriter:
    @staticmethod
    def rewrite(user_input: str, history: str) -> str:
        text = (user_input or "").strip()

        if not text:
            return text

        # After final recommendation, old button clicks should not be rewritten
        # into guided selection again. They need post-recommendation handling.
        if _is_stale_workflow_click_after_recommendation(text, history):
            products = _recommended_products_from_history(history)
            product_text = ", ".join(products) if products else "recommended SIPCON machines"
            return f"post recommendation action for {product_text}: {text}"

        # Current category always wins and resets active search context.
        category = _detect_requirement_category(text)
        if category:
            return f"guided SIPCON machine selection for {category} inspection requirement"

        # Explicit full-catalog request.
        if _FULL_CATALOG_RE.search(text):
            return "SIPCON complete machine catalogue product range"

        # Buyer-guidance query with no category.
        if _GUIDED_SELECTION_RE.search(text) and not _PROBLEM_RE.search(text):
            return (
                "guided SIPCON machine selection based on customer requirement. "
                "Ask what the customer manufactures or inspects, then ask one follow-up question."
            )

        if not history or len(history) < 20:
            return text

        exchanges = _extract_last_n_exchanges(history, n=4)
        if not exchanges:
            return text

        previous_user_msg = exchanges[-2][0] if len(exchanges) >= 2 else ""
        query_lower = text.lower()

        # Pronoun / vague follow-up resolution.
        if _FOLLOWUP_RE.search(text) and previous_user_msg and previous_user_msg.lower() != query_lower:
            return f"{previous_user_msg} — {text}"

        # Problem report: inject most recent machine name from history if missing.
        if _PROBLEM_RE.search(text):
            machine = _extract_machine_from_history(history)
            if machine and machine.lower() not in query_lower:
                return f"{machine} — {text}"

        return text


# ---------------------------------------------------------------------------
# Source router
# ---------------------------------------------------------------------------

class SourceRouter:
    @staticmethod
    def route(intent: str, confidence: float) -> str:
        intent_upper = (intent or "").upper()

        if intent_upper in {"GREETING", "SMALLTALK"}:
            return "DIRECT_LLM"

        return "RAG"


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class AgenticEngine:
    def __init__(self):
        self.rewriter = QueryRewriter()
        self.router = SourceRouter()

    def process_query(
        self,
        user_input: str,
        history: str,
        intent: str,
        entities: ExtractedEntities,
    ) -> Dict[str, Any]:
        text = (user_input or "").strip()

        search_query = self.rewriter.rewrite(text, history)
        route = self.router.route(intent, 1.0)

        context = ""
        sources: list[dict] = []

        if route == "RAG":
            try:
                rag_results = rag_service.search(search_query)
            except Exception:
                rag_results = []

            if rag_results:
                context = "\n".join([str(r.get("content", "")) for r in rag_results if r.get("content")])

                for result in rag_results:
                    sources.append({
                        "content": result.get("content", ""),
                        "metadata": result.get("metadata") or {},
                        "filename": result.get("filename", "Machine Model"),
                    })

        category = _detect_requirement_category(text)
        final_recommendation_seen = _history_has_final_recommendation(history)
        stale_click = _is_stale_workflow_click_after_recommendation(text, history)

        # Post-recommendation context wins over old guided enrichment.
        if stale_click or (final_recommendation_seen and _is_post_recommendation_action(text)):
            post_context = _post_recommendation_context(history)
            context = (context + "\n\n" if context else "") + post_context

        # Guided enrichment only when current message starts/changes the guided flow.
        elif (
            (intent == "machine_selection")
            or _GUIDED_SELECTION_RE.search(text)
            or category
        ):
            # Do not restart guided selection after final recommendation unless
            # the user gives a new category or explicitly starts again.
            if (
                not final_recommendation_seen
                or category
                or _START_AGAIN_RE.search(text)
            ):
                guided_context = _guided_selection_context(category)
                context = (context + "\n\n" if context else "") + guided_context

        # Product catalogue fallback enrichment.
        catalog_context = _product_catalog_context_for_query(search_query or text, category)
        if catalog_context:
            context = (context + "\n\n" if context else "") + catalog_context

        # Entity enrichment.
        if getattr(entities, "use_case", None):
            context += f"\n\nUser's stated use case: {entities.use_case}"

        if getattr(entities, "industry", None):
            context += f"\nUser's industry/category: {entities.industry}"

        # History context block.
        if history and len(history) > 50:
            exchanges = _extract_last_n_exchanges(history, n=4)
            history_summary = _build_history_summary(exchanges)

            if history_summary:
                context = (
                    "[CONVERSATION CONTEXT — use this to maintain continuity]\n"
                    f"{history_summary}\n\n"
                    "[KNOWLEDGE BASE / ROUTING CONTEXT]\n"
                    + (context or "")
                )

        return {
            "search_query": search_query,
            "route": route,
            "context": context,
            "sources": sources,
            "metadata": {
                "detected_category": category,
                "final_recommendation_seen": final_recommendation_seen,
                "stale_workflow_click": stale_click,
                "recommended_products": _recommended_products_from_history(history) if final_recommendation_seen else [],
            },
        }


agentic_engine = AgenticEngine()