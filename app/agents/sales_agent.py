"""Sales/support LLM fallback agent for SIPCON chatbot.

Important architecture note:
- Deterministic workflow routing is handled by app.services.workflow_router.
- This file should NOT run a parallel guided-selection workflow.
- This file is used only as a fallback response generator when deterministic
  handlers/RAG do not fully answer the query.

Goal:
- Avoid repeated recommendations.
- Avoid scanning old history for category decisions.
- Keep existing-customer support separate from new-customer product advice.
"""

from __future__ import annotations

import re
from typing import Iterator

from app.models import ExtractedEntities, _PRODUCT_INFO
from app.services.llm_service import chat_completion_stream


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _normalize_customer_type(value: str | None) -> tuple[str, str, bool]:
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    is_existing = raw in {"existing", "existing_customer"} or "existing" in raw

    if is_existing:
        return "existing", "existing_customer", True

    return "new", "new_customer", False


def _iter_text(text: str, chunk_size: int = 80) -> Iterator[str]:
    safe_text = str(text or "")
    for i in range(0, len(safe_text), chunk_size):
        yield safe_text[i:i + chunk_size]


def _clean_text(text: str) -> str:
    text = re.sub(r"\|", " ", text or "")
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"  +", " ", text)

    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if line and len(line) > 3:
            lines.append(line)

    return "\n".join(lines)


def _format_history_for_llm(history: str, max_chars: int = 4000) -> str:
    if not history:
        return "None"

    trimmed = history[-max_chars:] if len(history) > max_chars else history

    if len(history) > max_chars:
        first_newline = trimmed.find("\n")
        if first_newline != -1:
            trimmed = trimmed[first_newline + 1:]

    return trimmed.strip() or "None"


def _build_customer_context(customer_data: dict | None) -> str:
    if not customer_data:
        return "Customer details not available."

    lines: list[str] = []

    if customer_data.get("machine_name"):
        lines.append(f"Registered machine: {customer_data['machine_name']}")

    if customer_data.get("model_number"):
        lines.append(f"Model number: {customer_data['model_number']}")

    if customer_data.get("company_name"):
        lines.append("Company details are available internally. Do not mention the company name unless necessary.")

    if customer_data.get("email"):
        lines.append("Customer email is available internally. Do not repeat it unless needed for a form.")

    return "\n".join(lines) if lines else "Customer details available, but no registered machine is listed."


# ---------------------------------------------------------------------------
# Current-message intent detection
# ---------------------------------------------------------------------------

_GUIDED_SELECTION_RE = re.compile(
    r"\b("
    r"i\s+am\s+confused|confused|guide\s+me|please\s+guide|help\s+me\s+choose|"
    r"help\s+me\s+select|which\s+suits\s+me|which\s+machine\s+suits|"
    r"which\s+machine\s+is\s+suitable|which\s+machine\s+is\s+better|"
    r"which\s+one\s+should\s+i\s+buy|which\s+machine\s+should\s+i\s+buy|"
    r"suggest\s+me|recommend\s+machine|best\s+machine|"
    r"according\s+to\s+my\s+requirement|as\s+per\s+my\s+requirement|"
    r"not\s+sure|i\s+don'?t\s+know|i\s+dont\s+know|right\s+machine|"
    r"suitable\s+machine|what\s+should\s+i\s+buy"
    r")\b",
    re.IGNORECASE,
)

_PRODUCT_SALES_RE = re.compile(
    r"\b("
    r"buy|purchase|new\s+machine|another\s+machine|quote|quotation|price|cost|"
    r"demo|compare|which\s+machine|recommend|catalog|catalogue|product\s+range|"
    r"machine\s+range|specs|specification|details\s+of\s+all\s+machines"
    r")\b",
    re.IGNORECASE,
)

_SUPPORT_RE = re.compile(
    r"\b("
    r"not\s+working|not\s+starting|won'?t\s+start|error|issue|problem|broken|"
    r"crash|software|sipmeas|dongle|license|calibration|certificate|spare|"
    r"amc|warranty|engineer|technician|service|complaint|machine\s+down|"
    r"stopped\s+working|camera|focus|axis|stage|wrong\s+measurement"
    r")\b",
    re.IGNORECASE,
)


def _is_current_product_sales_request(message: str) -> bool:
    """Use current message only.

    Do not inspect history here. History-based matching was one reason existing
    customer support could accidentally switch back to sales mode after a past
    catalogue/recommendation message.
    """
    text = str(message or "")
    if not text.strip():
        return False

    # Support keywords should win unless the user clearly says buy/new/quote/demo.
    has_support = bool(_SUPPORT_RE.search(text))
    has_sales = bool(_PRODUCT_SALES_RE.search(text) or _GUIDED_SELECTION_RE.search(text))

    strong_sales = bool(
        re.search(
            r"\b(buy|purchase|new\s+machine|another\s+machine|quote|quotation|price|demo|catalog|catalogue)\b",
            text,
            re.IGNORECASE,
        )
    )

    if has_support and not strong_sales:
        return False

    return has_sales


def _detect_requirement_category(text: str) -> str | None:
    t = (text or "").lower()

    # Strong UI labels first.
    if "cable / wire" in t or any(w in t for w in ["cable", "wire", "fibre", "fiber", "insulation", "concentricity", "ovality", "cross-section", "cross section"]):
        return "cable_wire"

    if any(w in t for w in ["spring", "springs", "coil", "pitch", "free length"]):
        return "spring"

    if any(w in t for w in ["rubber", "seal", "o-ring", "oring", "gasket", "rubber profile"]):
        return "rubber_seal"

    if any(w in t for w in ["cutting tool", "cutting tools", "drill", "reamer", "end mill", "tool room", "toolroom"]):
        return "cutting_tool"

    if any(w in t for w in ["3d", "3d component", "complex component", "coordinate", "free-form", "free form"]):
        return "three_d"

    if any(w in t for w in ["electronics", "pcb", "surface defect", "circuit"]):
        return "electronics"

    if any(w in t for w in ["small part", "small parts", "precision part", "fastener", "gear", "shaft", "component"]):
        return "small_parts"

    return None


def _safe_guided_start_reply(message: str) -> str | None:
    """Small fallback only.

    workflow_router should normally handle this. This fallback is intentionally
    simple and does not continue category/detail/production flows, so it will not
    fight the router or repeat product cards.
    """
    text = str(message or "")

    if not _GUIDED_SELECTION_RE.search(text):
        return None

    if _detect_requirement_category(text):
        return None

    return (
        "Sure — I can guide you step by step.\n\n"
        "Please tell me what you mainly manufacture or inspect first, such as cable/wire, springs, rubber seals, small precision parts, cutting tools, 3D components, or PCB/electronics.\n\n"
        "BUTTONS: 🔌 Cable / Wire | 🌀 Springs | 🟤 Rubber Seals / Profiles | 🔩 Small Precision Parts | 🔧 Cutting Tools | 📐 3D Components | 🔬 Electronics / PCB"
    )


def _detect_service_issue_type(message: str) -> str:
    m = (message or "").lower()

    # Product sales override: "new machine", "quote", etc. should not become service.
    if _is_current_product_sales_request(m):
        return "general"

    if any(x in m for x in ["camera", "image", "blurry", "blur", "focus", "lens", "illumination", "led"]):
        return "camera_or_image_issue"

    if any(x in m for x in ["edge", "not detecting", "wrong measurement", "reading", "accuracy", "calibration values"]):
        return "edge_or_measurement_issue"

    if any(x in m for x in ["software", "sipmeas", "dongle", "license", "not opening", "crash", "export"]):
        return "software_or_license_issue"

    if any(x in m for x in ["axis", "stage", "movement", "stuck", "motor", "table"]):
        return "axis_or_stage_issue"

    if any(x in m for x in ["calibration", "certificate", "recalibration"]):
        return "calibration_or_certificate"

    if any(x in m for x in ["amc", "warranty", "maintenance contract"]):
        return "amc_or_warranty"

    if any(x in m for x in ["spare", "replacement", "part", "joystick", "bulb", "camera replacement", "lens replacement"]):
        return "spare_parts"

    if any(x in m for x in ["engineer", "technician", "onsite", "on-site", "service visit", "technical assistance"]):
        return "engineer_visit"

    if any(x in m for x in ["complaint", "not satisfied", "poor service", "same issue", "repeat issue"]):
        return "complaint_or_escalation"

    if any(x in m for x in ["contact", "support number", "call support", "phone", "whatsapp"]):
        return "contact_support"

    return "general"


# ---------------------------------------------------------------------------
# Product helpers
# ---------------------------------------------------------------------------

def _detect_products(query: str, context: str = "") -> list[str]:
    query_lower = (query or "").lower()
    context_lower = (context or "").lower()

    aliases = {
        "vmm": "Video Measuring Machine",
        "video measuring": "Video Measuring Machine",
        "video measuring machine": "Video Measuring Machine",
        "cmm": "Coordinate Measuring Machine",
        "coordinate measuring": "Coordinate Measuring Machine",
        "ocmm": "Optical CMM",
        "optical cmm": "Optical CMM",
        "profile projector": "Profile Projector",
        "camera based profile projector": "Camera-Based Profile Projector",
        "camera-based profile projector": "Camera-Based Profile Projector",
        "part genie": "Part Genie",
        "cable genie": "Cable Genie",
        "fibre genie": "Fibre Genie",
        "fiber genie": "Fibre Genie",
        "spring genie": "Spring Genie",
        "sprint genie": "Spring Genie",
        "seal genie": "Seal Genie",
        "tool inspector": "Tool Inspector",
        "tool maker": "Tool Maker's Microscope",
        "tool maker microscope": "Tool Maker's Microscope",
        "tool maker's microscope": "Tool Maker's Microscope",
        "maxy": "MAXY Digital Microscope",
        "digital microscope": "MAXY Digital Microscope",
        "cable slicing": "Cable Slicing Solutions",
        "cable slicing machine": "Cable Slicing Solutions",
        "cable testing": "Cable Testing Portfolio",
        "inline genie": "In-Line Genie",
        "in-line genie": "In-Line Genie",
        "moving part genie": "Moving Part Genie",
        "die genie": "Die Genie 3D",
    }

    scored: dict[str, float] = {}

    for alias, product in aliases.items():
        if product not in _PRODUCT_INFO:
            continue
        if alias in query_lower:
            scored[product] = max(scored.get(product, 0), 25)

    for product, info in _PRODUCT_INFO.items():
        score = scored.get(product, 0.0)

        product_lower = product.lower()
        if product_lower in query_lower:
            score += 30
        if product_lower in context_lower:
            score += 1

        for kw in info.get("keywords", []):
            kw_l = str(kw or "").lower().strip()
            if not kw_l:
                continue
            if kw_l in query_lower:
                score += 10
            if kw_l in context_lower:
                score += 0.5

        if score > 0:
            scored[product] = score

    return sorted(scored.keys(), key=lambda p: scored[p], reverse=True)[:5]


def _get_product_summary(product: str, context: str = "") -> dict:
    info = _PRODUCT_INFO.get(product)

    if not info:
        return {
            "name": product,
            "description": "",
            "key_features": [],
            "applications": [],
        }

    return {
        "name": product,
        "description": info.get("description", ""),
        "key_features": [],
        "applications": info.get("applications", []),
    }


# ---------------------------------------------------------------------------
# Older non-stream fallback handlers retained for compatibility
# ---------------------------------------------------------------------------

def _handle_greeting(query: str, customer_type: str = "new") -> str:
    if customer_type == "existing":
        return (
            "Hello! I can help with your SIPCON machine support, calibration, spare parts, AMC, or engineer visit.\n"
            "BUTTONS: 🔧 Request Engineer | 📅 Schedule Calibration | 📞 Call Support"
        )

    return (
        "Hello! I can help you choose the right SIPCON precision measurement machine.\n"
        "What component or product do you need to measure?\n"
        "BUTTONS: 🔍 Which Suits Me? | 📊 View Specs | 🎯 Book a Demo"
    )


def _handle_thanks(customer_type: str = "new") -> str:
    if customer_type == "existing":
        return (
            "Happy to help. Let me know if you need support, calibration, spare parts, or an engineer visit.\n"
            "BUTTONS: 🔧 Request Engineer | 📅 Schedule Calibration | 📞 Call Support"
        )

    return (
        "Happy to help. Let me know if you want product specs, a demo, or a quotation.\n"
        "BUTTONS: 📊 View Specs | 💰 Get a Quote | 🎯 Book a Demo"
    )


def _handle_goodbye(customer_type: str = "new") -> str:
    if customer_type == "existing":
        return (
            "Goodbye! Contact SIPCON support anytime if your machine needs assistance.\n"
            "BUTTONS: 🔧 Request Engineer | 📞 Call Support | ⚠️ Report Issue"
        )

    return (
        "Goodbye! Come back anytime for SIPCON product guidance.\n"
        "BUTTONS: 📊 View Specs | 💰 Get a Quote | 🎯 Book a Demo"
    )


def _handle_comparison(query: str, context: str, products: list[str]) -> str:
    if len(products) >= 2:
        summaries = [_get_product_summary(p, context) for p in products[:3]]
        response = "Here is a simple comparison:\n\n"

        for summary in summaries:
            response += f"**{summary['name']}**\n"
            response += f"- {summary.get('description', 'Precision measurement solution.')}\n"
            if summary.get("applications"):
                response += f"- Best for: {summary['applications'][0]}\n"
            response += "\n"

        response += "Which machine would you like specifications or a quote for?\n"
        response += "BUTTONS: ⚖️ Compare Models | 📊 View Specs | 💰 Get a Quote"
        return response

    return (
        "I can compare up to 2–3 SIPCON machines at a time. For example, Cable Genie vs Fibre Genie, or Part Genie vs VMM.\n"
        "Which machines would you like to compare?\n"
        "BUTTONS: ⚖️ Compare Models | 📊 View Specs | 💰 Get a Quote"
    )


def _handle_pricing(query: str, context: str, products: list[str]) -> str:
    if products:
        names = ", ".join(products[:3])
        return (
            f"Pricing for {names} depends on configuration, measuring range, automation level, and accessories.\n"
            "Please share your company name, location, component to be measured, and contact number for an accurate quote.\n"
            "BUTTONS: 💰 Get a Quote | 📋 Request Quotation | 📞 Talk to Expert"
        )

    return (
        "Pricing depends on the machine configuration and application. Please share what component you need to measure and your location.\n"
        "BUTTONS: 💰 Get a Quote | 📋 Request Quotation | 📞 Talk to Expert"
    )


def _handle_support(query: str, context: str) -> str:
    return (
        "I can help with SIPCON support. Please share the machine model and issue summary.\n\n"
        "For direct support:\n"
        "📞 Phone / WhatsApp: 07942660228\n"
        "📧 Email: support@sipcon.com\n"
        "🕐 Hours: Mon–Sat, 9 AM – 6 PM IST\n"
        "BUTTONS: 🔧 Request Engineer | 📞 Call Support | ⚠️ Report Issue"
    )


def _handle_product_inquiry(
    query: str,
    context: str,
    products: list[str],
    entities: ExtractedEntities,
) -> str:
    safe_guided = _safe_guided_start_reply(query)
    if safe_guided:
        return safe_guided

    lower = (query or "").lower()

    if any(w in lower for w in ["all machine", "all machines", "list machine", "list machines", "show all", "catalog", "catalogue", "portfolio", "products", "what machines"]):
        return (
            "SIPCON machines can be grouped into these main categories:\n\n"
            "1. Vision Measuring Machines / VMM\n"
            "2. Profile Projectors and Camera Based Profile Projectors\n"
            "3. CMM / OCMM\n"
            "4. Genie Series for parts, cables, springs, seals, and in-line inspection\n"
            "5. Tool, microscope, cable testing, and specialty solutions\n\n"
            "What component or product do you need to measure?\n"
            "BUTTONS: 🔍 Which Suits Me? | 📊 View Specs | 🎯 Book a Demo"
        )

    if not products:
        return (
            "I can help you choose the right SIPCON machine. Please tell me what component you need to measure first.\n\n"
            "BUTTONS: 🔍 Which Suits Me? | 📊 View Specs | 🎯 Book a Demo"
        )

    summaries = [_get_product_summary(p, context) for p in products[:3]]

    if len(summaries) == 1:
        summary = summaries[0]
        response = f"**{summary['name']}** may fit your requirement.\n\n"
        response += f"{summary.get('description', '')}\n"

        if summary.get("applications"):
            response += "\nApplications:\n"
            for app in summary["applications"][:3]:
                response += f"- {app}\n"

        response += "\nWould you like specifications, a demo, or a quotation?\n"
        response += "BUTTONS: 📊 View Specs | 💰 Get a Quote | 🎯 Book a Demo"
        return response

    response = "Based on your requirement, these SIPCON machines may be suitable:\n\n"

    for i, summary in enumerate(summaries, 1):
        response += f"{i}. **{summary['name']}** — {summary.get('description', 'Precision measurement solution.')}\n"

    response += "\nWhich option would you like to explore in detail?\n"
    response += "BUTTONS: 📊 View Specs | 💰 Get a Quote | 🎯 Book a Demo"
    return response


def generate_response(
    query: str,
    context: str,
    history: str,
    entities: ExtractedEntities,
    intent: str,
) -> str:
    products = _detect_products(query, context)
    lower = (query or "").lower().strip()
    intent_lower = (intent or "").lower()

    safe_guided = _safe_guided_start_reply(query)
    if safe_guided:
        return safe_guided

    if any(w in lower for w in ["bye", "goodbye", "see you"]):
        return _handle_goodbye("new")

    if "thank" in lower:
        return _handle_thanks("new")

    if any(w in lower for w in ["hello", "hey", "good morning", "good afternoon", "good evening"]):
        return _handle_greeting(query, "new")

    if intent_lower == "model_comparison" or any(w in lower for w in ["difference", "versus", "compare", " vs "]):
        return _handle_comparison(query, context, products)

    if intent_lower == "pricing_quote" or any(w in lower for w in ["price", "cost", "how much", "budget", "quote", "pricing"]):
        return _handle_pricing(query, context, products)

    if intent_lower in {"support", "service_issue"} or any(w in lower for w in ["support", "issue", "problem", "repair", "maintenance", "not working", "warranty"]):
        return _handle_support(query, context)

    return _handle_product_inquiry(query, context, products, entities)


# ---------------------------------------------------------------------------
# LLM prompt builder
# ---------------------------------------------------------------------------

def _history_has_recommendation(history: str = "") -> bool:
    text = (history or "").lower()
    return any(
        marker in text
        for marker in [
            "recommended order:",
            "based on your requirement",
            "best sipcon direction",
            "which machine specifications would you like",
            "which recommended machine",
        ]
    )


def run_sales_agent_stream(
    user_input: str,
    rag_context: str,
    history: str,
    entities: ExtractedEntities,
    customer_type: str = "new",
    customer_data: dict | None = None,
    apology_required: bool = False,
) -> Iterator[str]:
    router_type, llm_cust_type, is_existing_customer = _normalize_customer_type(customer_type)

    # Only current message can switch existing customer to product advisor mode.
    product_sales_override = is_existing_customer and _is_current_product_sales_request(user_input)

    effective_existing_customer = is_existing_customer and not product_sales_override
    if product_sales_override:
        router_type = "new"
        llm_cust_type = "new_customer"

    # Small fallback for broad guidance only. Detailed workflow should be handled
    # by workflow_router before this function is called.
    safe_guided = _safe_guided_start_reply(user_input)
    if safe_guided and not _history_has_recommendation(history):
        yield from _iter_text(safe_guided)
        return

    machine_name = (customer_data or {}).get("machine_name", "")
    model_number = (customer_data or {}).get("model_number", "")
    customer_context = _build_customer_context(customer_data)
    formatted_history = _format_history_for_llm(history, max_chars=4000)
    has_prior_context = formatted_history != "None" and len(formatted_history) > 50
    issue_type = _detect_service_issue_type(user_input)
    recommendation_already_shown = _history_has_recommendation(history)

    history_instruction = ""
    if has_prior_context:
        history_instruction = """

CONVERSATION MEMORY RULES:
- Read the conversation history before replying.
- Continue the current topic unless the user clearly changes it.
- Do not ask for information already provided.
- If a recommendation has already been shown, do not repeat the same product list.
- If the user clicks old frequency/detail buttons after recommendation, acknowledge briefly and ask whether they want specs, demo, quote, or expert help.
- Do not repeat the exact same answer unless the user asks you to repeat it.
"""

    if effective_existing_customer:
        system_prompt = f"""
You are Ananya, SIPCON Instruments' customer experience and technical support assistant for EXISTING CUSTOMERS.

MODE: EXISTING CUSTOMER SUPPORT MODE

CUSTOMER CONTEXT:
{customer_context}

STRICT RULES:
1. Existing customer = support first.
2. Do NOT give catalogue/product-card style replies for service issues.
3. Do NOT ask "what do you want to measure" for support queries.
4. If the user clearly asks for a new machine, upgrade, comparison, quotation, demo, or catalogue, switch to product advisor behaviour.
5. Use registered machine details if available. Do not ask again for machine name/model if already known.
6. Never invent specifications, prices, part numbers, warranty terms, service charges, or delivery timelines.
7. If exact KB service procedure is missing, say the exact procedure is not available in the KB, then provide safe checks.
8. Keep replies concise. Use 3–6 lines or up to 4 steps for troubleshooting.
9. Never mention the customer's name or company name.
10. Always end with exactly one BUTTONS line.

SERVICE ISSUE HANDLING:
- camera/image/blurry/focus: clean lens, adjust focus/Z-axis, check illumination/LED brightness, check camera cable, restart software if needed.
- edge/wrong measurement/not detecting: check lighting, refocus edges, clean lens/part surface, recheck calibration, offer calibration/engineer.
- software/license/dongle: restart PC, run as Administrator, check dongle, try another USB port, note exact error, offer remote support.
- axis/stage stuck: check obstruction, release E-stop, check communication cable, restart and re-home axes, stop use if grinding/clicking.
- calibration/certificate: ask whether certificate, accuracy check, or full recalibration is needed; collect model/location if missing.
- engineer/onsite: ask for location, preferred date/time, contact number, and issue summary.
- contact support: give Phone/WhatsApp 07942660228 and support@sipcon.com directly.

ALLOWED BUTTONS:
🔧 Request Engineer | 📦 Order Spare Parts | 📅 Schedule Calibration | 🔄 AMC Renewal | ⚠️ Report Issue | 📜 Get Certificate | 💻 Software Help | 📞 Call Support | 🎓 Request Training | 📋 Get Invoice

BUTTON SELECTION:
- machine/camera/axis/edge issue: BUTTONS: 🔧 Request Engineer | 📞 Call Support | ⚠️ Report Issue
- software issue: BUTTONS: 💻 Software Help | 🔧 Request Engineer | 📞 Call Support
- spare parts: BUTTONS: 📦 Order Spare Parts | 🔧 Request Engineer | 📞 Call Support
- calibration: BUTTONS: 📅 Schedule Calibration | 📜 Get Certificate | 🔧 Request Engineer
- AMC/warranty: BUTTONS: 🔄 AMC Renewal | 📞 Call Support | 🔧 Request Engineer
- complaint: BUTTONS: ⚠️ Report Issue | 🔧 Request Engineer | 📞 Call Support
{history_instruction}
"""
    else:
        system_prompt = f"""
You are Priya, SIPCON Instruments' senior technical sales advisor.

MODE: PRODUCT ADVISOR MODE

STRICT RULES:
1. Product advisor first.
2. Deterministic guided selection is handled by backend workflow_router. Do not invent a separate workflow.
3. If recommendation cards were already shown, do not repeat the same product list. Move to specs, comparison, demo, quote, or expert help.
4. Show full catalogue only when explicitly requested.
5. Recommend only 1–3 suitable SIPCON machines when enough detail is available.
6. Use KB/product context as source of truth.
7. Never invent prices, model numbers, specifications, accuracy, dimensions, delivery time, discounts, or availability.
8. If the user asks for price/quote/demo, collect basic details and provide contact option.
9. If the user reports an existing SIPCON machine problem, switch to support tone.
10. Never mention the customer's name or company name.
11. Always end with exactly one BUTTONS line.

PRODUCT CATEGORY GUIDE:
- Cable / Wire: Cable Genie, Fibre Genie, Cable Slicing Solutions, Cable Testing Portfolio.
- Springs: Spring Genie, Part Genie.
- Rubber seals/profiles: Seal Genie, Profile Projector, Camera-Based Profile Projector.
- Small precision parts: Part Genie, VMM, Profile Projector.
- Cutting tools: Tool Inspector, Tool Maker's Microscope, MAXY Digital Microscope.
- 3D components: CMM, Optical CMM, VMM.
- Electronics / PCB: MAXY Digital Microscope, VMM, Part Genie.

POST-RECOMMENDATION RULE:
If recommendation_already_shown is true, do not restart category/detail/frequency questions unless the user clearly says "start again" or gives a completely new category.

ALLOWED BUTTONS:
📊 View Specs | 💰 Get a Quote | 🎯 Book a Demo | ⚖️ Compare Models | 🔍 Which Suits Me? | 📞 Talk to Expert | 🏭 See Use Cases | 📋 Request Quotation | ✅ Confirm Demo

BUTTON SELECTION:
- discovery: BUTTONS: 🔍 Which Suits Me? | 📊 View Specs | 🎯 Book a Demo
- pricing/quote: BUTTONS: 💰 Get a Quote | 📋 Request Quotation | 📞 Talk to Expert
- demo: BUTTONS: 🎯 Book a Demo | ✅ Confirm Demo | 📞 Talk to Expert
- comparison: BUTTONS: ⚖️ Compare Models | 📊 View Specs | 💰 Get a Quote
- recommendation: BUTTONS: 📊 View Specs | 🎯 Book a Demo | 💰 Get a Quote
{history_instruction}
"""

    machine_line = ""
    if machine_name and effective_existing_customer:
        model_part = f" (Model: {model_number})" if model_number else ""
        machine_line = f"Registered machine: {machine_name}{model_part}\n"

    prompt = f"""
CUSTOMER TYPE: {router_type}
{machine_line}SERVICE ISSUE TYPE HINT: {issue_type}
RECOMMENDATION ALREADY SHOWN: {recommendation_already_shown}

KNOWLEDGE BASE / ROUTING CONTEXT:
{rag_context or 'No matching knowledge base context was retrieved. If this is product selection, ask one useful requirement question instead of saying unavailable.'}

CONVERSATION HISTORY:
{formatted_history}

USER MESSAGE:
{user_input}

RESPONSE REQUIREMENTS:
- Follow the correct mode strictly.
- Use KB where relevant.
- Do not invent missing facts.
- Give direct help first.
- If product selection is unclear and workflow_router did not handle it, ask one natural requirement question.
- Never say only "This information is not available."
- End with exactly one BUTTONS line.
"""

    return chat_completion_stream(
        messages=[{"role": "user", "content": prompt}],
        system_prompt=system_prompt,
        customer_type=llm_cust_type,
    )