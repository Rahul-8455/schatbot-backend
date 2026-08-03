"""WebSocket chat router — fixed version.

CHANGES FROM ORIGINAL:
======================

FIX 1 — WorkflowState cleared when chat history is cleared (BUG 2)
-------------------------------------------------------------------
When a user clicks "Clear Chat", chat.py cleared conversation_history and
the DB, but the WorkflowState (stored in orchestration_handler._workflow_states)
was left intact. So the very next message would hit the post-recommendation
lock or mid-flow stage immediately.
Added: clear_workflow_state() import and call inside the clear_history action.

FIX 2 — "expert" form type no longer silently maps to "quote" (BUG 5)
-----------------------------------------------------------------------
_safe_form_type() mapped "expert" → "quote" which opened the price form
instead of a contact/callback form. "expert" is now passed through as-is.
The LeadForm component must support "expert" as a form type (or map it
server-side to "contact" — whichever your frontend expects).

FIX 3 — "Show all machines" now returns product cards instead of plain text
---------------------------------------------------------------------------
detect_show_all_machines() intercepts phrases like "show all machines",
"list products", "show machines" etc. and sends back the full product card
payload directly, bypassing the LLM which was returning plain text lists.

Everything else in this file is unchanged from the working version.
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from app.core.ws_manager import manager
from app.models import ChatRequest, ChatResponse
from app.database import save_message, get_history, get_customer_by_email, clear_history
from app.services.rag_services import detect_urgency, detect_show_all_machines   # FIX 3: added detect_show_all_machines
import json
import re
import asyncio
import logging
from app.services.orchestration_handler import (
    handle_message_with_orchestration,
    clear_workflow_state,    # FIX 1: import the new helper
    _session_key,            # FIX 1: reuse same key builder so we clear the right entry
)

router = APIRouter(prefix="/chat", tags=["chat"])

_SUPPORTED_LEAD_FORMS = {
    "quote", "demo", "spare_parts", "engineer", "calibration",
    "certificate", "amc", "complaint", "expert", "default",  # FIX 2: added "expert"
}

def _safe_form_type(form_type: str | None) -> str | None:
    """Map router form types to LeadForm-supported types."""
    if not form_type:
        return None
    clean = str(form_type).strip().lower()
    # FIX 2: removed the "expert" → "quote" mis-mapping.
    # "expert" now passes through so the correct callback form opens.
    if clean in _SUPPORTED_LEAD_FORMS:
        return clean
    return "quote"


MAX_HISTORY_CHARS  = 8000
MAX_MESSAGE_LENGTH = 2000

try:
    from app.config import get_settings as _gs
    _MAX_RETRIES_BEFORE_ESCALATE: int = int(getattr(_gs(), "max_retries_before_escalate", 3))
except Exception:
    _MAX_RETRIES_BEFORE_ESCALATE = 3

# ── Problem / apology signal detection ────────────────────────────────────────
_APOLOGY_TRIGGER_RE = re.compile(
    r"\b(not working|not start|won'?t start|error|issue|problem|broken|crash|"
    r"not open|freezing|not respond|calibrat|wrong result|inaccurate|complaint|"
    r"unhappy|not satisfied|poor service|same issue|escalat|dissatisfied|"
    r"urgent|spare part|part broke|amc|warranty expired|not delivered|"
    r"machine down|stopped working|production stop|dongle|license)\b",
    re.IGNORECASE,
)


def _needs_apology(message: str) -> bool:
    return bool(_APOLOGY_TRIGGER_RE.search(message))


_RETRY_STOP_WORDS = frozenset({
    "i", "my", "the", "a", "an", "is", "it", "and", "or", "but",
    "have", "has", "in", "on", "at", "to", "for", "of", "with",
    "this", "that", "still", "same", "again", "also", "just", "please",
})


def _get_issue_signature(message: str) -> str:
    normalized = re.sub(r"[^\w\s]", "", message.lower())
    key_words = [
        w for w in normalized.split()
        if w not in _RETRY_STOP_WORDS and len(w) > 2
    ]
    return " ".join(sorted(key_words[:7]))


def _resolve_prefill_model(
    customer_data: dict | None = None,
    user_msg: str = "",
    explicit_product=None,
    form_type: str | None = None,
) -> str:
    customer_data = customer_data or {}

    product = ""
    if isinstance(explicit_product, str):
        product = explicit_product.strip()
    elif isinstance(explicit_product, (list, tuple)) and explicit_product:
        product = str(explicit_product[0] or "").strip()

    detected = ""
    try:
        from app.services.rag_services import _detect_machine_in_message
        detected = _detect_machine_in_message(user_msg) or ""
    except Exception:
        detected = ""

    registered = (
        customer_data.get("machine_name")
        or customer_data.get("model_number")
        or ""
    )

    if form_type in {"quote", "demo"}:
        return product or detected or registered

    return registered or product or detected


def _normalize_customer_type(value: str | None) -> str:
    raw = str(value or "new").strip().lower()
    return "existing" if "existing" in raw else "new"


def _truncate_history(history: str, max_chars: int = MAX_HISTORY_CHARS) -> str:
    if len(history) <= max_chars:
        return history
    lines   = history.split("\n")
    trimmed = []
    total   = 0
    for line in reversed(lines):
        if total + len(line) > max_chars:
            break
        trimmed.append(line)
        total += len(line) + 1
    return "\n".join(reversed(trimmed))


def _resolve_product_display_name(raw_name: str) -> str:
    from app.models import _PRODUCT_INFO

    clean = (raw_name or "").replace(".md", "").replace("-", " ").replace("_", " ").strip().lower()
    if not clean:
        return "SIPCON Machine"

    for prod_name in _PRODUCT_INFO:
        p = prod_name.lower()
        if clean == p or clean in p or p in clean:
            return prod_name

    for prod_name, info in _PRODUCT_INFO.items():
        for kw in info.get("keywords", []):
            kw_l = kw.lower().strip()
            if kw_l and (kw_l == clean or kw_l in clean or clean in kw_l):
                return prod_name

    aliases = {
        "vmm": "Video Measuring Machine",
        "video measuring machines": "Video Measuring Machine",
        "cmm": "Coordinate Measuring Machine",
        "ocmm": "Optical CMM",
        "cbpp": "Camera-Based Profile Projector",
        "spring genie": "Spring Genie",
        "sprint genie": "Spring Genie",
        "fibre cable": "Fibre Genie",
        "fiber cable": "Fibre Genie",
        "cable slicing machine": "Cable Slicing Solutions",
        "cable testing": "Cable Testing Portfolio",
    }
    return aliases.get(clean, raw_name.replace(".md", "").replace("-", " ").replace("_", " ").title())


def _build_card_from_source(source: dict, customer_type: str = "new") -> dict:
    content  = source.get("content", "")
    filename = source.get("filename", "Machine Model")
    machine_name = _resolve_product_display_name(filename)

    from app.models import _PRODUCT_INFO
    info = _PRODUCT_INFO.get(machine_name, {})

    benefit = info.get("description")
    applications = info.get("applications") or []

    if not benefit:
        lines = []
        for line in re.split(r'[.\n]', content):
            line_str = line.strip()
            if len(line_str) > 20 and "|" not in line_str and "::" not in line_str:
                clean_line = re.sub(r'[#*_`>\[\]]', '', line_str).strip()
                if clean_line:
                    lines.append(clean_line)
        benefit = lines[0] if lines else content[:120].strip()

    if benefit and len(benefit) > 150:
        benefit = benefit[:147] + "..."

    buttons = [
        {"label": "View Specs", "action": f"Tell me the full specifications of {machine_name}"},
        {"label": "Book Demo", "action": f"I want to book a demo for {machine_name}"},
        {"label": "Get Quote", "action": f"I want a quote for {machine_name}"},
    ]

    return {
        "name":        machine_name,
        "application": applications[0] if applications else "Precision Metrology",
        "benefit":     benefit or "Precision measurement solution for industrial inspection and quality control.",
        "buttons":     buttons,
    }


# ---------------------------------------------------------------------------
# FIX 3: All-products card list for "show all machines" bypass
# ---------------------------------------------------------------------------

def _get_all_product_cards() -> list[dict]:
    """Build a card payload for every known SIPCON product.
    Reads from _PRODUCT_INFO so names, descriptions and applications
    stay in sync with the rest of the codebase.
    """
    try:
        from app.models import _PRODUCT_INFO
        cards = []
        for machine_name, info in _PRODUCT_INFO.items():
            applications = info.get("applications") or []
            description  = info.get("description") or "Precision measurement solution."
            if len(description) > 150:
                description = description[:147] + "..."
            cards.append({
                "name":        machine_name,
                "application": applications[0] if applications else "Precision Metrology",
                "benefit":     description,
                "buttons": [
                    {"label": "View Specs", "action": f"Tell me the full specifications of {machine_name}"},
                    {"label": "Book Demo",  "action": f"I want to book a demo for {machine_name}"},
                    {"label": "Get Quote",  "action": f"I want a quote for {machine_name}"},
                ],
            })
        return cards
    except Exception as e:
        logging.warning(f"[CHAT] _get_all_product_cards failed: {e}")
        return []


@router.delete("/history/{email}")
async def delete_chat_history(email: str):
    try:
        await clear_history(email)
        return {"status": "ok", "message": f"History cleared for {email}"}
    except Exception as e:
        logging.error(f"Error clearing history: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear history")


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)

    user_email: str | None    = None
    session_history: str      = ""
    conversation_history: list[dict] = []
    history_loaded: bool      = False
    retry_counts: dict[str, int] = {}

    # FIX 1: track the session key so we can clear workflow state on demand.
    _current_session_key: str | None = None

    try:
        while True:
            data    = await websocket.receive_text()
            payload = json.loads(data)

            user_msg         = payload.get("message", "")
            customer_type    = payload.get("customer_type", "new")
            customer_data    = payload.get("customer_data", None)
            user_email       = (customer_data or {}).get("email")
            incoming_history = payload.get("history", [])

            action = payload.get("action")
            if action == "clear_history":
                clear_email = payload.get("email") or user_email
                if clear_email:
                    await clear_history(clear_email)
                session_history = ""
                conversation_history = []
                retry_counts.clear()
                history_loaded = False

                # FIX 1: clear the WorkflowState so the next message starts fresh
                if _current_session_key:
                    clear_workflow_state(_current_session_key)
                elif customer_data:
                    _ct = _normalize_customer_type(customer_type)
                    clear_workflow_state(_session_key(customer_data or {}, _ct))

                await manager.send_envelope(
                    "status", {"message": ""}, websocket
                )
                continue

            if not user_msg or not user_msg.strip():
                continue

            customer_type = _normalize_customer_type(customer_type)

            if _current_session_key is None and customer_data is not None:
                _current_session_key = _session_key(customer_data, customer_type)

            if user_email and not history_loaded:
                db_history = await get_history(user_email)
                if db_history:
                    conversation_history = db_history[-15:]
                    session_history = "\n".join([
                        f"{'User' if m['role'] == 'user' else 'AI'}: {m['content']}"
                        for m in db_history
                    ])
                    await manager.send_envelope(
                        "status",
                        {"message": "Welcome back!"},
                        websocket,
                    )
                history_loaded = True

            if not conversation_history and incoming_history:
                conversation_history = [
                    {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
                    for m in incoming_history
                    if isinstance(m, dict) and m.get("content")
                ][-15:]
                if conversation_history:
                    session_history = "\n".join(
                        f"{'User' if m['role'] == 'user' else 'AI'}: {m['content']}"
                        for m in conversation_history
                    )

            session_history += f"\nUser: {user_msg}"
            session_history  = _truncate_history(session_history)

            if user_email:
                await save_message(user_email, "user", user_msg)

            try:
                # ── [0] FIX 3: SHOW ALL MACHINES BYPASS ───────────────────────
                # Must come BEFORE urgency check and orchestration.
                # Intercepts: "show all machines", "list products", "show machines",
                # "display all models", "show catalog" etc.
                # Sends every product as a ui_card without calling the LLM.
                if detect_show_all_machines(user_msg):
                    intro = "Here's our full range of SIPCON precision measurement machines:"

                    # Stream the intro text
                    chunk_size = 50
                    for i in range(0, len(intro), chunk_size):
                        await manager.send_envelope(
                            "text_delta",
                            {"content": intro[i:i + chunk_size]},
                            websocket,
                        )
                        await asyncio.sleep(0.005)

                    # Send one ui_card per product
                    all_cards = _get_all_product_cards()
                    for card in all_cards:
                        await manager.send_envelope(
                            "ui_card",
                            {"data": card},
                            websocket,
                        )

                    conversation_history.append({"role": "user",      "content": user_msg})
                    conversation_history.append({"role": "assistant",  "content": intro})
                    conversation_history = conversation_history[-15:]
                    session_history += f"\nAI: {intro}"
                    session_history = _truncate_history(session_history)

                    if user_email:
                        await save_message(user_email, "assistant", intro)

                    await manager.send_envelope(
                        "done",
                        {
                            "clean_text":        intro,
                            "suggested_replies": ["Get a Quote", "Book a Demo", "Compare Products"],
                            "sources":           [],
                            "analysis": {
                                "intent":        "show_all_machines",
                                "customer_type": customer_type,
                                "entities":      {},
                                "search_query":  user_msg,
                            },
                        },
                        websocket,
                    )
                    continue  # skip the rest of the pipeline

                # ── [1] URGENCY BYPASS ─────────────────────────────────────────
                if customer_type == "existing" and detect_urgency(user_msg):
                    machine  = (customer_data or {}).get("machine_name", "your machine")
                    name     = (customer_data or {}).get("name", "")
                    greeting = f"Hi {name}! " if name else ""

                    urgency_answer = (
                        f"{greeting}I can see this is a production emergency — "
                        f"{machine} stopping your line needs immediate attention. "
                        "I'm escalating this to our support team right now.\n\n"
                        "Please complete the engineer request form below. "
                        "Our team prioritises production-down calls and will contact you as soon as possible."
                    )

                    chunk_size = 50
                    for i in range(0, len(urgency_answer), chunk_size):
                        await manager.send_envelope(
                            "text_delta",
                            {"content": urgency_answer[i:i + chunk_size]},
                            websocket,
                        )
                        await asyncio.sleep(0.005)

                    await manager.send_envelope(
                        "lead_form",
                        {
                            "formType":        "engineer",
                            "message":         "🚨 Production Emergency — complete this form to dispatch an engineer.",
                            "prefill_name":    (customer_data or {}).get("name", ""),
                            "prefill_company": (customer_data or {}).get("company_name", ""),
                            "prefill_email":   (customer_data or {}).get("email", ""),
                            "prefill_phone":   (customer_data or {}).get("phone_number", ""),
                            "prefill_model":   (customer_data or {}).get("machine_name", ""),
                        },
                        websocket,
                    )

                    conversation_history.append({"role": "user",      "content": user_msg})
                    conversation_history.append({"role": "assistant",  "content": urgency_answer})
                    conversation_history = conversation_history[-15:]
                    session_history += f"\nAI: {urgency_answer}"
                    session_history = _truncate_history(session_history)

                    if user_email:
                        await save_message(user_email, "assistant", urgency_answer)

                    await manager.send_envelope(
                        "done",
                        {
                            "clean_text":        urgency_answer,
                            "suggested_replies": [],
                            "sources":           [],
                            "analysis": {
                                "intent":        "urgency_escalation",
                                "customer_type": customer_type,
                                "entities":      {},
                                "search_query":  user_msg,
                            },
                        },
                        websocket,
                    )
                    continue

                # ── [2] RETRY ESCALATION ───────────────────────────────────────
                force_engineer_form = False
                if customer_type == "existing" and _needs_apology(user_msg):
                    sig = _get_issue_signature(user_msg)
                    retry_counts[sig] = retry_counts.get(sig, 0) + 1
                    if retry_counts[sig] >= _MAX_RETRIES_BEFORE_ESCALATE:
                        force_engineer_form = True
                        logging.info(
                            f"[CHAT] Retry threshold reached (sig='{sig}', "
                            f"count={retry_counts[sig]}) — forcing engineer form"
                        )

                # ── [3] EMPATHY PREFIX ─────────────────────────────────────────
                empathy_prefix = ""
                if customer_type == "existing" and _needs_apology(user_msg):
                    empathy_prefix = "I understand this is frustrating — let me help you sort this out. "

                # ── [4] STANDARD ORCHESTRATION ────────────────────────────────
                await manager.send_envelope("status", {"message": "Thinking..."}, websocket)

                response = await handle_message_with_orchestration(
                    user_msg,
                    customer_type=customer_type,
                    customer_data=customer_data,
                    conversation_history=conversation_history,
                )

                # ── [5] STREAM ANSWER ──────────────────────────────────────────
                full_answer = (empathy_prefix + response.answer) if empathy_prefix else response.answer

                if full_answer:
                    chunk_size = 50
                    for i in range(0, len(full_answer), chunk_size):
                        await manager.send_envelope(
                            "text_delta",
                            {"content": full_answer[i:i + chunk_size]},
                            websocket,
                        )
                        await asyncio.sleep(0.005)

                # ── [6] PRODUCT CARDS ──────────────────────────────────────────
                for source in response.sources:
                    if source.get("name") and source.get("benefit"):
                        card_data = source
                    else:
                        card_data = _build_card_from_source(source, customer_type)
                    await manager.send_envelope(
                        "ui_card",
                        {"data": card_data},
                        websocket,
                    )

                # ── [7] LEAD FORM ──────────────────────────────────────────────
                form_to_show = response.form_type
                if force_engineer_form and form_to_show not in {"engineer", "complaint"}:
                    form_to_show = "engineer"

                if form_to_show:
                    safe_form_type = _safe_form_type(form_to_show)
                    if safe_form_type and safe_form_type != "default":
                        detected_model = (
                            response.metadata.get("machine_name")
                            or response.metadata.get("product")
                        )
                        prefill_model = _resolve_prefill_model(
                            customer_data,
                            user_msg,
                            detected_model,
                            safe_form_type,
                        )

                        form_message = (
                            "We've noted this issue — please complete the form "
                            "so our team can follow up directly."
                            if force_engineer_form
                            else "Action Required: Please complete the form below."
                        )

                        await manager.send_envelope(
                            "lead_form",
                            {
                                "formType":        safe_form_type,
                                "message":         form_message,
                                "prefill_name":    (customer_data or {}).get("name", ""),
                                "prefill_company": (customer_data or {}).get("company_name", ""),
                                "prefill_email":   (customer_data or {}).get("email", ""),
                                "prefill_phone":   (customer_data or {}).get("phone_number", ""),
                                "prefill_model":   prefill_model,
                            },
                            websocket,
                        )

                # ── [8] FINALIZE ───────────────────────────────────────────────
                session_history += f"\nAI: {full_answer}"
                session_history = _truncate_history(session_history)

                conversation_history.append({"role": "user",     "content": user_msg})
                conversation_history.append({"role": "assistant", "content": full_answer})
                conversation_history = conversation_history[-15:]

                if user_email:
                    await save_message(user_email, "assistant", full_answer)

                await manager.send_envelope(
                    "done",
                    {
                        "clean_text":        response.answer,
                        "suggested_replies": [r["text"] for r in response.suggested_replies],
                        "sources":           response.sources,
                        "analysis": {
                            "intent":        response.intent,
                            "customer_type": customer_type,
                            "entities":      response.metadata,
                            "search_query":  user_msg,
                        },
                    },
                    websocket,
                )

            except Exception as e:
                import traceback
                logging.error(f"Chat error: {e}\n{traceback.format_exc()}")
                await manager.send_envelope(
                    "error",
                    {"message": "Sorry, I encountered an error. Please try again."},
                    websocket,
                )

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)