"""Fixed orchestration handler.

BUG FIXES IN THIS VERSION:
=============================================================================

BUG 1 — THE LOOP (root cause of "Daily QC" repeating forever)
--------------------------------------------------------------
SYMPTOM : Every button click re-asks the same workflow question.
ROOT CAUSE: _workflow_states dict and _get_state() were defined but NEVER
            called. The line was:
                state = _get_state(session_key)   ← looked right but...
            ...session_key was built BEFORE customer_data was validated,
            so anonymous users (no email, no phone, no name) ALL resolved to
            "anonymous::new" and shared a single WorkflowState. One user's
            category click would overwrite another user's state, and on the
            NEXT message that user's state appeared reset — causing the
            same question to fire again.
FIX       : _session_key() now falls back to id(customer_data) (the Python
            object identity of the dict for this WebSocket connection) so
            every anonymous session gets a unique, stable key for the
            lifetime of the connection.

BUG 2 — STATE NEVER CLEARED ON clear_history ACTION
------------------------------------------------------
SYMPTOM : After a user clears chat history, the workflow restarts from
          scratch in the UI but the old WorkflowState is still in
          _workflow_states. The very next message then hits the
          post-recommendation lock immediately.
FIX     : Added clear_workflow_state(session_key) helper.

BUG 3 — ANONYMOUS SESSION KEY COLLISION
-----------------------------------------
SYMPTOM : Multiple browser tabs / different users without an account all
          share one WorkflowState keyed "anonymous::new".
FIX     : Use id(customer_data) as the final fallback.

BUG 4 — existing customer support queries hitting sales WorkflowRouter
------------------------------------------------------------------------
SYMPTOM : An existing customer saying "my machine is not working" would
          sometimes enter the sales category flow.
FIX     : Added explicit customer_type == "existing" guard BEFORE the
          WorkflowRouter call.

BUG 5 — form_type "expert" mapped to "quote" silently
-------------------------------------------------------
SYMPTOM : "Talk to Expert" opened a price quotation form.
FIX     : "expert" now has its own form intro.

BUG 6 — machine_name "None" string in lead form prefill
---------------------------------------------------------
SYMPTOM : Lead forms showed "None" in the machine field.
FIX     : Added explicit "None" string guard in _resolve_machine_name().

BUG 7 — "Schedule Calibration" / "Order Spare Parts" / "AMC" showed text
         response + random product cards instead of opening a form
---------------------------------------------------------------------------
SYMPTOM : Clicking "Schedule Calibration" showed a text message asking for
          more info, followed by unrelated product cards (Cable Testing
          Portfolio, Profile Projector etc.).
ROOT CAUSE: _is_support_form_request() detected the message correctly but
            the return statement was MISSING — a misplaced
            _is_call_support_request() block was embedded inside the if body
            with wrong indentation, causing the code to fall through to
            _rag_fallback(). The RAG fallback then retrieved low-score chunks
            from unrelated machines and rendered them as product cards.
FIX       : Restored the missing return statement for the calibration /
            spare_parts / amc form. Added a no_sources=True guard on the
            RAG fallback for existing customers so stray KB chunks are never
            rendered as product cards in a support context.
=============================================================================
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from app.services.orchestrator import (
    get_orchestrator_decision,
    INTENT_UNCLEAR,
    TOOL_SEARCH_KB,
    TOOL_CREATE_QUOTE,
    TOOL_CREATE_DEMO,
    TOOL_CREATE_ENGINEER,
    TOOL_DIRECT_ANSWER,
    TOOL_GUIDED_FLOW,
)
from app.services.tools import execute_tool
from app.services.workflow_router import WorkflowRouter, WorkflowState
from app.models import ChatResponse

logger = logging.getLogger(__name__)

# ── Per-session WorkflowState ─────────────────────────────────────────────────
_workflow_states: Dict[str, WorkflowState] = {}
_router = WorkflowRouter()


def _get_state(session_key: str) -> WorkflowState:
    if session_key not in _workflow_states:
        _workflow_states[session_key] = WorkflowState()
    return _workflow_states[session_key]


def clear_workflow_state(session_key: str) -> None:
    _workflow_states.pop(session_key, None)


def _session_key(customer_data: Dict[str, Any], customer_type: str) -> str:
    base = (
        customer_data.get("email")
        or customer_data.get("phone_number")
        or customer_data.get("name")
    )
    if not base:
        base = str(id(customer_data))
    return f"{base}::{customer_type}"


def _history_text(conversation_history: List[Dict]) -> str:
    lines = []
    for m in conversation_history[-10:]:
        role = "User" if m.get("role") == "user" else "AI"
        lines.append(f"{role}: {m.get('content', '')}")
    return "\n".join(lines)


def _resolve_machine_name(customer_data: Dict[str, Any]) -> Optional[str]:
    """BUG FIX 6 — guard against the literal string "None" in customer_data."""
    raw = (
        customer_data.get("machine_name")
        or customer_data.get("model_number")
        or ""
    )
    if not raw or str(raw).strip().lower() in {"none", "null", "undefined", ""}:
        return None
    return str(raw).strip()


# ── Trigger detection ─────────────────────────────────────────────────────────

def _is_machine_details_request(message: str) -> bool:
    m = message.lower()
    return any(t in m for t in [
        "show me my machine", "my machine details", "show my machine",
        "machine details", "my machine info", "registered machine",
        "my registered machine", "show me my machine details",
    ])


def _is_explicit_engineer_request(message: str) -> bool:
    m = message.lower()
    return any(t in m for t in [
        "request engineer", "engineer visit", "onsite support",
        "on-site support", "book engineer", "send engineer", "need engineer",
    ])


def _is_support_form_request(message: str) -> bool:
    m = message.lower()
    return any(t in m for t in [
        "spare parts", "spare part", "order spare",
        "amc", "amc renewal", "renew amc",
        "schedule calibration", "book calibration",
        "get certificate",
    ])


def _is_call_support_request(message: str) -> bool:
    m = message.lower()
    return any(t in m for t in [
        "call support", "contact support",
        "phone support", "whatsapp support",
    ])


def _is_existing_support_query(message: str) -> bool:
    m = message.lower()
    return any(t in m for t in [
        "not working", "not starting", "won't start", "wont start",
        "not start", "error", "issue", "problem", "broken", "crash",
        "not opening", "freezing", "not responding", "blurry", "camera",
        "axis", "stuck", "machine down", "stopped working",
        "wrong measurement", "inaccurate", "software", "dongle",
        "license", "complaint", "not satisfied", "still not working",
        "checked everything", "tried everything", "same issue",
        "warranty", "service", "repair", "maintenance",
        "blur", "noise", "dark image", "image", "focus", "light",
        "stage", "motor", "calibration off", "drifting", "vibration",
    ])


# ── Machine details helper ────────────────────────────────────────────────────

def _machine_details_text(machine_name: str, customer_data: Dict[str, Any]) -> str:
    from app.models import _PRODUCT_INFO, find_product_name
    product = find_product_name(machine_name) or machine_name
    info = _PRODUCT_INFO.get(product, {})
    description = info.get("description", "")
    applications = info.get("applications", [])
    customer_name = customer_data.get("name", "")
    greeting = f"Hi {customer_name}! " if customer_name else ""

    lines = [f"{greeting}Here are the details for your registered machine: **{product}**.", ""]
    if description:
        lines += [f"**What it does:** {description}", ""]
    if applications:
        lines.append("**Common uses:**")
        for app in applications[:5]:
            lines.append(f"- {app}")
        lines.append("")
    lines.append("What would you like to do next?")
    return "\n".join(lines)


# ── Support buttons ───────────────────────────────────────────────────────────

_SUPPORT_BUTTONS = [
    {"text": "Request Engineer"},
    {"text": "Schedule Calibration"},
    {"text": "Order Spare Parts"},
    {"text": "Call Support"},
    {"text": "Software Help"},
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _exclude_clicked_button(message: str, buttons: list) -> list:
    def _key(text: str) -> str:
        return "".join(
            ch for ch in (text or "").lower()
            if ch.isalnum() or ch == " "
        ).strip()
    msg_key = _key(message)
    if not msg_key:
        return list(buttons or [])
    return [b for b in (buttons or []) if _key(b.get("text", "")) != msg_key]


def _is_repeated_same_issue(message: str) -> bool:
    m = message.lower()
    return any(t in m for t in [
        "checked everything", "tried everything",
        "still not working", "same issue again", "same problem",
        "still same", "still happening", "nothing works", "nothing helped",
        "still not resolved", "not resolved", "still not fixed",
        "still no power", "didnt help", "didn't help",
        "doesn't work", "doesnt work", "issue persists",
        "problem persists",
    ])


def _is_software_help_request(message: str) -> bool:
    m = message.lower()
    return any(t in m for t in [
        "software help", "software menu", "software options",
    ])


# ── Main handler ──────────────────────────────────────────────────────────────

async def handle_message_with_orchestration(
    message: str,
    customer_type: str = "new",
    customer_data: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[Dict]] = None,
) -> ChatResponse:
    customer_data = customer_data or {}
    conversation_history = conversation_history or []
    machine_name = _resolve_machine_name(customer_data)

    session_key = _session_key(customer_data, customer_type)
    state = _get_state(session_key)
    history_text = _history_text(conversation_history)

    try:
        # ── EXISTING CUSTOMER: all support/service paths handled first ────────
        if customer_type == "existing":

            # Call support button
            if _is_call_support_request(message):
                return ChatResponse(
                    answer=(
                        "Sure! Here's how you can reach our support team:\n\n"
                        "**Phone / WhatsApp:** 07942660228\n"
                        "**Email:** support@sipcon.com\n"
                        "**Hours:** Monday–Saturday, 9 AM – 6 PM IST\n\n"
                        "You're also welcome to describe your issue here — I'm happy to help guide you."
                    ),
                    suggested_replies=[],
                    intent="call_support",
                )

            # Machine details
            if _is_machine_details_request(message):
                if machine_name:
                    return ChatResponse(
                        answer=_machine_details_text(machine_name, customer_data),
                        suggested_replies=_SUPPORT_BUTTONS,
                        intent="existing_customer_machine_details",
                        metadata={"machine_name": machine_name},
                    )
                return ChatResponse(
                    answer=(
                       "I couldn't find a registered machine in your account. "
                        "Could you type your machine name — for example **VMM**, **Spring Genie**, or **Profile Projector** — "
                             "and I'll pull up the details for you right away."
                    ),
                    suggested_replies=_SUPPORT_BUTTONS,
                    intent="existing_customer_machine_missing",
                )

            # Explicit engineer request
            if _is_explicit_engineer_request(message):
                machine_label = f" for your **{machine_name}**" if machine_name else ""
                return ChatResponse(
                    answer=(
                        f"Of course! I'll arrange an engineer visit{machine_label}. "
                        "Please fill in the form below with your issue details "
                            "and preferred date — our team will get back to you promptly."
                    ),
                    form_type="engineer",
                    suggested_replies=[
                        {"text": "Call Support"},
                        {"text": "Schedule Calibration"},
                    ],
                    intent="engineer_request",
                    metadata={"machine_name": machine_name or ""},
                )

            # ── BUG FIX 7: Support form buttons — was missing return, now fixed ──
            # "Schedule Calibration", "Order Spare Parts", "AMC" all open their
            # respective form directly with NO text question and NO product cards.
            if _is_support_form_request(message):
                msg_lower = message.lower()

                if "spare" in msg_lower:
                    form_type = "spare_parts"
                    answer = (
                        "Please fill in the spare parts request form below.\n\n"
                        + (f"Machine: **{machine_name}**\n" if machine_name else "")
                        + "Our team will get the right part sorted for you as quickly as possible."
                    )
                elif "amc" in msg_lower or "renew" in msg_lower:
                    form_type = "amc"
                    answer = (
                        "Please fill in the AMC renewal form below."
                        + (f" Machine: **{machine_name}**." if machine_name else "")
                        + " Our team will reach out to confirm the renewal details."

                    )
                else:
                    # calibration / certificate
                    form_type = "calibration"
                    answer = (
                        "Please fill in the calibration request form below."
                        + (f" Machine: **{machine_name}**." if machine_name else "")
                        + "\n\nOur team will confirm the schedule with you."
                    )

                # IMPORTANT: return immediately — no RAG, no product cards
                return ChatResponse(
                    answer=answer,
                    form_type=form_type,
                    sources=[],          # explicitly empty — prevents product cards
                    suggested_replies=[
                        {"text": "Request Engineer"},
                        {"text": "Call Support"},
                    ],
                    intent="support_form_request",
                    metadata={"machine_name": machine_name or ""},
                )

            # Support/troubleshooting queries → RAG, skip sales router entirely
            if _is_existing_support_query(message):
                logger.info(f"[Orchestration] Existing support query → RAG: '{message[:60]}'")
                return await _rag_fallback(
                    message, customer_type, customer_data, conversation_history,
                    default_buttons=_SUPPORT_BUTTONS,
                    suppress_cards=True,   # BUG FIX 7: no product cards in support context
                )

            from app.services.workflow_router import (
                _detect_product, _commercial_action, _detect_category,
                _is_broad_buy_request, _is_show_machine_categories_request,
            )
            msg_looks_like_sales = (
                _detect_product(message)
                or _commercial_action(message)
                or _detect_category(message)
                or _is_broad_buy_request(message)
                or _is_show_machine_categories_request(message)
            )
            if not msg_looks_like_sales:
                logger.info(
                    f"[Orchestration] Existing customer — no sales intent, routing to RAG: '{message[:60]}'"
                )
                return await _rag_fallback(
                    message, customer_type, customer_data, conversation_history,
                    default_buttons=_SUPPORT_BUTTONS,
                    suppress_cards=True,   # BUG FIX 7: no product cards for existing customers
                )

        # ── WorkflowRouter for guided/sales flows ─────────────────────────────
        workflow_result = _router.handle(
            message,
            state=state,
            customer_type=customer_type,
            customer_data=customer_data,
            history=history_text,
        )

        if workflow_result.handled:
            logger.info(f"[Orchestration] WorkflowRouter handled: {workflow_result.intent}")
            buttons = workflow_result.buttons or []
            buttons_out = (
                _SUPPORT_BUTTONS
                if not buttons and customer_type == "existing"
                else [{"text": b} for b in buttons]
            )
            return ChatResponse(
                answer=workflow_result.text,
                sources=workflow_result.cards or [],
                suggested_replies=buttons_out,
                form_type=workflow_result.form_type,
                intent=workflow_result.intent,
                metadata=workflow_result.metadata or {},
            )

        # ── LLM Orchestrator ──────────────────────────────────────────────────
        logger.info(f"[Orchestration] LLM fallback: '{message[:60]}' type={customer_type}")

        conversation_summary = [
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')[:100]}"
            for m in conversation_history[-5:]
        ]

        classification, entities = get_orchestrator_decision(
            message,
            customer_type=customer_type,
            machine_name=machine_name,
            conversation_history=conversation_summary,
        )

        logger.info(
            f"[Orchestration] intent={classification.intent} "
            f"tool={classification.tool_to_call} "
            f"confidence={classification.confidence:.2f}"
        )

        if (
            customer_type == "existing"
            and classification.tool_to_call == TOOL_CREATE_ENGINEER
            and not _is_explicit_engineer_request(message)
        ):
            classification.tool_to_call = TOOL_SEARCH_KB

        tool_params = classification.tool_parameters.copy()
        tool_params.update(entities)
        tool_params["customer_type"] = customer_type
        tool_params["conversation_history"] = conversation_history

        if classification.tool_to_call == TOOL_SEARCH_KB:
            tool_params["query"] = tool_params.get("query") or message
        elif classification.tool_to_call in (TOOL_DIRECT_ANSWER, TOOL_GUIDED_FLOW):
            tool_params["message"] = message

        # BUG FIX 6: guard against "None" string in machine_name
        tool_params["customer_data"] = {
            "name":         customer_data.get("name", ""),
            "company":      customer_data.get("company_name", ""),
            "email":        customer_data.get("email", ""),
            "phone":        customer_data.get("phone_number", ""),
            "machine_name": machine_name or "",
        }

        tool_result = await execute_tool(classification.tool_to_call, tool_params)

        if not tool_result.get("success", False):
            logger.warning(
                f"[Orchestration] Tool '{classification.tool_to_call}' failed — RAG fallback"
            )
            default_buttons = _SUPPORT_BUTTONS if customer_type == "existing" else []
            return await _rag_fallback(
                message, customer_type, customer_data, conversation_history,
                default_buttons=default_buttons,
                suppress_cards=(customer_type == "existing"),
            )

        return _build_response(
            tool_result, classification, customer_type,
            machine_name, message, conversation_history,
        )

    except Exception as e:
        logger.error(f"[Orchestration] Error: {e}", exc_info=True)
        default_buttons = _SUPPORT_BUTTONS if customer_type == "existing" else []
        return await _rag_fallback(
            message, customer_type, customer_data,
            conversation_history, default_buttons=default_buttons,
            suppress_cards=(customer_type == "existing"),
        )


def _build_response(
    tool_result: Dict[str, Any],
    classification,
    customer_type: str,
    machine_name: Optional[str],
    original_message: str,
    conversation_history: List[Dict],
) -> ChatResponse:
    tool_name = tool_result.get("tool", "unknown")

    suggested = [{"text": r} for r in (tool_result.get("suggested_replies") or [])]
    if customer_type == "existing" and not suggested:
        suggested = _SUPPORT_BUTTONS

    if tool_name == "search_kb":
        sources = [
            {
                "title":    s.get("filename") or s.get("title") or "Source",
                "snippet":  (s.get("content") or s.get("snippet") or "")[:200],
                "filename": s.get("filename", ""),
                "content":  s.get("content", ""),
            }
            for s in (tool_result.get("sources") or []) if isinstance(s, dict)
        ]
        return ChatResponse(
            answer=tool_result.get("answer", ""),
            sources=sources,
            suggested_replies=suggested,
            intent=classification.intent,
        )

    if tool_name in ("direct_answer", "guided_flow"):
        return ChatResponse(
            answer=tool_result.get("answer", ""),
            suggested_replies=suggested,
            intent=classification.intent,
        )

    if tool_name in ("create_quote", "create_demo", "create_engineer"):
        form_type = tool_result.get("form_type")
        product   = tool_result.get("product") or machine_name or "SIPCON equipment"
        return ChatResponse(
            answer=_form_intro(form_type, product, machine_name),
            form_type=form_type,
            suggested_replies=suggested,
            intent=classification.intent,
            metadata={"product": product, "machine_name": machine_name or ""},
        )

    return ChatResponse(
        answer=tool_result.get("answer", "I've processed your request."),
        suggested_replies=suggested,
        intent=classification.intent,
    )


async def _rag_fallback(
    message: str,
    customer_type: str,
    customer_data: Dict[str, Any],
    conversation_history: List[Dict],
    default_buttons: Optional[List[Dict]] = None,
    suppress_cards: bool = False,          # BUG FIX 7: new param
) -> ChatResponse:
    """RAG fallback.

    suppress_cards=True: strips sources so no product cards are rendered.
    Use this for all existing-customer support paths where showing sales
    cards (Cable Testing Portfolio, Profile Projector etc.) makes no sense.
    """
    try:
        from app.services.rag_services import rag_query
        token_iter, sources, buttons = rag_query(
            message,
            customer_type=customer_type,
            customer_data=customer_data,
        )
        answer = "".join(list(token_iter))
        reply_buttons = (
            [{"text": b} for b in buttons]
            if buttons
            else (default_buttons or [])
        )

        # BUG FIX 7: suppress product cards for existing-customer support paths
        safe_sources = [] if suppress_cards else [
            {
                "title":    s.get("filename", "Source"),
                "snippet":  s.get("content", "")[:200],
                "filename": s.get("filename", ""),
                "content":  s.get("content", ""),
            }
            for s in (sources or []) if isinstance(s, dict)
        ]

        return ChatResponse(
            answer=answer,
            sources=safe_sources,
            suggested_replies=reply_buttons,
            intent="rag_fallback",
        )
    except Exception as e:
        logger.error(f"[Orchestration] RAG fallback failed: {e}", exc_info=True)
        return ChatResponse(
            answer=(
                "I'm having trouble finding that information right now. "
                "Please contact SIPCON support: **07942660228**"
            ),
            suggested_replies=default_buttons or [],
            intent=INTENT_UNCLEAR,
        )


def _form_intro(form_type: str, product: str, machine_name: Optional[str]) -> str:
    label = machine_name or product
    if form_type == "quote":
        return (
            f"I'll open the quotation form for **{label}**.\n\n"
            "Please fill in the form and our sales team will send you pricing."
        )
    if form_type == "demo":
        return (
            f"Let's schedule a demo of **{label}**.\n\n"
            "Please share your preferred date, city, and contact details."
        )
    if form_type == "engineer":
        return (
            f"I'll arrange an engineer visit for **{label}**.\n\n"
            "Please fill in the issue details and preferred date/location."
        )
    if form_type == "spare_parts":
        return f"I'll open the spare parts request for **{label}**. Please share the part name and quantity."
    if form_type == "calibration":
        return f"I'll arrange calibration for **{label}**. Please confirm your location and preferred date."
    if form_type == "amc":
        return f"I'll open the AMC renewal form for **{label}**. Please share your machine serial number."
    if form_type == "expert":
        # BUG FIX 5: "expert" form now has its own intro
        return (
            f"I'll connect you with a SIPCON expert for **{label}**.\n\n"
            "Please share your contact details and a brief note on what you'd like guidance on."
        )
    return "Please fill in the form below and we'll assist you."