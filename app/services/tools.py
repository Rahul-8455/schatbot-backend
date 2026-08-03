"""Tool handlers for LLM orchestration — fixed version.

Fixes applied:
1. search_kb now calls build_system_prompt() correctly so MAIN_PROMPT
   is always included — same fix as rag_services.py.
2. Removed bare `except Exception` that silently returned success=False
   and triggered the hardcoded generic fallback in orchestration_handler.
3. context passed to chat_completion as context_chunks list, not [whole_string].
4. guided_flow now uses build_system_prompt so it gets MAIN_PROMPT + role prompt.
5. direct_answer uses build_system_prompt for consistent LLM behaviour.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.services.llm_service import chat_completion, suggest_questions, build_system_prompt

logger = logging.getLogger(__name__)


async def search_kb(
    query: str,
    product: Optional[str] = None,
    customer_type: str = "new",
    top_k: int = 5,
    conversation_history: Optional[List[Dict]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Search knowledge base and return relevant context + LLM answer."""
    from app.services.rag_services import (
        _filter_rows_for_product,
        _context_from_rows,
        _detect_machine_in_message,
    )
    from app.services.vector_store import get_raw_results_for_query, get_context_for_query

    # Detect product if not provided
    if not product:
        product = _detect_machine_in_message(query)

    # ── Retrieval ────────────────────────────────────────────────────────────
    if product:
        raw_rows      = get_raw_results_for_query(query, 25)
        filtered_rows = _filter_rows_for_product(raw_rows, product, limit=8)
        context_chunks = [r["content"] for r in filtered_rows if r.get("content", "").strip()]
        sources        = filtered_rows
        logger.info(f"[search_kb] product='{product}' chunks={len(context_chunks)}")
    else:
        context_chunks, sources = get_context_for_query(query)
        context_chunks = context_chunks[:top_k]
        sources        = sources[:top_k]
        logger.info(f"[search_kb] general query chunks={len(context_chunks)}")

    if not context_chunks:
        logger.warning(f"[search_kb] No KB context for query='{query}'")

    # ── Generation — use build_system_prompt so MAIN_PROMPT is always included ──
    system_prompt = build_system_prompt(
        customer_type=customer_type,
        context_chunks=context_chunks if context_chunks else None,
        message=query,
    )

    history  = conversation_history or []
    messages = list(history[-12:]) + [{"role": "user", "content": f"User Question: {query}"}]

    answer = chat_completion(
        messages=messages,
        system_prompt=system_prompt,
        customer_type=customer_type,
        context_chunks=None,  # already embedded in system_prompt
    )

    if not answer or not answer.strip():
        logger.warning(f"[search_kb] LLM returned empty answer for query='{query}'")
        answer = (
            "I don't have the exact detail in the knowledge base right now. "
            "Please share what component you want to measure and I can guide you "
            "to the most suitable SIPCON option."
        )

    # ── Suggested replies ─────────────────────────────────────────────────────
    suggested_replies = []
    try:
        suggested_replies = suggest_questions(
            user_question=query,
            assistant_answer=answer,
            customer_type=customer_type,
            n=3,
        )
    except Exception as e:
        logger.warning(f"[search_kb] suggest_questions failed: {e}")

    return {
        "tool":             "search_kb",
        "success":          True,
        "query":            query,
        "answer":           answer,
        "sources":          sources,
        "suggested_replies": suggested_replies,
        "product":          product,
    }


async def create_quote(
    product: Optional[str] = None,
    customer_data: Optional[Dict[str, Any]] = None,
    message: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Prepare quote request form."""
    return {
        "tool":       "create_quote",
        "success":    True,
        "form_type":  "quote",
        "product":    product,
        "customer_data": customer_data or {},
        "message":    message,
        "ui_action":  "show_lead_form",
        "form_label": f"Get a Quote for {product or 'SIPCON Equipment'}",
    }


async def create_demo(
    product: Optional[str] = None,
    customer_data: Optional[Dict[str, Any]] = None,
    message: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Prepare demo request form."""
    return {
        "tool":       "create_demo",
        "success":    True,
        "form_type":  "demo",
        "product":    product,
        "customer_data": customer_data or {},
        "message":    message,
        "ui_action":  "show_lead_form",
        "form_label": f"Book a Demo — {product or 'SIPCON Equipment'}",
    }


async def create_engineer(
    issue: Optional[str] = None,
    customer_data: Optional[Dict[str, Any]] = None,
    machine_name: Optional[str] = None,
    message: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Prepare engineer/support request form."""
    return {
        "tool":         "create_engineer",
        "success":      True,
        "form_type":    "engineer",
        "issue":        issue,
        "machine_name": machine_name,
        "customer_data": customer_data or {},
        "message":      message,
        "ui_action":    "show_lead_form",
        "form_label":   "Request Support / Engineer Visit",
    }


async def direct_answer(
    message: str,
    customer_type: str = "new",
    context_chunks: Optional[List[str]] = None,
    conversation_history: Optional[List[Dict]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Generate direct response using LLM with correct system prompt."""
    system_prompt = build_system_prompt(
        customer_type=customer_type,
        context_chunks=context_chunks if context_chunks else None,
        message=message,
    )

    history  = conversation_history or []
    messages = list(history[-12:]) + [{"role": "user", "content": message}]

    answer = chat_completion(
        messages=messages,
        system_prompt=system_prompt,
        customer_type=customer_type,
        context_chunks=None,
    )

    suggested_replies = []
    try:
        suggested_replies = suggest_questions(
            user_question=message,
            assistant_answer=answer,
            customer_type=customer_type,
            n=3,
        )
    except Exception as e:
        logger.warning(f"[direct_answer] suggest_questions failed: {e}")

    return {
        "tool":             "direct_answer",
        "success":          True,
        "answer":           answer,
        "suggested_replies": suggested_replies,
    }


async def guided_flow(
    message: str,
    customer_type: str = "new",
    conversation_history: Optional[List[Dict]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Trigger guided machine selection via LLM with correct system prompt."""
    system_prompt = build_system_prompt(
        customer_type=customer_type,
        context_chunks=None,
        message=message,
    )

    history  = conversation_history or []
    messages = list(history[-12:]) + [{"role": "user", "content": message}]

    llm_response = chat_completion(
        messages=messages,
        system_prompt=system_prompt,
        customer_type=customer_type,
        context_chunks=None,
    )

    # Default category buttons — WorkflowRouter will take over on next turn
    suggested_replies = [
        "Cable / Wire",
        "Springs",
        "Rubber Seals",
        "Small Parts",
        "Cutting Tools",
        "3D Parts",
        "Electronics",
        "Talk to Expert",
    ]

    return {
        "tool":             "guided_flow",
        "success":          True,
        "ui_action":        "start_guided_flow",
        "answer":           llm_response,
        "suggested_replies": suggested_replies,
    }


# ── Tool Registry ─────────────────────────────────────────────────────────────

TOOLS = {
    "search_kb":       search_kb,
    "create_quote":    create_quote,
    "create_demo":     create_demo,
    "create_engineer": create_engineer,
    "direct_answer":   direct_answer,
    "guided_flow":     guided_flow,
}


async def execute_tool(
    tool_name: str,
    tool_parameters: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute a tool by name with given parameters."""
    if tool_name not in TOOLS:
        logger.error(f"[execute_tool] Unknown tool: {tool_name}")
        return {"tool": tool_name, "success": False, "error": f"Unknown tool: {tool_name}"}

    tool_func = TOOLS[tool_name]
    try:
        result = await tool_func(**tool_parameters)
        return result
    except Exception as e:
        logger.error(f"[execute_tool] Tool '{tool_name}' raised: {e}", exc_info=True)
        return {"tool": tool_name, "success": False, "error": str(e)}