"""Lead and service-request endpoints for SIPCON chatbot."""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
from app.database import (
    get_all_leads,
    insert_lead,
)

try:
    from app.database import get_service_requests, insert_service_request
except Exception:  # Backward-compatible if database.py has not been upgraded yet.
    get_service_requests = None
    insert_service_request = None

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(prefix="/leads", tags=["leads"])
service_router = APIRouter(prefix="/service-requests", tags=["service-requests"])

EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
PHONE_RE = re.compile(r"^\+?[\d\s\-()]{7,}$")

FORM_TYPE_ALIASES = {
    "get_quote": "quote",
    "quotation": "quote",
    "request_quotation": "quote",
    "price": "quote",
    "pricing": "quote",
    "book_demo": "demo",
    "schedule_demo": "demo",
    "live_demo": "demo",
    "engineer_visit": "engineer",
    "request_engineer": "engineer",
    "service": "engineer",
    "service_request": "engineer",
    "spare-parts": "spare_parts",
    "spareparts": "spare_parts",
    "spares": "spare_parts",
    "certificate_request": "certificate",
    "calibration_certificate": "certificate",
    "amc_renewal": "amc",
    "renew_amc": "amc",
}

VALID_FORM_TYPES = {
    "default",
    "quote",
    "demo",
    "engineer",
    "calibration",
    "certificate",
    "spare_parts",
    "amc",
    "complaint",
}


class FlexibleLeadRequest(BaseModel):
    """Accepts both old LeadCaptureRequest and upgraded LeadForm.jsx payloads."""

    session_id: str = ""
    form_type: str = "default"
    formType: Optional[str] = None

    name: str = Field(default="", max_length=255)
    email: str = Field(default="", max_length=255)
    phone: str = ""
    mobile: Optional[str] = None
    phone_number: Optional[str] = None

    company: str = ""
    company_name: Optional[str] = None

    product_interest: str = ""
    machine: str = ""
    selected_machine: str = ""
    machine_interest: str = ""
    machine_model: str = ""
    prefill_model: str = ""

    location: str = ""
    preferred_date: str = ""
    problem_desc: str = ""
    specific_part: str = ""
    purpose: str = ""
    amc_expiry: str = ""
    measure_need: str = ""
    message: str = ""

    class Config:
        extra = "allow"


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _normalize_form_type(value: str | None) -> str:
    raw = _clean(value).lower().replace(" ", "_").replace("-", "_")
    raw = FORM_TYPE_ALIASES.get(raw, raw)
    return raw if raw in VALID_FORM_TYPES else "default"


def _validate_common(payload: dict[str, Any]) -> None:
    name = _clean(payload.get("name"))
    email = _clean(payload.get("email"))
    phone = _clean(payload.get("phone") or payload.get("mobile") or payload.get("phone_number"))

    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    if not email:
        raise HTTPException(status_code=400, detail="Email is required")
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Invalid email format")
    if phone and not PHONE_RE.match(phone):
        raise HTTPException(status_code=400, detail="Invalid phone number")


def _machine_from_payload(payload: dict[str, Any]) -> str:
    return _clean(
        payload.get("selected_machine")
        or payload.get("machine_interest")
        or payload.get("machine")
        or payload.get("product_interest")
        or payload.get("prefill_model")
        or payload.get("machine_model")
    )


def _build_message(payload: dict[str, Any]) -> str:
    existing = _clean(payload.get("message"))
    if existing:
        return existing

    parts = []
    field_labels = [
        ("measure_need", "Measurement need"),
        ("machine_interest", "Machine interest"),
        ("machine_model", "Machine model"),
        ("selected_machine", "Selected machine"),
        ("location", "Location"),
        ("preferred_date", "Preferred date"),
        ("problem_desc", "Problem"),
        ("specific_part", "Specific part"),
        ("purpose", "Purpose"),
        ("amc_expiry", "AMC expiry"),
    ]

    for key, label in field_labels:
        value = _clean(payload.get(key))
        if value:
            parts.append(f"{label}: {value}")

    return "\n".join(parts)


def _normalize_payload(req: FlexibleLeadRequest, forced_form_type: str | None = None) -> dict[str, Any]:
    raw = req.model_dump() if hasattr(req, "model_dump") else req.dict()

    form_type = _normalize_form_type(
        forced_form_type or raw.get("form_type") or raw.get("formType") or raw.get("product_interest")
    )

    phone = _clean(raw.get("phone") or raw.get("mobile") or raw.get("phone_number"))
    company = _clean(raw.get("company") or raw.get("company_name"))
    selected_machine = _machine_from_payload(raw)

    normalized = {
        **raw,
        "form_type": form_type,
        "name": _clean(raw.get("name")),
        "email": _clean(raw.get("email")),
        "phone": phone,
        "company": company,
        "product_interest": selected_machine or form_type,
        "machine": selected_machine,
        "selected_machine": selected_machine,
        "machine_interest": _clean(raw.get("machine_interest") or selected_machine),
        "machine_model": _clean(raw.get("machine_model")),
        "location": _clean(raw.get("location")),
        "preferred_date": _clean(raw.get("preferred_date")),
        "problem_desc": _clean(raw.get("problem_desc")),
        "specific_part": _clean(raw.get("specific_part")),
        "purpose": _clean(raw.get("purpose")),
        "amc_expiry": _clean(raw.get("amc_expiry")),
        "measure_need": _clean(raw.get("measure_need")),
        "message": "",
        "session_id": _clean(raw.get("session_id")),
    }
    normalized["message"] = _build_message(normalized)
    return normalized


async def notify_n8n(payload: dict[str, Any]) -> None:
    """Send lead/service data to n8n without interrupting the user flow."""
    webhook_url = getattr(settings, "n8n_webhook_url", "") or ""
    if not webhook_url:
        logger.info("[n8n] n8n_webhook_url not set — skipping notification.")
        return

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.post(webhook_url, json=payload)
            response.raise_for_status()
            logger.info("[n8n] Webhook sent successfully.")
    except Exception as exc:
        logger.warning("[n8n] Webhook failed but user flow continued: %s", exc)


async def _save_lead_payload(payload: dict[str, Any]) -> int:
    return await insert_lead(
        name=payload["name"],
        email=payload["email"],
        phone=payload.get("phone", ""),
        company=payload.get("company", ""),
        product_interest=payload.get("product_interest") or payload.get("form_type", "default"),
        notes=payload.get("message", ""),
        session_id=payload.get("session_id", ""),
    )


async def _save_service_request_payload(payload: dict[str, Any]) -> int | None:
    if insert_service_request is None:
        return None
    return await insert_service_request(payload)


def _n8n_payload(payload: dict[str, Any], lead_id: int | None = None, request_id: int | None = None) -> dict[str, Any]:
    return {
        "lead_id": lead_id,
        "service_request_id": request_id,
        "form_type": payload.get("form_type") or "default",
        "name": payload.get("name", ""),
        "email": payload.get("email", ""),
        "phone": payload.get("phone", ""),
        "company": payload.get("company", ""),
        "location": payload.get("location", ""),
        "preferred_date": payload.get("preferred_date", ""),
        "machine": payload.get("selected_machine") or payload.get("machine") or "",
        "machine_model": payload.get("machine_model", ""),
        "machine_interest": payload.get("machine_interest", ""),
        "measure_need": payload.get("measure_need", ""),
        "problem_desc": payload.get("problem_desc", ""),
        "specific_part": payload.get("specific_part", ""),
        "purpose": payload.get("purpose", ""),
        "amc_expiry": payload.get("amc_expiry", ""),
        "message": payload.get("message", ""),
    }


@router.post("/")
async def capture_lead(req: FlexibleLeadRequest):
    """Capture a generic lead or upgraded form payload."""
    payload = _normalize_payload(req)
    _validate_common(payload)

    try:
        lead_id = await _save_lead_payload(payload)
        request_id = None
        if payload.get("form_type") != "default":
            request_id = await _save_service_request_payload(payload)

        await notify_n8n(_n8n_payload(payload, lead_id=lead_id, request_id=request_id))

        return {
            "status": "ok",
            "lead_id": lead_id,
            "service_request_id": request_id,
            "message": "Thank you! Your information has been received.",
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Lead capture failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to capture lead")


@router.get("/")
async def list_leads(limit: int = 50, offset: int = 0):
    leads = await get_all_leads(limit, offset)
    return {"leads": leads, "total": len(leads)}


@service_router.post("/{form_type}")
async def capture_service_request(form_type: str, req: FlexibleLeadRequest):
    """Endpoint used by LeadForm.jsx fallback: /service-requests/quote, /demo, etc."""
    normalized_type = _normalize_form_type(form_type)
    payload = _normalize_payload(req, forced_form_type=normalized_type)
    _validate_common(payload)

    # Basic form-specific checks. Keep quote/demo lenient for conversion.
    if normalized_type in {"engineer", "calibration", "demo"} and not payload.get("location"):
        raise HTTPException(status_code=400, detail="City / location is required")

    try:
        lead_id = await _save_lead_payload(payload)
        request_id = await _save_service_request_payload(payload)

        await notify_n8n(_n8n_payload(payload, lead_id=lead_id, request_id=request_id))

        return {
            "status": "ok",
            "lead_id": lead_id,
            "service_request_id": request_id,
            "form_type": normalized_type,
            "message": "Thank you! Your request has been received.",
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Service request capture failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to submit request")


@service_router.get("/")
async def list_service_requests(limit: int = 50, offset: int = 0):
    if get_service_requests is None:
        raise HTTPException(status_code=501, detail="Service request storage is not available. Please upgrade database.py.")

    rows = await get_service_requests(limit, offset)
    return {"service_requests": rows, "total": len(rows)}