"""Service request endpoints for SIPCON forms.

Handles:
- Quote
- Demo
- Expert callback
- Engineer visit
- Calibration
- Certificate
- Spare parts
- AMC
- Complaint

This file is aligned with the upgraded LeadForm.jsx.
"""

from __future__ import annotations

import inspect
import logging
import re
from typing import Any, Optional

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
from app.database import get_service_requests, insert_lead, insert_service_request

router = APIRouter(prefix="/service-requests", tags=["service-requests"])
settings = get_settings()
logger = logging.getLogger(__name__)


class ServiceRequestPayload(BaseModel):
    form_type: Optional[str] = ""
    formType: Optional[str] = ""

    name: str = Field(..., min_length=1)
    email: str = Field(..., min_length=1)

    phone: Optional[str] = ""
    mobile: Optional[str] = ""
    phone_number: Optional[str] = ""

    company: Optional[str] = ""
    company_name: Optional[str] = ""

    location: Optional[str] = ""
    preferred_date: Optional[str] = ""

    machine: Optional[str] = ""
    selected_machine: Optional[str] = ""
    machine_model: Optional[str] = ""
    machine_interest: Optional[str] = ""
    product: Optional[str] = ""
    product_interest: Optional[str] = ""
    prefill_model: Optional[str] = ""

    problem_desc: Optional[str] = ""
    specific_part: Optional[str] = ""
    purpose: Optional[str] = ""
    amc_expiry: Optional[str] = ""
    measure_need: Optional[str] = ""
    message: Optional[str] = ""

    session_id: Optional[str] = ""
    source: Optional[str] = "sipcon_chatbot"
    page_url: Optional[str] = ""
    timestamp: Optional[str] = ""
    chat_context: Optional[str] = ""

    class Config:
        extra = "allow"


DemoRequest = ServiceRequestPayload
ExpertCallRequest = ServiceRequestPayload
QuoteRequest = ServiceRequestPayload
EngineerVisitRequest = ServiceRequestPayload
CalibrationRequest = ServiceRequestPayload
SparePartsRequest = ServiceRequestPayload
AMCRequest = ServiceRequestPayload
CertificateRequest = ServiceRequestPayload


EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
PHONE_RE = re.compile(r"^\+?[\d\s\-()]{7,}$")


FORM_ALIASES = {
    "quote": "quote",
    "quotation": "quote",
    "get_quote": "quote",
    "request_quote": "quote",
    "pricing": "quote",
    "price": "quote",

    "demo": "demo",
    "book_demo": "demo",
    "schedule_demo": "demo",
    "demo_request": "demo",

    "expert": "expert",
    "callback": "expert",
    "talk_to_expert": "expert",
    "expert_callback": "expert",
    "default": "expert",

    "engineer": "engineer",
    "engineer_visit": "engineer",
    "request_engineer": "engineer",
    "technician": "engineer",
    "service": "engineer",
    "service_request": "engineer",

    "calibration": "calibration",
    "calibration_service": "calibration",
    "schedule_calibration": "calibration",

    "certificate": "certificate",
    "get_certificate": "certificate",
    "certificate_request": "certificate",
    "calibration_certificate": "certificate",

    "spare_parts": "spare_parts",
    "spare_part": "spare_parts",
    "spareparts": "spare_parts",
    "spare-parts": "spare_parts",
    "spares": "spare_parts",

    "amc": "amc",
    "amc_renewal": "amc",
    "renew_amc": "amc",
    "warranty": "amc",

    "complaint": "complaint",
    "report_issue": "complaint",
    "issue": "complaint",
}


FORM_TITLES = {
    "quote": "Quotation Request",
    "demo": "Demo Request",
    "expert": "Expert Callback Request",
    "engineer": "Engineer Visit Request",
    "calibration": "Calibration Request",
    "certificate": "Certificate Request",
    "spare_parts": "Spare Parts Request",
    "amc": "AMC Renewal Request",
    "complaint": "Complaint / Issue Report",
}


SUCCESS_MESSAGES = {
    "quote": "Quotation request received! SIPCON’s team will contact you shortly.",
    "demo": "Demo request received! SIPCON’s team will confirm your slot shortly.",
    "expert": "Expert callback requested! SIPCON’s team will contact you shortly.",
    "engineer": "Engineer visit request received! SIPCON’s team will contact you to confirm the schedule.",
    "calibration": "Calibration request received! SIPCON’s team will confirm the schedule.",
    "certificate": "Certificate request received! SIPCON’s team will process it shortly.",
    "spare_parts": "Spare parts request received! SIPCON’s team will check availability and contact you.",
    "amc": "AMC renewal inquiry received! SIPCON’s team will contact you.",
    "complaint": "Your issue has been recorded. SIPCON’s team will review and respond shortly.",
}


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _normalize_key(value: str | None) -> str:
    return _clean(value).lower().replace("-", "_").replace(" ", "_")


def _normalize_form_type(value: str | None, fallback: str = "expert") -> str:
    key = _normalize_key(value)
    return FORM_ALIASES.get(key, fallback)


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


def _phone(req: ServiceRequestPayload) -> str:
    return _clean(req.phone or req.mobile or req.phone_number)


def _company(req: ServiceRequestPayload) -> str:
    return _clean(req.company or req.company_name)


def _machine(req: ServiceRequestPayload) -> str:
    return _clean(
        req.selected_machine
        or req.machine
        or req.machine_interest
        or req.machine_model
        or req.product
        or req.product_interest
        or req.prefill_model
    )


def _validate_payload(req: ServiceRequestPayload) -> None:
    if not _clean(req.name):
        raise HTTPException(status_code=400, detail="Name is required")

    email = _clean(req.email)
    if not email:
        raise HTTPException(status_code=400, detail="Email is required")

    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Invalid email format")

    phone = _phone(req)
    if phone and not PHONE_RE.match(phone):
        raise HTTPException(status_code=400, detail="Invalid phone number")


def _build_message(form_type: str, req: ServiceRequestPayload) -> str:
    parts = [f"Request Type: {FORM_TITLES.get(form_type, 'Service Request')}"]

    machine = _machine(req)

    if machine:
        parts.append(f"Machine: {machine}")
    if req.measure_need:
        parts.append(f"Measurement Need: {_clean(req.measure_need)}")
    if req.problem_desc:
        parts.append(f"Problem: {_clean(req.problem_desc)}")
    if req.specific_part:
        parts.append(f"Specific Part: {_clean(req.specific_part)}")
    if req.purpose:
        parts.append(f"Purpose: {_clean(req.purpose)}")
    if req.amc_expiry:
        parts.append(f"AMC Expiry: {_clean(req.amc_expiry)}")
    if req.location:
        parts.append(f"Location: {_clean(req.location)}")
    if req.preferred_date:
        parts.append(f"Preferred Date: {_clean(req.preferred_date)}")
    if req.message:
        parts.append(f"Message: {_clean(req.message)}")
    if req.chat_context:
        parts.append(f"Chat Context: {_clean(req.chat_context)}")
    if req.page_url:
        parts.append(f"Page URL: {_clean(req.page_url)}")

    return "\n".join(parts)


def _to_payload(form_type: str, req: ServiceRequestPayload, request_id: int | None = None) -> dict:
    machine = _machine(req)
    phone = _phone(req)
    company = _company(req)
    message = _build_message(form_type, req)

    return {
        "id": request_id,
        "form_type": form_type,
        "request_title": FORM_TITLES.get(form_type, "Service Request"),

        "name": _clean(req.name),
        "email": _clean(req.email),
        "phone": phone,
        "mobile": phone,
        "phone_number": phone,

        "company": company,
        "company_name": company,

        "machine": machine,
        "selected_machine": machine,
        "machine_model": _clean(req.machine_model or machine),
        "machine_interest": _clean(req.machine_interest or machine),
        "product_interest": machine or form_type,

        "location": _clean(req.location),
        "preferred_date": _clean(req.preferred_date),
        "measure_need": _clean(req.measure_need),
        "problem_desc": _clean(req.problem_desc),
        "specific_part": _clean(req.specific_part),
        "purpose": _clean(req.purpose),
        "amc_expiry": _clean(req.amc_expiry),

        "message": message,
        "session_id": _clean(req.session_id),
        "source": _clean(req.source or "sipcon_chatbot"),
        "page_url": _clean(req.page_url),
        "timestamp": _clean(req.timestamp),
        "chat_context": _clean(req.chat_context),
    }


async def notify_n8n(payload: dict) -> None:
    webhook_url = getattr(settings, "n8n_webhook_url", "") or ""

    if not webhook_url:
        logger.info("[n8n] n8n_webhook_url not set — skipping service request notification.")
        return

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            await client.post(webhook_url, json=payload)
        logger.info("[n8n] Service request webhook sent successfully.")
    except Exception as exc:
        logger.warning("[n8n] Service request webhook failed non-fatally: %s", exc)


async def _insert_service_request_safe(payload: dict) -> int | None:
    try:
        return await _maybe_await(insert_service_request(payload))
    except TypeError:
        return await _maybe_await(
            insert_service_request(
                form_type=payload.get("form_type", ""),
                name=payload.get("name", ""),
                email=payload.get("email", ""),
                phone=payload.get("phone", ""),
                company=payload.get("company", ""),
                location=payload.get("location", ""),
                preferred_date=payload.get("preferred_date", ""),
                machine=payload.get("machine", ""),
                machine_model=payload.get("machine_model", ""),
                message=payload.get("message", ""),
                payload=payload,
            )
        )


async def _mirror_to_leads(form_type: str, payload: dict) -> None:
    if form_type not in {"quote", "demo", "expert"}:
        return

    try:
        await _maybe_await(
            insert_lead(
                name=payload.get("name", ""),
                email=payload.get("email", ""),
                phone=payload.get("phone", ""),
                company=payload.get("company", ""),
                product_interest=payload.get("product_interest") or payload.get("machine") or form_type,
                notes=payload.get("message", ""),
                session_id=payload.get("session_id", ""),
            )
        )
    except Exception as exc:
        logger.warning("Could not mirror service request into leads table: %s", exc)


async def _save_request(form_type: str, req: ServiceRequestPayload) -> dict:
    form_type = _normalize_form_type(form_type, "expert")

    _validate_payload(req)

    payload = _to_payload(form_type, req)

    try:
        request_id = await _insert_service_request_safe(payload)
    except Exception as exc:
        logger.exception("Failed to insert service request")
        raise HTTPException(
            status_code=500,
            detail=f"Could not save {FORM_TITLES.get(form_type, 'service request')}. Please check database.py insert_service_request().",
        ) from exc

    payload["id"] = request_id

    await _mirror_to_leads(form_type, payload)
    await notify_n8n(payload)

    return {
        "status": "ok",
        "id": request_id,
        "form_type": form_type,
        "message": SUCCESS_MESSAGES.get(form_type, "Request received successfully."),
    }


@router.post("/")
async def create_service_request_root(req: ServiceRequestPayload):
    form_type = _normalize_form_type(req.form_type or req.formType, "expert")
    return await _save_request(form_type, req)


@router.post("/quote")
async def request_quote(req: QuoteRequest):
    return await _save_request("quote", req)


@router.post("/demo")
async def book_demo(req: DemoRequest):
    return await _save_request("demo", req)


@router.post("/expert")
async def request_expert(req: ExpertCallRequest):
    return await _save_request("expert", req)


@router.post("/engineer")
async def request_engineer(req: EngineerVisitRequest):
    return await _save_request("engineer", req)


@router.post("/calibration")
async def request_calibration(req: CalibrationRequest):
    return await _save_request("calibration", req)


@router.post("/certificate")
async def request_certificate(req: CertificateRequest):
    return await _save_request("certificate", req)


@router.post("/spare-parts")
async def request_spare_parts_alias(req: SparePartsRequest):
    return await _save_request("spare_parts", req)


@router.post("/spare_parts")
async def request_spare_parts(req: SparePartsRequest):
    return await _save_request("spare_parts", req)


@router.post("/amc")
async def request_amc(req: AMCRequest):
    return await _save_request("amc", req)


@router.post("/complaint")
async def request_complaint(req: ServiceRequestPayload):
    return await _save_request("complaint", req)


@router.post("/{form_type}")
async def create_service_request(form_type: str, req: ServiceRequestPayload):
    normalized_type = _normalize_form_type(
        form_type,
        fallback=_normalize_form_type(req.form_type or req.formType, "expert"),
    )
    return await _save_request(normalized_type, req)


@router.get("/all")
async def list_all_requests(limit: int = 50):
    rows = await _maybe_await(get_service_requests(limit=limit, offset=0))
    return {
        "requests": rows,
        "total": len(rows),
    }


@router.get("/")
async def list_service_requests(form_type: str | None = None, limit: int = 50, offset: int = 0):
    rows = await _maybe_await(
        get_service_requests(
            form_type=_normalize_form_type(form_type) if form_type else None,
            limit=limit,
            offset=offset,
        )
    )

    return {
        "requests": rows,
        "total": len(rows),
    }