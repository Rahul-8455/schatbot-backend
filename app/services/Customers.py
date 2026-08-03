"""Customer check and registration endpoints for CustomerGate."""
# pyrefly: ignore [missing-import]
from __future__ import annotations

import logging
import re
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.database import (
    verify_existing_customer,
    insert_customer,
    customer_email_exists,
    upgrade_customer_to_existing,
    get_customer_by_email,
)

# Optional helpers exist in the upgraded database.py.  The fallback keeps this
# router compatible if an older database.py is still temporarily in use.
try:  # pragma: no cover - compatibility guard
    from app.database import update_customer_machine, upsert_customer
except Exception:  # pragma: no cover - compatibility guard
    update_customer_machine = None
    upsert_customer = None


router = APIRouter(prefix="/customer", tags=["customer"])
logger = logging.getLogger(__name__)


# ── Request/Response Models ──────────────────────────────────────────────────

class CheckCustomerRequest(BaseModel):
    """Verify an existing customer before opening support mode."""

    name: str = Field(..., min_length=1, max_length=255)
    company_name: str = Field(..., min_length=1, max_length=255)
    phone_number: str = Field(..., min_length=7, max_length=50)
    email: str = Field(..., min_length=3, max_length=255)
    machine_name: str = Field("", max_length=255)
    model_number: str = Field("", max_length=255)


class RegisterCustomerRequest(BaseModel):
    """Register a new customer before opening sales mode."""

    name: str = Field(..., min_length=1, max_length=255)
    company_name: str = Field(..., min_length=1, max_length=255)
    phone_number: str = Field(..., min_length=7, max_length=50)
    email: str = Field(..., min_length=3, max_length=255)
    machine_name: str = Field("", max_length=255)
    model_number: str = Field("", max_length=255)


# ── Validation / Normalisation Helpers ───────────────────────────────────────

_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_PHONE_RE = re.compile(r"^\+?[\d\s\-()]{7,}$")


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _clean_email(value: Any) -> str:
    return _clean(value).lower()


def _validate_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(email or ""))


def _validate_phone(phone: str) -> bool:
    return bool(_PHONE_RE.match(phone or ""))


def _validate_required_customer_fields(*, name: str, company_name: str, phone_number: str, email: str) -> None:
    missing = []
    if not name:
        missing.append("name")
    if not company_name:
        missing.append("company_name")
    if not phone_number:
        missing.append("phone_number")
    if not email:
        missing.append("email")

    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required field(s): {', '.join(missing)}",
        )

    if not _validate_email(email):
        raise HTTPException(status_code=400, detail="Invalid email format")

    if not _validate_phone(phone_number):
        raise HTTPException(status_code=400, detail="Invalid phone format")


def _public_customer(customer: dict | None, customer_type: Optional[str] = None) -> dict:
    """Return a clean frontend-safe customer object."""
    if not customer:
        return {}

    resolved_type = customer_type or customer.get("customer_type") or "new"
    if str(resolved_type).lower() not in {"new", "existing"}:
        resolved_type = "new"

    return {
        "id": customer.get("id"),
        "name": customer.get("name") or "",
        "company_name": customer.get("company_name") or "",
        "phone_number": customer.get("phone_number") or "",
        "email": customer.get("email") or "",
        "machine_name": customer.get("machine_name") or "",
        "model_number": customer.get("model_number") or "",
        "customer_type": resolved_type,
    }


async def _maybe_update_machine(email: str, machine_name: str = "", model_number: str = "") -> dict | None:
    """Update machine fields when supplied, then return the latest customer row."""
    machine_name = _clean(machine_name)
    model_number = _clean(model_number)

    if (machine_name or model_number) and update_customer_machine:
        try:
            await update_customer_machine(email=email, machine_name=machine_name, model_number=model_number)
        except TypeError:
            # Older helper signatures may not use keyword args.
            await update_customer_machine(email, machine_name, model_number)
        except Exception as exc:  # Do not block login because of optional machine update.
            logger.warning("Could not update machine details for %s: %s", email, exc)

    return await get_customer_by_email(email)


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/check")
async def check_customer(req: CheckCustomerRequest):
    """
    Existing-customer login.

    Verifies name, company, phone and email.  If the same person previously
    registered as a new customer, they are promoted to existing after a
    successful match.  Optional machine/model values are saved when provided.
    """
    try:
        name = _clean(req.name)
        company_name = _clean(req.company_name)
        phone_number = _clean(req.phone_number)
        email = _clean_email(req.email)
        machine_name = _clean(req.machine_name)
        model_number = _clean(req.model_number)

        _validate_required_customer_fields(
            name=name,
            company_name=company_name,
            phone_number=phone_number,
            email=email,
        )

        customer, mismatches = await verify_existing_customer(
            name=name,
            company_name=company_name,
            phone_number=phone_number,
            email=email,
        )

        if not customer:
            if mismatches == ["email"]:
                logger.info("Existing customer check failed: %s not found", email)
                raise HTTPException(
                    status_code=404,
                    detail="Email not found in our records. Please register as a New Customer to continue.",
                )

            logger.warning("Existing customer mismatch for %s: %s", email, mismatches)
            raise HTTPException(
                status_code=403,
                detail=f"The {', '.join(mismatches)} provided does not match our records.",
            )

        upgraded = await upgrade_customer_to_existing(email)
        latest = await _maybe_update_machine(email, machine_name, model_number) or customer
        latest["customer_type"] = "existing"

        return {
            "status": "ok",
            "customer": _public_customer(latest, "existing"),
            "was_existing": True,
            "upgraded": bool(upgraded),
            "message": "Existing customer verified successfully.",
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error in check_customer: %s", exc)
        raise HTTPException(status_code=500, detail="An internal server error occurred.")


@router.post("/register")
async def register_customer(req: RegisterCustomerRequest):
    """
    New-customer registration.

    Duplicate email is handled safely:
    - if the submitted details match the existing row, return that row and let
      the frontend continue;
    - if details do not match, return 409 instead of overwriting somebody else's
      customer record.
    """
    try:
        name = _clean(req.name)
        company_name = _clean(req.company_name)
        phone_number = _clean(req.phone_number)
        email = _clean_email(req.email)
        machine_name = _clean(req.machine_name)
        model_number = _clean(req.model_number)

        _validate_required_customer_fields(
            name=name,
            company_name=company_name,
            phone_number=phone_number,
            email=email,
        )

        if await customer_email_exists(email):
            customer, mismatches = await verify_existing_customer(
                name=name,
                company_name=company_name,
                phone_number=phone_number,
                email=email,
            )

            if customer and not mismatches:
                # Same user came through the new-customer button.  Continue
                # without creating duplicate rows.
                latest = await _maybe_update_machine(email, machine_name, model_number) or customer
                resolved_type = latest.get("customer_type") or "new"
                return {
                    "status": "ok",
                    "customer": _public_customer(latest, resolved_type),
                    "was_existing": resolved_type == "existing",
                    "message": "This email is already registered. Continuing with your existing profile.",
                }

            raise HTTPException(
                status_code=409,
                detail="This email is already registered. Please login as an Existing Customer or check the entered details.",
            )

        if upsert_customer:
            # Prefer the upgraded database helper when available.
            try:
                customer = await upsert_customer(
                    name=name,
                    company_name=company_name,
                    email=email,
                    phone_number=phone_number,
                    machine_name=machine_name,
                    model_number=model_number,
                    customer_type="new",
                )
            except TypeError:
                customer = await insert_customer(
                    name=name,
                    company_name=company_name,
                    email=email,
                    phone_number=phone_number,
                    machine_name=machine_name,
                    model_number=model_number,
                    customer_type="new",
                )
        else:
            customer = await insert_customer(
                name=name,
                company_name=company_name,
                email=email,
                phone_number=phone_number,
                machine_name=machine_name,
                model_number=model_number,
                customer_type="new",
            )

        return {
            "status": "ok",
            "customer": _public_customer(customer, "new"),
            "was_existing": False,
            "message": "New customer registered successfully.",
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error in register_customer: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to register customer.")


@router.get("/by-email/{email}")
async def get_customer(email: str):
    """Small helper endpoint for restoring a saved frontend session."""
    clean_email = _clean_email(email)
    if not clean_email or not _validate_email(clean_email):
        raise HTTPException(status_code=400, detail="Invalid email format")

    customer = await get_customer_by_email(clean_email)
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")

    return {
        "status": "ok",
        "customer": _public_customer(customer),
    }