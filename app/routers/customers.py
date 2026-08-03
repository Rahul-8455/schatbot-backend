"""Customer check and registration endpoints for CustomerGate."""
# pyrefly: ignore [missing-import]
from fastapi import APIRouter, HTTPException
# pyrefly: ignore [missing-import]
from pydantic import BaseModel
import re
import logging

from app.database import (
    verify_existing_customer,
    insert_customer,
    customer_email_exists,
    upgrade_customer_to_existing,
    get_customer_by_email,
)

router = APIRouter(prefix="/customer", tags=["customer"])
logger = logging.getLogger(__name__)

# ── Request/Response Models ──────────────────────────────────

class CheckCustomerRequest(BaseModel):
    """Check if an existing customer is registered."""
    name: str
    company_name: str
    phone_number: str
    email: str
    machine_name: str = ""
    model_number: str = ""


class RegisterCustomerRequest(BaseModel):
    """Register a new customer."""
    name: str
    company_name: str
    phone_number: str
    email: str


# ── Validation Helpers ──────────────────────────────────────

def _validate_email(email: str) -> bool:
    """Validate email format."""
    pattern = r'^[^\s@]+@[^\s@]+\.[^\s@]+$'
    return bool(re.match(pattern, email))


def _validate_phone(phone: str) -> bool:
    """Validate phone format."""
    pattern = r'^\+?[\d\s\-()]{7,}$'
    return bool(re.match(pattern, phone))


# ── Endpoints ────────────────────────────────────────────────

@router.post("/check")
async def check_customer(req: CheckCustomerRequest):
    """
    Check if an existing customer is registered.
    Verify against all 4 fields: name, company_name, phone_number, email.
    Returns customer details if found, 404 if not found.
    """
    try:
        # Basic validation
        email = req.email.strip()
        name = req.name.strip()
        company_name = req.company_name.strip()
        phone_number = req.phone_number.strip()

        if not email or not name or not company_name or not phone_number:
            raise HTTPException(status_code=400, detail="Name, Company, Phone, and Email are required")

        if not _validate_email(email):
            raise HTTPException(status_code=400, detail="Invalid email format")

        if not _validate_phone(phone_number):
            raise HTTPException(status_code=400, detail="Invalid phone format")

        # Verify existing customer using all 4 fields
        customer, mismatches = await verify_existing_customer(
            name, company_name, phone_number, email
        )

        if not customer:
            if mismatches == ["email"]:
                logger.info(f"Customer check failed: {email} not found")
                raise HTTPException(
                    status_code=404,
                    detail="Email not found in our records. Please register as a New Customer to continue."
                )
            else:
                logger.warning(f"Mismatch for {email}: {mismatches}")
                raise HTTPException(
                    status_code=403,
                    detail=f"The {', '.join(mismatches)} provided does not match our records."
                )

        # Upgrade 'new' → 'existing' on first verified return visit.
        # This is a no-op if the row is already 'existing'.
        await upgrade_customer_to_existing(email)

        # Re-fetch updated customer_type so the frontend gets 'existing'
        customer["customer_type"] = "existing"

        return {
            "status": "ok",
            "customer": customer,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in check_customer: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")


@router.post("/register")
async def register_customer(req: RegisterCustomerRequest):
    """
    Register a new customer.
    Returns the created customer record.
    """
    try:
        # Validation
        email = req.email.strip()
        name = req.name.strip()
        company = req.company_name.strip()
        phone = req.phone_number.strip()

        if not all([email, name, company, phone]):
            raise HTTPException(status_code=400, detail="All fields are required")

        if not _validate_email(email):
            raise HTTPException(status_code=400, detail="Invalid email format")

        if not _validate_phone(phone):
            raise HTTPException(status_code=400, detail="Invalid phone format")

        # Check if email already exists
        if await customer_email_exists(email):
            existing_cust = await get_customer_by_email(email)
            if existing_cust:
                await upgrade_customer_to_existing(email)
                existing_cust["customer_type"] = "existing"
                existing_cust["welcome_message"] = "You have an already existing customer account. How can I help with your SIPCON machine today?"
                logger.info(f"Existing customer {email} logged in via new customer form.")
                return {
                    "status": "ok",
                    "customer": existing_cust,
                    "message": "You have an already existing customer account.",
                    "was_existing": True
                }
            else:
                raise HTTPException(
                    status_code=409,
                    detail="This email is already registered. Please login as an Existing Customer."
                )

        # Insert new customer
        customer = await insert_customer(
            name=name,
            company_name=company,
            email=email,
            phone_number=phone,
            customer_type="new",
        )

        return {
            "status": "ok",
            "customer": customer,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in register_customer: {e}")
        raise HTTPException(status_code=500, detail="Failed to register customer.")
