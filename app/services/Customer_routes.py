
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr
import asyncpg
from app.database import verify_existing_customer, insert_customer, customer_email_exists

router = APIRouter(prefix="/customer", tags=["Customer"])


# ── Pydantic models ───────────────────────────────────────────

class ExistingCustomerCheck(BaseModel):
    name:         str
    company_name: str
    phone_number: str
    email:        EmailStr
    machine_name: str


class NewCustomerRegister(BaseModel):
    name:         str
    company_name: str
    phone_number: str
    email:        EmailStr


# ── POST /customer/check  (Existing Customer) ─────────────────
#    Matches ALL 4 fields: name, company_name, phone_number, email
#    Returns specific error message if any field doesn't match.

@router.post("/check")
async def check_existing_customer(body: ExistingCustomerCheck):

    customer, mismatches = await verify_existing_customer(
        name=         body.name,
        company_name= body.company_name,
        phone_number= body.phone_number,
        email=        body.email,
    )

    # Email not found at all
    if mismatches == ["email"]:
        raise HTTPException(
            status_code=404,
            detail=(
                "No account found with this email address. "
                "Please register as a New Customer first."
            ),
        )

    # Other fields don't match
    if mismatches:
        raise HTTPException(
            status_code=401,
            detail=(
                f"The following details do not match our records: "
                f"{', '.join(mismatches)}. Please check and try again."
            ),
        )

    # All 4 fields matched ✅
    return {
        "exists": True,
        "customer": {
            "id":           customer["id"],
            "name":         customer["name"],
            "company_name": customer["company_name"],
            "email":        customer["email"],
            "phone_number": customer["phone_number"],
            "machine_name": customer.get("machine_name") or "",
            "model_number": customer.get("model_number") or "",
            "customer_type": customer["customer_type"],
        },
    }


# ── POST /customer/register  (New Customer) ───────────────────
#    Saves new customer to DB.
#    Returns 409 if email already registered.

@router.post("/register")
async def register_new_customer(body: NewCustomerRegister):

    # Check duplicate email before inserting
    already_exists = await customer_email_exists(body.email)
    if already_exists:
        raise HTTPException(
            status_code=409,
            detail=(
                "This email is already registered. "
                "Please use the Existing Customer login instead."
            ),
        )

    try:
        customer = await insert_customer(
            name=         body.name,
            company_name= body.company_name,
            email=        body.email,
            phone_number= body.phone_number,
            customer_type="new",
        )
    except asyncpg.UniqueViolationError:
        # Race condition: two requests at the same time
        raise HTTPException(
            status_code=409,
            detail="This email is already registered. Please use the Existing Customer login.",
        )

    return {
        "registered": True,
        "customer": {
            "id":           customer["id"],
            "name":         customer["name"],
            "company_name": customer["company_name"],
            "phone_number": customer["phone_number"],
            "email":        customer["email"],
            "customer_type": customer["customer_type"],
        },
    }