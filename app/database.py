"""PostgreSQL database initialization and helpers for SIPCON chatbot.

Covers:
- Customer registration / verification
- New-to-existing customer upgrade on verified return
- Lead capture
- Service request capture from dynamic forms
- Chat history storage
- Safe asyncpg pool management
"""
from __future__ import annotations

import json
import logging
from typing import Any

import asyncpg

from app.config import get_settings
from app.services.vector_store import init_store

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# PostgreSQL connection config
# ─────────────────────────────────────────────────────────────

def _get_db_config() -> dict[str, Any]:
    settings = get_settings()
    return {
        "host": settings.db_host,
        "port": settings.db_port,
        "database": settings.db_name,
        "user": settings.db_user,
        "password": settings.db_password,
    }


_pool: asyncpg.Pool | None = None


async def get_pool() -> asyncpg.Pool:
    """Return the global asyncpg connection pool."""
    global _pool

    if _pool is None:
        _pool = await asyncpg.create_pool(
            **_get_db_config(),
            min_size=1,
            max_size=10,
            command_timeout=60,
        )

    return _pool


async def close_pool() -> None:
    """Close the global asyncpg pool."""
    global _pool

    if _pool is not None:
        await _pool.close()
        _pool = None


# ─────────────────────────────────────────────────────────────
# General helpers
# ─────────────────────────────────────────────────────────────

def _normalize(value: str | None) -> str:
    return (value or "").strip().lower()


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _normalize_customer_type(value: str | None) -> str:
    raw = _normalize(value).replace("-", "_").replace(" ", "_")
    return "existing" if "existing" in raw else "new"


def _row_to_dict(row: asyncpg.Record | None) -> dict | None:
    if row is None:
        return None
    return dict(row)


def _safe_json(value: Any) -> str:
    try:
        return json.dumps(value or {}, ensure_ascii=False, default=str)
    except Exception:
        return "{}"


# ─────────────────────────────────────────────────────────────
# Init — called once on app startup
# ─────────────────────────────────────────────────────────────

async def init_db() -> None:
    """Initialize vector store and all database tables."""
    init_store()
    await _init_updated_at_function()
    await _init_customers_table()
    await _init_leads_table()
    await _init_service_requests_table()
    await _init_history_table()


async def _init_updated_at_function() -> None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE OR REPLACE FUNCTION update_updated_at_column()
            RETURNS TRIGGER AS $$
            BEGIN
                NEW.updated_at = NOW();
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )


# ─────────────────────────────────────────────────────────────
# Customers table
# ─────────────────────────────────────────────────────────────

async def _init_customers_table() -> None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS customers (
                id             SERIAL PRIMARY KEY,
                name           VARCHAR(255)  NOT NULL,
                company_name   VARCHAR(255)  NOT NULL,
                email          VARCHAR(255)  NOT NULL UNIQUE,
                phone_number   VARCHAR(50)   DEFAULT '',
                machine_name   VARCHAR(255)  DEFAULT '',
                model_number   VARCHAR(255)  DEFAULT '',
                customer_type  VARCHAR(20)   NOT NULL DEFAULT 'new'
                               CHECK (customer_type IN ('new', 'existing')),
                created_at     TIMESTAMPTZ   DEFAULT NOW(),
                updated_at     TIMESTAMPTZ   DEFAULT NOW()
            );
            """
        )

        # Safe migrations for older databases.
        await conn.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS phone_number VARCHAR(50) DEFAULT '';")
        await conn.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS machine_name VARCHAR(255) DEFAULT '';")
        await conn.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS model_number VARCHAR(255) DEFAULT '';")
        await conn.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS customer_type VARCHAR(20) DEFAULT 'new';")
        await conn.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW();")
        await conn.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT NOW();")

        await conn.execute("CREATE INDEX IF NOT EXISTS idx_customers_email_lower ON customers (LOWER(email));")

        await conn.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_trigger WHERE tgname = 'set_updated_at_customers'
                ) THEN
                    CREATE TRIGGER set_updated_at_customers
                        BEFORE UPDATE ON customers
                        FOR EACH ROW
                        EXECUTE FUNCTION update_updated_at_column();
                END IF;
            END;
            $$;
            """
        )


async def get_customer_by_email(email: str) -> dict | None:
    """Fetch a customer by email, without filtering by customer type."""
    email = _clean(email)
    if not email:
        return None

    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id, name, company_name, email, phone_number,
                   machine_name, model_number, customer_type,
                   created_at, updated_at
            FROM customers
            WHERE LOWER(email) = LOWER($1)
            LIMIT 1
            """,
            email,
        )
    return _row_to_dict(row)


async def customer_email_exists(email: str) -> bool:
    return await get_customer_by_email(email) is not None


async def verify_existing_customer(
    name: str,
    company_name: str,
    phone_number: str,
    email: str,
) -> tuple[dict | None, list[str]]:
    """Verify returning customer by email + name + company + phone.

    Returns:
        (customer, []) when verified
        (None, [fields...]) when mismatch or not found
    """
    customer = await get_customer_by_email(email)
    if not customer:
        return None, ["email"]

    mismatches: list[str] = []

    if _normalize(customer.get("name")) != _normalize(name):
        mismatches.append("name")
    if _normalize(customer.get("company_name")) != _normalize(company_name):
        mismatches.append("company name")
    if _normalize(customer.get("phone_number")) != _normalize(phone_number):
        mismatches.append("phone number")

    if mismatches:
        return None, mismatches

    return customer, []


async def upgrade_customer_to_existing(email: str) -> bool:
    """Promote a customer to existing after successful verification."""
    email = _clean(email)
    if not email:
        return False

    pool = await get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            UPDATE customers
            SET customer_type = 'existing'
            WHERE LOWER(email) = LOWER($1)
              AND customer_type = 'new'
            """,
            email,
        )
    return result == "UPDATE 1"


async def insert_customer(
    name: str,
    company_name: str,
    email: str,
    phone_number: str = "",
    machine_name: str = "",
    model_number: str = "",
    customer_type: str = "new",
) -> dict:
    """Insert a new customer. Raises UniqueViolationError on duplicate email."""
    pool = await get_pool()
    normalized_type = _normalize_customer_type(customer_type)

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO customers
                (name, company_name, email, phone_number,
                 machine_name, model_number, customer_type)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING id, name, company_name, email, phone_number,
                      machine_name, model_number, customer_type,
                      created_at, updated_at
            """,
            _clean(name),
            _clean(company_name),
            _clean(email),
            _clean(phone_number),
            _clean(machine_name),
            _clean(model_number),
            normalized_type,
        )
    return dict(row)


async def upsert_customer(
    name: str,
    company_name: str,
    email: str,
    phone_number: str = "",
    machine_name: str = "",
    model_number: str = "",
    customer_type: str = "new",
) -> dict:
    """Insert or update a customer by email.

    Useful for admin/import flows and safer CustomerGate retries.
    """
    pool = await get_pool()
    normalized_type = _normalize_customer_type(customer_type)

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO customers
                (name, company_name, email, phone_number,
                 machine_name, model_number, customer_type)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (email) DO UPDATE SET
                name = EXCLUDED.name,
                company_name = EXCLUDED.company_name,
                phone_number = EXCLUDED.phone_number,
                machine_name = COALESCE(NULLIF(EXCLUDED.machine_name, ''), customers.machine_name),
                model_number = COALESCE(NULLIF(EXCLUDED.model_number, ''), customers.model_number),
                customer_type = CASE
                    WHEN customers.customer_type = 'existing' THEN 'existing'
                    ELSE EXCLUDED.customer_type
                END
            RETURNING id, name, company_name, email, phone_number,
                      machine_name, model_number, customer_type,
                      created_at, updated_at
            """,
            _clean(name),
            _clean(company_name),
            _clean(email),
            _clean(phone_number),
            _clean(machine_name),
            _clean(model_number),
            normalized_type,
        )
    return dict(row)


async def update_customer_machine(
    email: str,
    machine_name: str = "",
    model_number: str = "",
) -> dict | None:
    """Update registered machine/model for a customer."""
    email = _clean(email)
    if not email:
        return None

    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE customers
            SET machine_name = COALESCE(NULLIF($2, ''), machine_name),
                model_number = COALESCE(NULLIF($3, ''), model_number)
            WHERE LOWER(email) = LOWER($1)
            RETURNING id, name, company_name, email, phone_number,
                      machine_name, model_number, customer_type,
                      created_at, updated_at
            """,
            email,
            _clean(machine_name),
            _clean(model_number),
        )
    return _row_to_dict(row)


# ─────────────────────────────────────────────────────────────
# Leads table
# ─────────────────────────────────────────────────────────────

async def _init_leads_table() -> None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS leads (
                id               SERIAL PRIMARY KEY,
                name             TEXT        NOT NULL,
                email            TEXT        NOT NULL,
                phone            TEXT        DEFAULT '',
                company          TEXT        DEFAULT '',
                product_interest TEXT        DEFAULT '',
                notes            TEXT        DEFAULT '',
                session_id       TEXT        DEFAULT '',
                source           TEXT        DEFAULT 'chatbot',
                created_at       TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        await conn.execute("ALTER TABLE leads ADD COLUMN IF NOT EXISTS source TEXT DEFAULT 'chatbot';")
        await conn.execute("CREATE INDEX IF NOT EXISTS idx_leads_email ON leads (LOWER(email));")
        await conn.execute("CREATE INDEX IF NOT EXISTS idx_leads_created_at ON leads (created_at DESC);")


async def insert_lead(
    name: str,
    email: str,
    phone: str = "",
    company: str = "",
    product_interest: str = "",
    notes: str = "",
    session_id: str = "",
    source: str = "chatbot",
) -> int:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO leads
                (name, email, phone, company,
                 product_interest, notes, session_id, source)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            RETURNING id
            """,
            _clean(name),
            _clean(email),
            _clean(phone),
            _clean(company),
            _clean(product_interest),
            _clean(notes),
            _clean(session_id),
            _clean(source) or "chatbot",
        )
    return int(row["id"])


async def get_all_leads(limit: int = 50, offset: int = 0) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT * FROM leads
            ORDER BY created_at DESC
            LIMIT $1 OFFSET $2
            """,
            max(1, min(int(limit), 500)),
            max(0, int(offset)),
        )
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────
# Service requests table
# ─────────────────────────────────────────────────────────────

async def _init_service_requests_table() -> None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS service_requests (
                id                SERIAL PRIMARY KEY,
                form_type         TEXT        NOT NULL DEFAULT 'default',
                name              TEXT        NOT NULL,
                email             TEXT        NOT NULL,
                phone             TEXT        DEFAULT '',
                company           TEXT        DEFAULT '',
                location          TEXT        DEFAULT '',
                preferred_date    TEXT        DEFAULT '',
                machine_model     TEXT        DEFAULT '',
                selected_machine  TEXT        DEFAULT '',
                problem_desc      TEXT        DEFAULT '',
                specific_part     TEXT        DEFAULT '',
                purpose           TEXT        DEFAULT '',
                amc_expiry        TEXT        DEFAULT '',
                measure_need      TEXT        DEFAULT '',
                message           TEXT        DEFAULT '',
                raw_payload       JSONB       DEFAULT '{}'::jsonb,
                status            TEXT        DEFAULT 'new',
                created_at        TIMESTAMPTZ DEFAULT NOW(),
                updated_at        TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        await conn.execute("CREATE INDEX IF NOT EXISTS idx_service_requests_email ON service_requests (LOWER(email));")
        await conn.execute("CREATE INDEX IF NOT EXISTS idx_service_requests_type ON service_requests (form_type);")
        await conn.execute("CREATE INDEX IF NOT EXISTS idx_service_requests_created_at ON service_requests (created_at DESC);")

        await conn.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_trigger WHERE tgname = 'set_updated_at_service_requests'
                ) THEN
                    CREATE TRIGGER set_updated_at_service_requests
                        BEFORE UPDATE ON service_requests
                        FOR EACH ROW
                        EXECUTE FUNCTION update_updated_at_column();
                END IF;
            END;
            $$;
            """
        )


async def insert_service_request(payload: dict[str, Any]) -> int:
    """Insert dynamic lead/service form payload from LeadForm.jsx."""
    payload = payload or {}

    form_type = _clean(payload.get("form_type") or payload.get("formType") or "default")
    selected_machine = _clean(
        payload.get("selected_machine")
        or payload.get("machine_interest")
        or payload.get("machine")
        or payload.get("prefill_model")
        or payload.get("machine_model")
    )

    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO service_requests
                (form_type, name, email, phone, company, location,
                 preferred_date, machine_model, selected_machine,
                 problem_desc, specific_part, purpose, amc_expiry,
                 measure_need, message, raw_payload)
            VALUES
                ($1, $2, $3, $4, $5, $6,
                 $7, $8, $9,
                 $10, $11, $12, $13,
                 $14, $15, $16::jsonb)
            RETURNING id
            """,
            form_type,
            _clean(payload.get("name")),
            _clean(payload.get("email")),
            _clean(payload.get("phone") or payload.get("phone_number")),
            _clean(payload.get("company") or payload.get("company_name")),
            _clean(payload.get("location")),
            _clean(payload.get("preferred_date")),
            _clean(payload.get("machine_model")),
            selected_machine,
            _clean(payload.get("problem_desc")),
            _clean(payload.get("specific_part")),
            _clean(payload.get("purpose")),
            _clean(payload.get("amc_expiry")),
            _clean(payload.get("measure_need")),
            _clean(payload.get("message")),
            _safe_json(payload),
        )

    return int(row["id"])


async def get_service_requests(limit: int = 50, offset: int = 0) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT * FROM service_requests
            ORDER BY created_at DESC
            LIMIT $1 OFFSET $2
            """,
            max(1, min(int(limit), 500)),
            max(0, int(offset)),
        )
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────
# Chat history table
# ─────────────────────────────────────────────────────────────

async def _init_history_table() -> None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id           SERIAL PRIMARY KEY,
                email        TEXT        NOT NULL,
                role         TEXT        NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                content      TEXT        NOT NULL,
                created_at   TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        await conn.execute("CREATE INDEX IF NOT EXISTS idx_history_email_created ON chat_history(email, created_at DESC);")


async def save_message(email: str, role: str, content: str) -> None:
    email = _clean(email).lower()
    content = str(content or "").strip()
    role = _normalize(role)

    if not email or not content:
        return
    if role not in {"user", "assistant", "system"}:
        role = "assistant"

    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO chat_history (email, role, content)
            VALUES ($1, $2, $3)
            """,
            email,
            role,
            content,
        )


async def get_history(email: str, limit: int = 20) -> list[dict]:
    email = _clean(email).lower()
    if not email:
        return []

    limit = max(1, min(int(limit or 20), 100))

    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT role, content, created_at
            FROM chat_history
            WHERE email = $1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            email,
            limit,
        )

    return [
        {"role": r["role"], "content": r["content"], "created_at": r["created_at"]}
        for r in reversed(rows)
    ]


async def clear_history(email: str) -> None:
    email = _clean(email).lower()
    if not email:
        return

    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM chat_history WHERE email = $1", email)


async def prune_history(email: str, keep_last: int = 50) -> None:
    """Keep only the latest N history rows for one email."""
    email = _clean(email).lower()
    keep_last = max(1, int(keep_last or 50))
    if not email:
        return

    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            DELETE FROM chat_history
            WHERE id IN (
                SELECT id FROM (
                    SELECT id,
                           ROW_NUMBER() OVER (ORDER BY created_at DESC) AS rn
                    FROM chat_history
                    WHERE email = $1
                ) t
                WHERE t.rn > $2
            )
            """,
            email,
            keep_last,
        )