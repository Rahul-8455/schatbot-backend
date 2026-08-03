"""FastAPI application entrypoint for the ChatBot-Awwa RAG backend."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.database import close_pool, init_db
from app.routers import chat, customers, documents, health, leads

try:
    # Optional: keep compatibility if your project still has this file.
    from app.routers import service_requests as service_requests_module
except Exception:  # pragma: no cover
    service_requests_module = None


settings = get_settings()
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
)


# ─────────────────────────────────────────────────────────────
# CORS
# ─────────────────────────────────────────────────────────────

def _cors_origins() -> list[str]:
    """Allow local frontend + optional configured origins.

    If config has cors_origins, it may be a comma-separated string or list.
    Falls back to "*" for your current development setup.
    """
    configured = getattr(settings, "cors_origins", None)

    if isinstance(configured, str) and configured.strip():
        return [item.strip() for item in configured.split(",") if item.strip()]

    if isinstance(configured, (list, tuple)) and configured:
        return [str(item).strip() for item in configured if str(item).strip()]

    return ["*"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# Router registration
# ─────────────────────────────────────────────────────────────

_INCLUDED_ROUTER_KEYS: set[str] = set()


def _router_key(router_obj: Any) -> str:
    prefix = getattr(router_obj, "prefix", "") or ""
    tags = ",".join(getattr(router_obj, "tags", []) or [])
    return f"{prefix}|{tags}|{id(router_obj)}"


def include_router_safe(router_obj: Any, label: str) -> None:
    """Include a router without crashing the app on optional modules."""
    if not router_obj:
        logger.warning("Router skipped: %s is missing.", label)
        return

    key = _router_key(router_obj)
    if key in _INCLUDED_ROUTER_KEYS:
        logger.info("Router already included, skipping duplicate: %s", label)
        return

    app.include_router(router_obj)
    _INCLUDED_ROUTER_KEYS.add(key)
    logger.info("Router included: %s", label)


include_router_safe(health.router, "health")
include_router_safe(chat.router, "chat")
include_router_safe(documents.router, "documents")
include_router_safe(customers.router, "customers")
include_router_safe(leads.router, "leads")

# If upgraded leads.py exposes a second service router, include it.
# If your project uses a separate app/routers/service_requests.py, include that instead.
lead_service_router = getattr(leads, "service_requests_router", None)
separate_service_router = getattr(service_requests_module, "router", None) if service_requests_module else None

if lead_service_router:
    include_router_safe(lead_service_router, "service_requests_from_leads")
elif separate_service_router:
    include_router_safe(separate_service_router, "service_requests")
else:
    logger.info("No separate service request router found. This is OK if leads.py handles all forms.")


# ─────────────────────────────────────────────────────────────
# Startup / shutdown
# ─────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup() -> None:
    """Initialize database and vector store.

    The app still starts if DB init fails, so the frontend can load and
    /health can show the database problem.
    """
    try:
        await init_db()
        logger.info("Database initialized successfully.")
    except Exception as exc:
        logger.warning(
            "Database init skipped or failed. App will run; /health may show database down: %s",
            exc,
        )


@app.on_event("shutdown")
async def shutdown() -> None:
    """Close DB connection pool cleanly."""
    try:
        await close_pool()
        logger.info("Database pool closed.")
    except Exception as exc:
        logger.warning("Database pool close failed: %s", exc)


# ─────────────────────────────────────────────────────────────
# Static frontend
# ─────────────────────────────────────────────────────────────

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
ASSETS_DIR = STATIC_DIR / "assets"

if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


@app.get("/")
def root() -> dict:
    """Simple root endpoint."""
    return {
        "service": settings.app_name,
        "status": "ok",
        "docs": "/docs",
        "chat_ui": "/ui",
        "websocket": "/chat/ws",
    }


@app.get("/ui")
def chat_ui():
    """Serve the compiled React chat UI."""
    index_path = STATIC_DIR / "index.html"

    if not index_path.is_file():
        return {
            "detail": "Chat UI not found. Build frontend and copy dist files to backend/static.",
            "expected_file": str(index_path),
        }

    return FileResponse(index_path)


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    """Serve React SPA routes if static UI is available.

    API routes are already registered above, so this only helps browser refresh
    for frontend paths.
    """
    index_path = STATIC_DIR / "index.html"

    if index_path.is_file() and not full_path.startswith(("api/", "chat/", "docs", "openapi.json")):
        return FileResponse(index_path)

    return {
        "detail": "Not found",
        "path": full_path,
    }