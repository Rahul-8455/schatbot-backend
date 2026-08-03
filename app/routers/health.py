"""Health check endpoint."""
from fastapi import APIRouter
import os

from app.config import get_settings
from app.models import HealthResponse
from app.services.vector_store import count_chunks

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health():
    settings = get_settings()
    db_status = "down"
    chunks = 0
    try:
        c = count_chunks()
        if c > 0:
            db_status = "up"
            chunks = c
        else:
            db_status = "empty"
    except Exception:
        db_status = "down"
    provider = "bedrock" if settings.use_bedrock else "openai"
    return HealthResponse(
        status="ok",
        database=db_status,
        embedding_provider=provider,
        chunks_indexed=chunks,
    )
