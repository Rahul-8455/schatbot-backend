"""Application configuration loaded from environment variables.

Supports:
- PostgreSQL connection values or DATABASE_URL
- OpenAI / Assistants
- RAG settings
- Frontend CORS origins
- n8n webhook integration
- Upload and knowledge-base paths
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from env variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ─────────────────────────────────────────────────────────
    # API
    # ─────────────────────────────────────────────────────────

    app_name: str = "ChatBot-Awwa RAG API"
    debug: bool = False
    environment: str = "development"

    # Comma-separated string is accepted in .env:
    # CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
    cors_origins: list[str] | str = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

    # ─────────────────────────────────────────────────────────
    # Database
    # ─────────────────────────────────────────────────────────

    # Optional full URL. If blank, database_url is built from fields below.
    db_url: str = ""
    database_url_env: str = ""

    db_host: str = "pgvector-db"
    db_port: int = 5432
    db_name: str = "sip_db"
    db_user: str = "postgres"
    db_password: str = "evoke"

    db_min_pool_size: int = 2
    db_max_pool_size: int = 10

    @property
    def database_url(self) -> str:
        """Return a PostgreSQL URL for asyncpg-compatible usage."""
        explicit = self.db_url or self.database_url_env
        if explicit:
            return explicit
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    # ─────────────────────────────────────────────────────────
    # OpenAI
    # ─────────────────────────────────────────────────────────

    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Existing customer / Ananya
    openai_assistant_id: str = "asst_fLXs4t6oN4poBZFYhN1iCEcG"

    # New customer / Priya
    openai_new_customer_assistant_id: str = "asst_X2kgpNJTazzDRhRz9l39ws5A"

    # ─────────────────────────────────────────────────────────
    # Optional AWS Bedrock
    # ─────────────────────────────────────────────────────────

    use_bedrock: bool = False
    aws_region: str = "us-east-1"
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    bedrock_chat_model_id: str = "anthropic.claude-3-haiku-20240307-v1:0"

    # ─────────────────────────────────────────────────────────
    # RAG
    # ─────────────────────────────────────────────────────────

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    embedding_dim: int = 1536
    knowledge_base_dir: str = "knowledge_base"

    # ─────────────────────────────────────────────────────────
    # Uploads
    # ─────────────────────────────────────────────────────────

    max_upload_mb: int = 20
    allowed_extensions: set[str] | str = {"pdf", "docx", "txt", "md"}

    # ─────────────────────────────────────────────────────────
    # ElevenLabs TTS
    # ─────────────────────────────────────────────────────────

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"

    # ─────────────────────────────────────────────────────────
    # n8n / automation
    # ─────────────────────────────────────────────────────────

    n8n_webhook_url: str = ""

    # ─────────────────────────────────────────────────────────
    # Chatbot behavior
    # ─────────────────────────────────────────────────────────

    max_message_length: int = 2000
    max_history_chars: int = 8000
    default_customer_type: str = "new"

    # ─────────────────────────────────────────────────────────
    # Validators
    # ─────────────────────────────────────────────────────────

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: Any) -> list[str]:
        if value is None or value == "":
            return ["*"]

        if isinstance(value, str):
            raw = value.strip()
            if raw == "*":
                return ["*"]
            return [item.strip() for item in raw.split(",") if item.strip()]

        if isinstance(value, (list, tuple, set)):
            cleaned = [str(item).strip() for item in value if str(item).strip()]
            return cleaned or ["*"]

        return ["*"]

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def parse_allowed_extensions(cls, value: Any) -> set[str]:
        if value is None or value == "":
            return {"pdf", "docx", "txt", "md"}

        if isinstance(value, str):
            return {
                item.strip().lower().lstrip(".")
                for item in value.split(",")
                if item.strip()
            }

        if isinstance(value, (list, tuple, set)):
            return {str(item).strip().lower().lstrip(".") for item in value if str(item).strip()}

        return {"pdf", "docx", "txt", "md"}

    @field_validator("environment", mode="before")
    @classmethod
    def normalize_environment(cls, value: Any) -> str:
        raw = str(value or "development").strip().lower()
        if raw in {"prod", "production"}:
            return "production"
        if raw in {"stage", "staging"}:
            return "staging"
        return "development"

    @field_validator("default_customer_type", mode="before")
    @classmethod
    def normalize_customer_type(cls, value: Any) -> str:
        raw = str(value or "new").strip().lower()
        return "existing" if "existing" in raw else "new"


@lru_cache
def get_settings() -> Settings:
    """Cached settings object."""
    return Settings()