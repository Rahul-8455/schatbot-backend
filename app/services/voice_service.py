"""Text-to-Speech (TTS) service using ElevenLabs.

This module provides a thin wrapper around the ElevenLabs API to generate
speech from text. Audio is buffered so API errors (e.g. 402 payment required)
surface before the HTTP response is committed.
"""
from elevenlabs.client import ElevenLabs
from elevenlabs.core.api_error import ApiError

from app.config import get_settings


def _elevenlabs_error_message(exc: ApiError) -> str:
    """Human-readable message from ElevenLabs ApiError body."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        detail = body.get("detail")
        if isinstance(detail, dict):
            return detail.get("message") or detail.get("type") or str(exc)
    return str(exc)


def synthesize_speech_to_mp3(text: str) -> bytes:
    """Generate MP3 bytes for the given text using ElevenLabs.

    Raises
    ------
    ApiError
        From ElevenLabs (e.g. 402 if the voice requires a paid plan).
    ValueError
        If ``ELEVENLABS_API_KEY`` is missing.
    """
    settings = get_settings()
    if not (settings.elevenlabs_api_key or "").strip():
        raise ValueError("ELEVENLABS_API_KEY is not set")

    client = ElevenLabs(api_key=settings.elevenlabs_api_key)
    voice_id = settings.elevenlabs_voice_id or "EXAVITQu4vr4xnSDxMaL"

    # stream=False → single request; join chunks so errors are raised here, not mid-HTTP-stream.
    audio_iter = client.generate(
        text=text,
        voice=voice_id,
        model="eleven_multilingual_v2",
        stream=False,
    )
    return b"".join(audio_iter)


def api_error_user_message(exc: ApiError) -> str:
    """Message safe to return to API clients (no stack traces)."""
    return _elevenlabs_error_message(exc)
