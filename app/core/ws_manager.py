"""WebSocket connection manager for SIPCON chatbot.

Responsibilities:
- Accept and track WebSocket connections.
- Send JSON event envelopes safely.
- Remove disconnected sockets automatically.
- Provide helper methods for common chatbot events.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import WebSocket
from starlette.websockets import WebSocketState

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(value: Any) -> str:
    """Fallback serializer for datetime, UUID, Decimal, etc."""
    try:
        return str(value)
    except Exception:
        return "<unserializable>"


@dataclass
class ManagedConnection:
    websocket: WebSocket
    connection_id: str = field(default_factory=lambda: str(uuid4()))
    connected_at: str = field(default_factory=_utc_now_iso)
    email: str = ""
    customer_type: str = "new"


class ConnectionManager:
    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []
        self._metadata: dict[int, ManagedConnection] = {}
        self._lock = asyncio.Lock()

    # ─────────────────────────────────────────────────────────
    # Connection lifecycle
    # ─────────────────────────────────────────────────────────

    async def connect(
        self,
        websocket: WebSocket,
        *,
        email: str = "",
        customer_type: str = "new",
    ) -> str:
        """Accept and register a WebSocket connection."""
        await websocket.accept()

        managed = ManagedConnection(
            websocket=websocket,
            email=(email or "").strip().lower(),
            customer_type="existing" if "existing" in str(customer_type).lower() else "new",
        )

        async with self._lock:
            if websocket not in self.active_connections:
                self.active_connections.append(websocket)
            self._metadata[id(websocket)] = managed

        logger.info(
            "WebSocket connected: %s active=%s",
            managed.connection_id,
            len(self.active_connections),
        )

        return managed.connection_id

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a WebSocket connection from tracking."""
        try:
            self.active_connections.remove(websocket)
        except ValueError:
            pass

        managed = self._metadata.pop(id(websocket), None)
        if managed:
            logger.info(
                "WebSocket disconnected: %s active=%s",
                managed.connection_id,
                len(self.active_connections),
            )

    async def disconnect_all(self) -> None:
        """Close and clear all active connections."""
        async with self._lock:
            connections = list(self.active_connections)

        for websocket in connections:
            try:
                await websocket.close()
            except Exception:
                pass
            self.disconnect(websocket)

    def connection_count(self) -> int:
        return len(self.active_connections)

    def get_connection_info(self, websocket: WebSocket) -> dict[str, Any]:
        managed = self._metadata.get(id(websocket))
        if not managed:
            return {}

        return {
            "connection_id": managed.connection_id,
            "connected_at": managed.connected_at,
            "email": managed.email,
            "customer_type": managed.customer_type,
        }

    # ─────────────────────────────────────────────────────────
    # Low-level send helpers
    # ─────────────────────────────────────────────────────────

    def _is_socket_connected(self, websocket: WebSocket) -> bool:
        return (
            websocket.client_state == WebSocketState.CONNECTED
            and websocket.application_state == WebSocketState.CONNECTED
        )

    async def send_personal_message(self, message: str, websocket: WebSocket) -> bool:
        """Send plain text. Prefer send_envelope for chatbot UI events."""
        if not self._is_socket_connected(websocket):
            self.disconnect(websocket)
            return False

        try:
            await websocket.send_text(str(message))
            return True
        except Exception as exc:
            logger.warning("WebSocket plain send failed: %s", exc)
            self.disconnect(websocket)
            return False

    async def send_json(self, payload: dict[str, Any], websocket: WebSocket) -> bool:
        """Send a JSON object safely."""
        if not self._is_socket_connected(websocket):
            self.disconnect(websocket)
            return False

        try:
            await websocket.send_text(
                json.dumps(payload, ensure_ascii=False, default=_json_default)
            )
            return True
        except Exception as exc:
            logger.warning("WebSocket JSON send failed: %s", exc)
            self.disconnect(websocket)
            return False

    async def send_envelope(
        self,
        event_type: str,
        data: dict[str, Any] | None,
        websocket: WebSocket,
    ) -> bool:
        """Send a standard UI event envelope.

        Frontend expects:
        {
          "type": "text_delta" | "ui_card" | "lead_form" | "done" | "error" | "status",
          ...
        }
        """
        payload = {
            "type": event_type,
            "timestamp": _utc_now_iso(),
            **(data or {}),
        }
        return await self.send_json(payload, websocket)

    async def broadcast(self, message: str) -> None:
        """Broadcast plain text to all connections."""
        async with self._lock:
            connections = list(self.active_connections)

        disconnected: list[WebSocket] = []

        for connection in connections:
            ok = await self.send_personal_message(message, connection)
            if not ok:
                disconnected.append(connection)

        for conn in disconnected:
            self.disconnect(conn)

    async def broadcast_envelope(
        self,
        event_type: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Broadcast a JSON envelope to all connections."""
        async with self._lock:
            connections = list(self.active_connections)

        disconnected: list[WebSocket] = []

        for connection in connections:
            ok = await self.send_envelope(event_type, data or {}, connection)
            if not ok:
                disconnected.append(connection)

        for conn in disconnected:
            self.disconnect(conn)

    # ─────────────────────────────────────────────────────────
    # Chatbot event helpers
    # ─────────────────────────────────────────────────────────

    async def send_status(self, websocket: WebSocket, message: str) -> bool:
        return await self.send_envelope(
            "status",
            {"message": message or ""},
            websocket,
        )

    async def send_text_delta(self, websocket: WebSocket, content: str) -> bool:
        if not content:
            return True
        return await self.send_envelope(
            "text_delta",
            {"content": content},
            websocket,
        )

    async def send_card(self, websocket: WebSocket, card: dict[str, Any]) -> bool:
        return await self.send_envelope(
            "ui_card",
            {"data": card},
            websocket,
        )

    async def send_cards(self, websocket: WebSocket, cards: list[dict[str, Any]]) -> bool:
        ok = True
        for card in cards or []:
            sent = await self.send_card(websocket, card)
            ok = ok and sent
            if not sent:
                break
        return ok

    async def send_lead_form(
        self,
        websocket: WebSocket,
        *,
        form_type: str,
        message: str = "",
        prefill_model: str = "",
        prefill_name: str = "",
        prefill_company: str = "",
        prefill_phone: str = "",
        prefill_email: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        return await self.send_envelope(
            "lead_form",
            {
                "formType": form_type,
                "form_type": form_type,
                "message": message,
                "prefill_model": prefill_model,
                "prefill_name": prefill_name,
                "prefill_company": prefill_company,
                "prefill_phone": prefill_phone,
                "prefill_email": prefill_email,
                "metadata": metadata or {},
            },
            websocket,
        )

    async def send_done(
        self,
        websocket: WebSocket,
        *,
        clean_text: str = "",
        suggested_replies: list[Any] | None = None,
        cards: list[dict[str, Any]] | None = None,
        analysis: dict[str, Any] | None = None,
        sources: list[dict[str, Any]] | None = None,
        intent: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        return await self.send_envelope(
            "done",
            {
                "clean_text": clean_text or "",
                "suggested_replies": suggested_replies or [],
                "cards": cards or [],
                "analysis": analysis or {},
                "sources": sources or [],
                "intent": intent,
                "metadata": metadata or {},
            },
            websocket,
        )

    async def send_error(
        self,
        websocket: WebSocket,
        message: str = "Something went wrong. Please try again.",
        *,
        code: str = "websocket_error",
        recoverable: bool = True,
    ) -> bool:
        return await self.send_envelope(
            "error",
            {
                "message": message,
                "code": code,
                "recoverable": recoverable,
            },
            websocket,
        )


manager = ConnectionManager()