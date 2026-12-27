"""Abstract transport protocol implemented by LiveKitBridge (and test fakes)."""

from __future__ import annotations

from typing import Any, Protocol


class RoomTransport(Protocol):
    """Outbound media/data transport attached to a RoomManager room."""

    async def send_translated_audio(self, target_peer_id: str, pcm_24k: bytes) -> None:
        """Deliver 24kHz mono int16 PCM audio destined exclusively for target_peer_id."""
        ...

    async def send_caption(self, payload: dict[str, Any]) -> None:
        """Broadcast live source/translated caption payload."""
        ...

    async def send_control_state(self, state: dict[str, Any]) -> None:
        """Broadcast room translation state/config snapshot."""
        ...

    async def send_status(self, payload: dict[str, Any]) -> None:
        """Broadcast live translation health/quota/reconnect alerts (`lk.status`)."""
        ...

    async def clear_outbound_audio(self, target_peer_id: str) -> None:
        """Flush any queued outbound audio in the transport (e.g. on interruption)."""
        ...

    async def set_ducking(self, target_peer_id: str, enabled: bool, gain: float) -> None:
        """Notify transport of ducking setting changes for a target peer."""
        ...
