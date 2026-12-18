"""WebRTC audio command handling for :class:`~cyberwave.driver.BaseDriver` subclasses.

Subscribe to ``start_audio`` / ``stop_audio`` on the twin MQTT command topic and
publish status responses. Pair with :class:`~cyberwave.driver.BaseDriver` and
the ``cyberwave`` client's twin audio streaming APIs.

The subscription uses its own MQTT subscriber slot (``audio_commands``), so it
never replaces the driver's own command dispatch on the same topic.
:class:`~cyberwave.driver.MicrophoneMixin` builds on it: its start/stop hooks
act on the microphones' WebRTC uplinks and chain to ``super()``.

Usage::

    from cyberwave.driver import BaseDriver, AudioStreamMixin

    class MyDriver(AudioStreamMixin, BaseDriver):
        async def on_register_callbacks(self) -> None:
            await self.register_audio_commands_async()

        async def _on_start_audio_async(self) -> None:
            await self._start_audio_streamer()

        async def _on_stop_audio_async(self) -> None:
            await self._audio_streamer.stop()
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import abstractmethod
from typing import Any

logger = logging.getLogger(__name__)

_AUDIO_COMMANDS_KEY = "audio_commands"

_AUDIO_TYPE_MAP: dict[str, str] = {
    "start_audio": "audio_started",
    "stop_audio": "audio_stopped",
}


class AudioStreamMixin:
    """Mixin for :class:`~cyberwave.driver.BaseDriver` subclasses that stream audio.

    Provides:

    - MQTT command subscription (``start_audio`` / ``stop_audio``)
    - Status response publishing (``{command}/status`` topics)
    - Lifecycle state transitions (``ACTIVE`` <-> ``INACTIVE``)
    - ``_audio_streaming_active`` state flag

    Implement :meth:`_on_start_audio_async` and :meth:`_on_stop_audio_async`
    using the bound twin / ``cyberwave`` client.

    Relies on :class:`~cyberwave.driver.BaseDriver`: ``_cw``, ``twin_uuid``,
    ``_mqtt_prefix``, :meth:`~cyberwave.driver.base.BaseDriver._transition_to`.
    """

    _audio_streaming_active: bool = False
    #: ``source_type`` values whose audio commands are honoured (a missing
    #: ``source_type`` counts as ``tele``); ``None`` accepts every source.
    AUDIO_COMMAND_SOURCE_TYPES: frozenset[str] | None = frozenset({"tele"})
    #: Move the driver's lifecycle to ``ACTIVE`` / ``INACTIVE`` on start/stop.
    #: Right when the audio is the device; a robot driver sets ``False``.
    AUDIO_COMMANDS_DRIVE_LIFECYCLE: bool = True
    _audio_commands_registered: bool = False
    #: The last ``start_audio`` / ``stop_audio`` payload, readable from the hooks
    #: (e.g. ``data.sensor`` naming one microphone or speaker).
    _audio_command_payload: dict[str, Any] = {}

    @abstractmethod
    async def _on_start_audio_async(self) -> None:
        """Start the audio stream.

        Mixins that implement it call ``await super()._on_start_audio_async()``
        so every audio mixin of the driver runs; this base does nothing.
        """
        return None

    @abstractmethod
    async def _on_stop_audio_async(self) -> None:
        """Stop the audio stream (chained like :meth:`_on_start_audio_async`)."""
        return None

    def _audio_command_needed(self, command: str) -> bool:
        """Whether *command* has work to do; ``False`` only acknowledges it.

        Default: from ``_audio_streaming_active``. Override when the hooks are
        idempotent themselves (several devices behind one command).
        """
        if command == "start_audio":
            return not self._audio_streaming_active
        return self._audio_streaming_active

    async def register_audio_commands_async(self) -> None:
        """Subscribe to ``start_audio`` / ``stop_audio`` on the twin command topic. Idempotent."""
        if self._audio_commands_registered:
            return
        cw: Any = self._cw  # type: ignore[attr-defined]
        assert cw is not None
        loop = asyncio.get_running_loop()
        prefix: str = self._mqtt_prefix  # type: ignore[attr-defined]
        twin_uuid: str = self.twin_uuid  # type: ignore[attr-defined]
        command_topic = f"{prefix}cyberwave/twin/{twin_uuid}/command"

        def _on_command(data: Any) -> None:
            try:
                payload = data if isinstance(data, dict) else json.loads(data)
            except Exception as exc:
                logger.warning("Failed to parse audio command payload: %s", exc)
                return
            if not isinstance(payload, dict):
                return
            allowed = type(self).AUDIO_COMMAND_SOURCE_TYPES
            if allowed is not None and payload.get("source_type", "tele") not in allowed:
                return
            command = payload.get("command")
            if command == "start_audio":
                asyncio.run_coroutine_threadsafe(self._handle_start_audio_async(payload), loop)
            elif command == "stop_audio":
                asyncio.run_coroutine_threadsafe(self._handle_stop_audio_async(payload), loop)

        # Its own slot: the driver's command dispatch shares this topic, and
        # the default slot would replace it.
        cw.mqtt.subscribe(command_topic, _on_command, subscriber_key=_AUDIO_COMMANDS_KEY)
        self._audio_commands_registered = True
        logger.info("Subscribed to audio command topic: %s", command_topic)

    def _publish_audio_status(self, command: str, status: str) -> None:
        """Publish an audio command status response to ``{command}/status``."""
        cw: Any = self._cw  # type: ignore[attr-defined]
        assert cw is not None
        prefix: str = self._mqtt_prefix  # type: ignore[attr-defined]
        twin_uuid: str = self.twin_uuid  # type: ignore[attr-defined]
        cw.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/{command}/status",
            {
                "type": _AUDIO_TYPE_MAP[command],
                "status": status,
                "source_type": "edge",
                "timestamp": time.time(),
            },
        )

    async def _handle_start_audio_async(self, payload: dict[str, Any] | None = None) -> None:
        """Handle ``start_audio``: delegate to :meth:`_on_start_audio_async`, publish status."""
        from ..base import (
            DriverLifecycleState,
        )

        if payload is not None:
            self._audio_command_payload = payload
        try:
            if self._audio_command_needed("start_audio"):
                logger.info("start_audio command received - starting stream...")
                await self._on_start_audio_async()
                self._audio_streaming_active = True
            else:
                logger.info("start_audio command received - stream already active")
            if type(self).AUDIO_COMMANDS_DRIVE_LIFECYCLE:
                self._transition_to(DriverLifecycleState.ACTIVE)  # type: ignore[attr-defined]
            self._publish_audio_status("start_audio", "ok")
        except Exception:
            logger.exception("Failed to start audio stream on command")
            self._publish_audio_status("start_audio", "error")

    async def _handle_stop_audio_async(self, payload: dict[str, Any] | None = None) -> None:
        """Handle ``stop_audio``: delegate to :meth:`_on_stop_audio_async`, publish status."""
        from ..base import (
            DriverLifecycleState,
        )

        if payload is not None:
            self._audio_command_payload = payload
        try:
            if self._audio_command_needed("stop_audio"):
                logger.info("stop_audio command received - stopping stream...")
                await self._on_stop_audio_async()
                self._audio_streaming_active = False
            else:
                logger.info("stop_audio command received - stream already stopped")
            if type(self).AUDIO_COMMANDS_DRIVE_LIFECYCLE:
                self._transition_to(DriverLifecycleState.INACTIVE)  # type: ignore[attr-defined]
            self._publish_audio_status("stop_audio", "ok")
        except Exception:
            logger.exception("Failed to stop audio stream on command")
            self._publish_audio_status("stop_audio", "error")
