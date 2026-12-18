"""Shared pieces of the device mixins (cameras, microphones, speakers)."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

#: Exit code for "the device hardware is not there", distinct from config errors.
HARDWARE_CONNECTION_EXIT_CODE = 66

#: Longest wait between two attempts to open a device that keeps failing.
MAX_RETRY_DELAY_S = 60.0


class DeviceStatus(str, Enum):
    """State of one device of a driver (a camera, microphone or speaker).

    Reported through the mixins' ``on_*_status`` hooks. ``retrying`` recovers
    on its own; ``failed`` cannot stream until the configuration changes.
    """

    STARTING = "starting"
    STREAMING = "streaming"
    RETRYING = "retrying"
    STOPPED = "stopped"
    FAILED = "failed"


class Subscription:
    """Handle returned by a tap's ``subscribe``; :meth:`close` (or ``with``) ends it. Idempotent."""

    def __init__(self, on_close: Callable[[], None]) -> None:
        self._on_close: Callable[[], None] | None = on_close
        self._lock = threading.Lock()

    @property
    def closed(self) -> bool:
        return self._on_close is None

    def close(self) -> None:
        with self._lock:
            on_close, self._on_close = self._on_close, None
        if on_close is not None:
            on_close()

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def device_alert_component(kind: str, name: str | None, device_count: int) -> str:
    """``<kind>`` for a driver's only device, ``<kind>/<name>`` with several."""
    if name is None or device_count <= 1:
        return kind
    return f"{kind}/{name}"


def shared_data_bus(driver: Any) -> Any:
    """The driver's Zenoh data bus for its device mixins, opened once; ``None`` without Zenoh.

    Every device mixin of a driver (cameras, microphones, speakers) publishes
    through the same ``DataBus``: the cameras' when they opened it first,
    otherwise one opened here and kept on the driver. The backend under it is
    the client's single Zenoh session, so device mixins never close it; the
    process (or the camera mixin, at shutdown) does.
    """
    bus = getattr(driver, "_zenoh_data_bus", None) or getattr(driver, "_device_data_bus", None)
    if bus is not None:
        return bus
    if getattr(driver, "_device_data_bus_tried", False):
        return None
    driver._device_data_bus_tried = True
    if not os.getenv("CYBERWAVE_DATA_BACKEND"):
        return None
    try:
        from cyberwave.data.config import is_zenoh_publish_enabled

        if not is_zenoh_publish_enabled():
            return None
        driver._device_data_bus = driver._cw.data_bus_for(driver.twin_uuid)
    except Exception as exc:
        logger.warning("[ZENOH] data bus unavailable for audio devices (continuing without): %s", exc)
        return None
    return driver._device_data_bus


__all__ = [
    "HARDWARE_CONNECTION_EXIT_CODE",
    "DeviceStatus",
    "Subscription",
    "device_alert_component",
    "shared_data_bus",
]
