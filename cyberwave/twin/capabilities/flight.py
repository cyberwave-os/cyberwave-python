"""Flight command handle for flying twins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...constants import SOURCE_TYPE_SIM_TELE, SOURCE_TYPE_TELE
from .._helpers import _default_control_source_type, _normalize_locomotion_source_type
from ..simulation_support import SimLevel, simulation_level

if TYPE_CHECKING:
    from ..classes import FlyingTwin


class FlightHandle:
    """Grouped flight/drone commands."""

    def __init__(self, twin: FlyingTwin) -> None:
        self._twin = twin

    @simulation_level(SimLevel.PLAYGROUND)
    def takeoff(self, *, source_type: str | None = None, **kwargs: Any) -> None:
        self._send("takeoff", kwargs, source_type=source_type)

    @simulation_level(SimLevel.PLAYGROUND)
    def land(self, *, source_type: str | None = None, **kwargs: Any) -> None:
        self._send("land", kwargs, source_type=source_type)

    @simulation_level(SimLevel.PLAYGROUND)
    def hover(self, *, source_type: str | None = None, **kwargs: Any) -> None:
        self._send("hover", kwargs, source_type=source_type)

    @simulation_level(SimLevel.PLAYGROUND)
    def ascend(self, distance: float, *, source_type: str | None = None) -> None:
        self._send("ascend", {"distance": distance}, source_type=source_type)

    @simulation_level(SimLevel.PLAYGROUND)
    def descend(self, distance: float, *, source_type: str | None = None) -> None:
        self._send("descend", {"distance": distance}, source_type=source_type)

    @simulation_level(SimLevel.PLAYGROUND)
    def gimbal_rotate(
        self,
        *,
        pitch: float | None = None,
        roll: float | None = None,
        yaw: float | None = None,
        mode: str = "absolute",
        duration: float | None = None,
        source_type: str | None = None,
    ) -> None:
        data: dict[str, Any] = {"mode": mode}
        if pitch is not None:
            data["pitch"] = float(pitch)
        if roll is not None:
            data["roll"] = float(roll)
        if yaw is not None:
            data["yaw"] = float(yaw)
        if duration is not None:
            data["duration"] = float(duration)
        self._send("gimbal_rotate", data, source_type=source_type)

    @simulation_level(SimLevel.PLAYGROUND)
    def _send(
        self,
        command: str,
        data: dict[str, Any],
        *,
        source_type: str | None = None,
    ) -> str:
        if source_type is None:
            source_type = _default_control_source_type(self._twin.client)
        source_type = _normalize_locomotion_source_type(source_type)
        if source_type not in {SOURCE_TYPE_SIM_TELE, SOURCE_TYPE_TELE}:
            raise ValueError(f"Invalid source type {source_type!r} for flight command")
        resolved = self._twin._resolve_topic_and_payload(
            command=command,
            data=data,
            source_type=source_type,
        )
        self._twin._publish_resolved(resolved)
        if resolved.source_type == SOURCE_TYPE_SIM_TELE:
            if command == "takeoff":
                self._twin.set_hovering_status(
                    hovering=True, hovering_altitude=data.get("altitude")
                )
            elif command in {"land", "hover"}:
                self._twin.set_hovering_status(hovering=command == "hover")
        return resolved.source_type
