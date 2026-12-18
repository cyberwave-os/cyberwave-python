"""Opt-in drone driver interface, independent of vendor and flight protocol."""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, TypeGuard, cast

from pydantic import Field, TypeAdapter

from ..command_response import CommandOutcome
from ..interface import (
    CallbackGroup,
    CommandArgs,
    DriverInterfaceRegistry,
    DriverOperationMode,
    ProtocolArgs,
    PublisherArgs,
    TopicSpec,
)
from ..interface.args import TELEOP_MODES
from ..status import DriverLifecycleState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DroneCommand:
    """Validated arguments in their declared units; no implicit conversions.

    ``valid_until`` is a monotonic deadline. A continuous-command adapter must
    enforce it on the device too: an asyncio watchdog cannot stop a stalled host.
    """

    spec: CommandArgs
    data: Mapping[str, Any]
    valid_until: float


_ARG_TYPES = {
    "number": float,
    "integer": int,
    "string": str,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}
_TELEMETRY = {
    "flight_state": ("TwinFlightStatePayload", 1.0),
    "flight_controller": ("TwinFlightControllerPayload", 1.0),
    "battery/status": ("TwinBatteryPayload", 0.1),
    "gps": ("TwinGpsPayload", 1.0),
    "position": ("TwinPositionPayload", 5.0),
    "rotation": ("TwinRotationPayload", 5.0),
}


def _finite_number(value: Any) -> TypeGuard[int | float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _finite_tree(value: Any) -> None:
    if (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and not _finite_number(value)
    ):
        raise ValueError("non-finite numeric value")
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_tree(item)


class DroneMixin(ABC):
    """Compose before BaseDriver; declare commands through existing CommandArgs.

    Hooks are async, cancellation-cooperative and must not block the driver loop.
    The adapter owns readiness/authorization and device semantics, including the
    native manual-control lease. Stop means safe hold, never motor termination.
    Lifecycle overrides must cooperate through ``super()`` before device teardown.
    """

    DRONE_COMMANDS: tuple[CommandArgs, ...] = ()
    DRONE_SOURCE_TYPE: str = "edge"
    DRONE_COMMAND_MAX_AGE_S: float = 1.0
    DRONE_COMMAND_TIMEOUT_S: float = 5.0
    DRONE_MANUAL_TIMEOUT_S: float = 0.35

    if TYPE_CHECKING:
        operation_mode: DriverOperationMode
        lifecycle_state: DriverLifecycleState

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._drone_lock = asyncio.Lock()
        self._drone_stop_lock = asyncio.Lock()
        self._drone_pending: asyncio.Task[CommandOutcome] | None = None
        self._drone_epoch = 0
        self._drone_engaged = False
        self._drone_stopping = False
        self._drone_fault: str | None = None
        self._drone_deadlines: dict[str, float] = {}
        self._drone_telemetry: dict[str, tuple[float, dict[str, Any]]] = {}
        self._drone_specs = {spec.name: spec for spec in self.DRONE_COMMANDS}
        if len(self._drone_specs) != len(self.DRONE_COMMANDS):
            raise ValueError("duplicate drone command")
        if self.DRONE_SOURCE_TYPE not in {"edge", "sim"}:
            raise ValueError("DRONE_SOURCE_TYPE must be edge or sim")
        if set(self._drone_specs) & {
            "stop",
            "controller-changed",
            "teleoperate",
            "remoteoperate",
            "status",
        }:
            raise ValueError("drone commands cannot replace management commands")
        for timeout in (
            self.DRONE_COMMAND_MAX_AGE_S,
            self.DRONE_COMMAND_TIMEOUT_S,
            self.DRONE_MANUAL_TIMEOUT_S,
        ):
            if not _finite_number(timeout) or timeout <= 0:
                raise ValueError("drone timeouts must be finite and positive")
        for spec in self.DRONE_COMMANDS:
            if any(arg.type not in _ARG_TYPES for arg in spec.args):
                raise ValueError("drone arguments must declare their types")
            if len({arg.name for arg in spec.args}) != len(spec.args) or any(
                arg.name == "client_request_id" for arg in spec.args
            ):
                raise ValueError("duplicate or reserved drone argument")
            if spec.required_any_of and set(spec.required_any_of) - {
                arg.name for arg in spec.args
            }:
                raise ValueError("required_any_of must name declared drone arguments")
        super().__init__(*args, **kwargs)

    @abstractmethod
    async def validate_drone_command(self, command: DroneCommand) -> CommandOutcome:
        """Check link, measured readiness and permission; accept explicitly to proceed."""
        ...

    @abstractmethod
    async def execute_drone_command(self, command: DroneCommand) -> CommandOutcome:
        """Return the device ACK, not an invented flight-completion report."""
        ...

    @abstractmethod
    async def stop_drone(self, *, reason: str) -> CommandOutcome:
        """Cancel movement and safely hold; never interpret this as a motor cut."""
        ...

    def define_interface(self, iface: DriverInterfaceRegistry) -> None:
        super().define_interface(iface)  # type: ignore[misc]
        source = "tele" if self.DRONE_SOURCE_TYPE == "edge" else "sim_tele"
        for spec in self.DRONE_COMMANDS:
            iface.add_listener(
                TopicSpec(
                    namespace="twin",
                    leaf="command",
                    payload_schema_ref="TwinCommandPayload",
                ),
                CallbackGroup(self._on_drone_command),
                command=spec,
                protocol=ProtocolArgs(source_types=(source,)),
                operation_modes=TELEOP_MODES,
            )
        for leaf, (schema, rate) in _TELEMETRY.items():
            iface.add_publisher(
                TopicSpec(namespace="twin", leaf=leaf, payload_schema_ref=schema),
                CallbackGroup(partial(self._drone_telemetry_payload, leaf)),
                publisher=PublisherArgs(rate_hz=rate),
                operation_modes=frozenset(DriverOperationMode),
            )

    def _drone_source_matches(self, envelope: dict[str, Any]) -> bool:
        return envelope.get("source_type") == (
            "tele" if self.DRONE_SOURCE_TYPE == "edge" else "sim_tele"
        )

    def _drone_request(self, envelope: dict[str, Any]) -> DroneCommand:
        if not self._drone_source_matches(envelope):
            raise ValueError("wrong drone command source")
        if (
            self.operation_mode not in TELEOP_MODES
            or self.lifecycle_state != DriverLifecycleState.ACTIVE
        ):
            raise ValueError("drone control is not active")
        if self._drone_stopping or self._drone_fault:
            raise ValueError(self._drone_fault or "drone is stopping")
        stamp = envelope.get("timestamp")
        if not _finite_number(stamp):
            raise ValueError("finite command timestamp required")
        remaining = self.DRONE_COMMAND_MAX_AGE_S - (time.time() - stamp)
        if remaining < 0 or time.time() - stamp < -0.5:
            raise ValueError("stale or future drone command")
        name = envelope.get("command")
        if not isinstance(name, str) or name not in self._drone_specs:
            raise ValueError("unsupported drone command")
        spec = self._drone_specs[name]
        data = envelope.get("data", {})
        if not isinstance(data, dict):
            raise TypeError("drone command data must be an object")
        data = copy.deepcopy(data)
        request_id = data.pop("client_request_id", None)
        if request_id is not None and (
            not isinstance(request_id, str) or not 1 <= len(request_id) <= 128
        ):
            raise ValueError("invalid client_request_id")
        if set(data) - {arg.name for arg in spec.args}:
            raise ValueError("unsupported drone arguments")
        _finite_tree(data)
        for arg in spec.args:
            if arg.name not in data:
                if arg.required:
                    raise ValueError(f"missing argument {arg.name}")
                continue
            assert arg.type is not None
            adapter = TypeAdapter[Any](
                cast(
                    Any,
                    Annotated[
                        _ARG_TYPES[arg.type],
                        Field(ge=arg.minimum, le=arg.maximum, min_length=arg.min_items),
                    ],
                )
            )
            data[arg.name] = adapter.validate_python(data[arg.name], strict=True)
            if arg.enum is not None and data[arg.name] not in arg.enum:
                raise ValueError(f"invalid {arg.name}")
        if spec.required_any_of and not set(data).intersection(spec.required_any_of):
            raise ValueError("one of the declared arguments is required")
        lease = min(
            remaining,
            self.DRONE_MANUAL_TIMEOUT_S
            if spec.continuous
            else self.DRONE_COMMAND_TIMEOUT_S,
        )
        return DroneCommand(spec, MappingProxyType(data), time.monotonic() + lease)

    async def _dispatch_drone_command(self, command: DroneCommand) -> CommandOutcome:
        readiness = await self.validate_drone_command(command)
        if not isinstance(readiness, CommandOutcome):
            raise TypeError("readiness must return CommandOutcome")
        if not readiness.accepted:
            return readiness
        if time.monotonic() >= command.valid_until:
            return CommandOutcome.rejected(
                "drone command expired during readiness check"
            )
        self._drone_engaged = True
        return await self.execute_drone_command(command)

    async def _on_drone_command(self, envelope: dict[str, Any]) -> CommandOutcome:
        epoch = self._drone_epoch
        async with self._drone_lock:
            if epoch != self._drone_epoch:
                return CommandOutcome.rejected("drone control changed")
            try:
                command = self._drone_request(envelope)
            except (ValueError, TypeError) as exc:
                return CommandOutcome.rejected(str(exc))
            task = asyncio.create_task(self._dispatch_drone_command(command))
            self._drone_pending = task
            try:
                timeout = self.DRONE_COMMAND_TIMEOUT_S
                if command.spec.continuous:
                    timeout = min(
                        timeout, max(0, command.valid_until - time.monotonic())
                    )
                outcome = await asyncio.wait_for(task, timeout)
                if epoch != self._drone_epoch:
                    return CommandOutcome.rejected(
                        "drone control changed before acknowledgement"
                    )
                if not isinstance(outcome, CommandOutcome):
                    raise TypeError("drone hook must return CommandOutcome")
                if outcome.accepted and command.spec.continuous:
                    self._drone_deadlines[command.spec.name] = command.valid_until
                return outcome
            except asyncio.CancelledError:
                if epoch == self._drone_epoch:
                    await self._halt_drone("cancelled")
                    raise
                return CommandOutcome.rejected("drone command cancelled by stop")
            except asyncio.TimeoutError:  # noqa: UP041 -- Python 3.10 has a separate asyncio timeout type.
                await self._halt_drone("command_timeout")
                return CommandOutcome.timed_out()
            except Exception:
                logger.exception("Drone adapter failed; stopping control")
                await self._halt_drone("command_failed")
                return CommandOutcome.denied("drone adapter failed")
            finally:
                if self._drone_pending is task:
                    self._drone_pending = None

    async def _halt_drone(self, reason: str) -> CommandOutcome:
        self._drone_epoch += 1
        self._drone_deadlines.clear()
        async with self._drone_stop_lock:
            self._drone_stopping = True
            try:
                task = self._drone_pending
                if task is not None and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                if not self._drone_engaged:
                    return CommandOutcome.accept()
                outcome = await asyncio.wait_for(
                    self.stop_drone(reason=reason), self.DRONE_COMMAND_TIMEOUT_S
                )
                if not isinstance(outcome, CommandOutcome) or not outcome.accepted:
                    raise RuntimeError("drone hold was not acknowledged")
                self._drone_engaged = False
                return outcome
            except Exception:
                self._drone_fault = "drone hold failed; device recovery is required"
                logger.exception("Drone hold failed; refusing further actuation")
                return CommandOutcome.denied(self._drone_fault)
            finally:
                self._drone_stopping = False

    async def _on_stop_cmd(self, envelope: dict[str, Any]) -> CommandOutcome:
        if envelope.get("command") != "stop" or not self._drone_source_matches(
            envelope
        ):
            return CommandOutcome.rejected("wrong drone stop source")
        return await self._halt_drone("stop")

    async def on_tick(self) -> None:
        if any(
            deadline <= time.monotonic() for deadline in self._drone_deadlines.values()
        ):
            await self._halt_drone("watchdog")
        await super().on_tick()  # type: ignore[misc]

    async def on_exit_operation(self) -> None:
        try:
            await self._halt_drone("control_changed")
        finally:
            await super().on_exit_operation()  # type: ignore[misc]

    async def on_shutdown(self) -> None:
        try:
            await self._halt_drone("shutdown")
        finally:
            self._drone_telemetry.clear()
            await super().on_shutdown()  # type: ignore[misc]

    def update_drone_telemetry(
        self, topic: str, payload: Mapping[str, Any] | None
    ) -> None:
        """Cache an existing wire payload, or clear it with None. Never restamp it.

        The adapter provides measured fields in the platform's existing contracts,
        including pose frame/origin/session. Unknown measurements stay absent.
        """
        if topic not in _TELEMETRY:
            raise ValueError("unknown drone telemetry topic")
        if payload is None:
            self._drone_telemetry.pop(topic, None)
            return
        data = copy.deepcopy(dict(payload))
        _finite_tree(data)
        if data.get("source_type") != self.DRONE_SOURCE_TYPE:
            raise ValueError("wrong drone telemetry source")
        stamp = data.get("timestamp")
        if not _finite_number(stamp):
            raise ValueError("measured telemetry timestamp required")
        self._drone_telemetry[topic] = (time.monotonic(), data)

    def _drone_telemetry_payload(self, topic: str) -> dict[str, Any] | None:
        sample = self._drone_telemetry.get(topic)
        if sample is None:
            return None
        received, data = sample
        max_age = max(1.0, 2 / _TELEMETRY[topic][1])
        if (
            not 0 <= time.monotonic() - received <= max_age
            or not -0.5 <= time.time() - data["timestamp"] <= max_age
        ):
            return None
        return copy.deepcopy(data)
