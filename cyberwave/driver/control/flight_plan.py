"""Explicit, opt-in mission upload and local adapter operations.

No mission-execution wire protocol is defined here. A retained announcement is
only a reference; it never invokes device code or the platform loaded endpoint.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from ...flight_plans import _validate_plan_sha256
from ..command_response import CommandOutcome
from ..interface import (
    CallbackGroup,
    DriverInterfaceRegistry,
    DriverOperationMode,
    TopicSpec,
)
from ..interface.args import TELEOP_MODES
from ..status import DriverLifecycleState
from .drone import DroneCommand, DroneMixin, _finite_number, _finite_tree

if TYPE_CHECKING:
    from ...rest.models.flight_plan_schema import FlightPlanSchema

logger = logging.getLogger(__name__)
FlightPlanOperation = Literal["load", "start", "pause", "resume", "cancel"]
_OPERATIONS = frozenset({"load", "start", "pause", "resume", "cancel"})


class _PlanRefused(ValueError):
    pass


@dataclass(frozen=True)
class FlightPlanReference:
    """Canonical platform identity, not a hash of an exported file."""

    twin_uuid: str
    plan_uuid: str
    version: int
    plan_sha256: str

    def __post_init__(self) -> None:
        for value in (self.twin_uuid, self.plan_uuid):
            if not isinstance(value, str) or str(UUID(value)) != value:
                raise ValueError("canonical UUID required")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("positive plan version required")
        _validate_plan_sha256(self.plan_sha256)

    @classmethod
    def from_plan(cls, plan: FlightPlanSchema) -> FlightPlanReference:
        return cls(plan.twin_uuid, plan.uuid, plan.version, plan.plan_sha256)


class FlightPlanMixin(ABC):
    """Compose before BaseDriver/transport; no DroneMixin dependency in the MRO.

    Declare only native operations actually implemented. Validation must explicitly
    accept every mission field, altitude frame, envelope and geofence constraint;
    dropping unsupported content is forbidden. All hooks return device ACKs,
    cooperate with cancellation and bound/join native work before returning.
    """

    FLIGHT_PLAN_OPERATIONS: frozenset[FlightPlanOperation] = frozenset({"load"})
    FLIGHT_PLAN_TIMEOUT_S: float = 30.0

    if TYPE_CHECKING:
        twin: Any
        lifecycle_state: DriverLifecycleState
        operation_mode: DriverOperationMode

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        mro = type(self).__mro__
        if DroneMixin in mro and mro.index(DroneMixin) < mro.index(FlightPlanMixin):
            raise ValueError(
                "compose FlightPlanMixin before DroneMixin so stop cancels the mission"
            )
        if not self.FLIGHT_PLAN_OPERATIONS or self.FLIGHT_PLAN_OPERATIONS - _OPERATIONS:
            raise ValueError("declare supported flight-plan operations")
        if "load" not in self.FLIGHT_PLAN_OPERATIONS or (
            self.FLIGHT_PLAN_OPERATIONS & {"start", "pause", "resume"}
            and not {"start", "cancel"} <= self.FLIGHT_PLAN_OPERATIONS
        ):
            raise ValueError("execution requires load, start and safe cancel")
        if (
            not _finite_number(self.FLIGHT_PLAN_TIMEOUT_S)
            or self.FLIGHT_PLAN_TIMEOUT_S <= 0
        ):
            raise ValueError("positive finite flight-plan timeout required")
        self._flight_plan_reference: FlightPlanReference | None = None
        self._flight_plan_loaded: FlightPlanSchema | None = None
        self._flight_plan_engaged = False
        self._flight_plan_fault = False
        self._flight_plan_epoch = 0
        self._flight_plan_lock = asyncio.Lock()
        self._flight_plan_stop_lock = asyncio.Lock()
        self._flight_plan_stopping = 0
        self._flight_plan_reading = False
        self._flight_plan_pending_reference: FlightPlanReference | None = None
        self._flight_plan_pending: asyncio.Task[CommandOutcome] | None = None
        super().__init__(*args, **kwargs)

    @property
    def flight_plan_reference(self) -> FlightPlanReference | None:
        return self._flight_plan_reference

    @abstractmethod
    async def validate_flight_plan(
        self,
        plan: FlightPlanSchema,
        *,
        operation: FlightPlanOperation,
    ) -> CommandOutcome:
        """Explicitly check full plan support, link, readiness and ownership."""
        ...

    @abstractmethod
    async def execute_flight_plan(
        self,
        plan: FlightPlanSchema,
        *,
        operation: FlightPlanOperation,
    ) -> CommandOutcome:
        """Upload without starting, or perform a supported operation; return ACK.

        Cancel must safely hold even after link/control loss; never cut motors.
        Starting/resuming must supersede manual setpoints in the native adapter.
        """
        ...

    async def read_flight_plan_progress(self) -> dict[str, Any] | None:
        """Optional measured native progress, local only; None means unknown.

        There is no shared progress wire contract yet. Never derive completion
        from an ACK, elapsed time or the platform's loaded status.
        """
        return None

    def _drone_request(self, envelope: dict[str, Any]) -> DroneCommand:
        if self._flight_plan_fault or self._flight_plan_stopping:
            raise ValueError("flight-plan control is stopping or faulted")
        return super()._drone_request(envelope)  # type: ignore[misc]

    def define_interface(self, iface: DriverInterfaceRegistry) -> None:
        super().define_interface(iface)  # type: ignore[misc]
        iface.add_listener(
            TopicSpec(
                namespace="twin",
                leaf="flight_plan",
                payload_schema_ref="object",
                description="Backend retained flight-plan reference; never an execution request.",
            ),
            CallbackGroup(self._on_flight_plan_announcement),
            operation_modes=frozenset(DriverOperationMode),
        )

    def _on_flight_plan_announcement(self, payload: dict[str, Any]) -> None:
        try:
            if (
                not isinstance(payload, dict)
                or payload.get("type") != "flight_plan"
                or payload.get("status")
                not in {
                    "approved",
                    "loaded",
                }
            ):
                raise ValueError("not a released flight-plan announcement")
            reference = FlightPlanReference(
                payload["twin_uuid"],
                payload["plan_id"],
                payload["version"],
                payload["sha256"],
            )
            if reference.twin_uuid != str(self.twin.uuid):
                raise ValueError("announcement belongs to another twin")
        except (KeyError, TypeError, ValueError):
            reference = None
            logger.warning("Ignoring invalid flight-plan announcement")
        # Retained/replayed messages are advisory. REST is checked on every operation.
        self._flight_plan_reference = reference

    def _check_plan(
        self, plan: FlightPlanSchema, reference: FlightPlanReference
    ) -> None:
        if (
            reference.twin_uuid != str(self.twin.uuid)
            or FlightPlanReference.from_plan(plan) != reference
        ):
            raise _PlanRefused("flight-plan twin/version/hash mismatch")
        if (
            plan.status not in {"approved", "loaded"}
            or plan.archived_at is not None
            or not plan.is_current
        ):
            raise _PlanRefused("flight plan is not current and approved")
        if not plan.approved_by_uuid or plan.approved_at is None:
            raise _PlanRefused("flight plan has no approval evidence")
        if plan.mission.get("contract") != "aerial.mission.v1":
            raise _PlanRefused("unsupported mission contract")
        try:
            _finite_tree(plan.model_dump())
        except ValueError as exc:
            raise _PlanRefused(str(exc)) from exc

    async def flight_plan_operation(
        self,
        operation: FlightPlanOperation,
        reference: FlightPlanReference,
    ) -> CommandOutcome:
        """Explicit local API. No MQTT start/upload command is registered."""
        if not isinstance(reference, FlightPlanReference):
            return CommandOutcome.rejected("flight-plan reference required")
        if operation == "cancel":
            if "cancel" not in self.FLIGHT_PLAN_OPERATIONS:
                return CommandOutcome.rejected("unsupported flight-plan operation")
            if self.lifecycle_state != DriverLifecycleState.ACTIVE:
                return CommandOutcome.rejected("flight-plan driver is not active")
            target = self._flight_plan_pending_reference
            if target is None and self._flight_plan_loaded is not None:
                target = FlightPlanReference.from_plan(self._flight_plan_loaded)
            if reference != target:
                return CommandOutcome.rejected(
                    "plan is not loaded or pending in this driver session"
                )
            return await self._exit_flight_plan()
        if self._flight_plan_stopping:
            return CommandOutcome.rejected("flight-plan control is stopping")
        epoch = self._flight_plan_epoch
        async with self._flight_plan_lock:
            if (
                epoch != self._flight_plan_epoch
                or self._flight_plan_fault
                or self._flight_plan_stopping
                or (
                    isinstance(self, DroneMixin)
                    and (self._drone_fault or self._drone_stopping)
                )
            ):
                return CommandOutcome.rejected(
                    "flight-plan control invalidated; restart after a fault"
                )
            if (
                not isinstance(operation, str)
                or operation not in self.FLIGHT_PLAN_OPERATIONS
            ):
                return CommandOutcome.rejected("unsupported flight-plan operation")
            if self.lifecycle_state != DriverLifecycleState.ACTIVE:
                return CommandOutcome.rejected("flight-plan driver is not active")
            if self.operation_mode not in TELEOP_MODES:
                return CommandOutcome.rejected("flight-plan control is not enabled")
            self._flight_plan_pending_reference = reference
            self._flight_plan_pending = asyncio.create_task(
                self._perform_flight_plan(operation, reference)
            )
            try:
                return await asyncio.wait_for(
                    self._flight_plan_pending, self.FLIGHT_PLAN_TIMEOUT_S
                )
            except asyncio.TimeoutError:  # noqa: UP041 — distinct exception on Python 3.10
                if not self._flight_plan_reading:
                    self._flight_plan_fault = True
                    await self._cancel_native_flight_plan()
                return CommandOutcome.timed_out("flight-plan operation timed out")
            except asyncio.CancelledError:
                await self._cancel_native_flight_plan()
                raise
            except _PlanRefused as exc:
                return CommandOutcome.rejected(str(exc))
            except Exception:
                self._flight_plan_fault = True
                await self._cancel_native_flight_plan()
                logger.exception("Flight-plan operation failed")
                return CommandOutcome.denied(
                    "flight-plan adapter or platform operation failed"
                )
            finally:
                self._flight_plan_reading = False
                self._flight_plan_pending = None
                self._flight_plan_pending_reference = None

    async def _perform_flight_plan(
        self,
        operation: FlightPlanOperation,
        reference: FlightPlanReference,
    ) -> CommandOutcome:
        if self._flight_plan_engaged and operation == "load":
            return CommandOutcome.rejected(
                "cancel the active mission before replacing it"
            )
        plan = await self._read_flight_plan(reference)
        if operation != "load" and (
            self._flight_plan_loaded is None
            or FlightPlanReference.from_plan(self._flight_plan_loaded) != reference
        ):
            return CommandOutcome.rejected("plan is not loaded in this driver session")
        readiness = await self.validate_flight_plan(
            plan.model_copy(deep=True), operation=operation
        )
        if not isinstance(readiness, CommandOutcome):
            raise TypeError("validate_flight_plan must return CommandOutcome")
        if readiness.status != "accepted":
            return readiness
        # Recheck after asynchronous readiness; approval may have been superseded.
        await self._read_flight_plan(reference)
        if operation == "load":
            self._flight_plan_loaded = None
        elif operation in {"start", "resume"}:
            self._flight_plan_engaged = True
        outcome = await self.execute_flight_plan(
            plan.model_copy(deep=True), operation=operation
        )
        if not isinstance(outcome, CommandOutcome):
            raise TypeError("execute_flight_plan must return CommandOutcome")
        if outcome.status != "accepted":
            if self._flight_plan_engaged:
                await self._cancel_native_flight_plan()
            return outcome
        if operation == "load":
            # Failure to confirm is not success; never start from an unconfirmed upload.
            loaded = await asyncio.to_thread(
                self.twin.flight_plans.mark_loaded,
                reference.plan_uuid,
                plan_sha256=reference.plan_sha256,
            )
            self._check_plan(loaded, reference)
            if loaded.status != "loaded":
                raise ValueError("platform did not confirm loaded")
            self._flight_plan_loaded = loaded.model_copy(deep=True)
        return outcome

    async def _read_flight_plan(
        self, reference: FlightPlanReference
    ) -> FlightPlanSchema:
        # Keep the phase on cancellation so the outer timeout can identify a REST wait.
        self._flight_plan_reading = True
        try:
            plan = await asyncio.to_thread(
                self.twin.flight_plans.get, reference.plan_uuid
            )
        except Exception as exc:
            logger.warning("Flight-plan REST read failed", exc_info=True)
            raise _PlanRefused("platform plan lookup failed; retry") from exc
        self._flight_plan_reading = False
        self._check_plan(plan, reference)
        return plan

    async def _cancel_native_flight_plan(self) -> CommandOutcome:
        if not self._flight_plan_engaged or self._flight_plan_loaded is None:
            return CommandOutcome.accept()
        try:
            outcome = await asyncio.wait_for(
                self.execute_flight_plan(
                    self._flight_plan_loaded.model_copy(deep=True), operation="cancel"
                ),
                self.FLIGHT_PLAN_TIMEOUT_S,
            )
            if not isinstance(outcome, CommandOutcome):
                raise TypeError("execute_flight_plan must return CommandOutcome")
        except Exception:
            logger.exception("Native mission cancellation failed")
            outcome = CommandOutcome.denied("native mission cancellation failed")
        if outcome.accepted:
            self._flight_plan_engaged = False
        else:
            self._flight_plan_fault = True
            logger.error("Native mission hold was not acknowledged; refusing actuation")
            if isinstance(self, DroneMixin):
                await self._halt_drone("mission_hold_failed")
        return outcome

    async def _exit_flight_plan(self) -> CommandOutcome:
        self._flight_plan_epoch += 1
        self._flight_plan_stopping += 1
        try:
            async with self._flight_plan_stop_lock:
                pending = self._flight_plan_pending
                if pending is not None and not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                async with self._flight_plan_lock:
                    outcome = await self._cancel_native_flight_plan()
                    if outcome.accepted:
                        self._flight_plan_loaded = None
                    return outcome
        finally:
            self._flight_plan_stopping -= 1

    async def _on_stop_cmd(self, envelope: dict[str, Any]) -> CommandOutcome:
        if isinstance(self, DroneMixin) and (
            envelope.get("command") != "stop"
            or not self._drone_source_matches(envelope)
        ):
            return CommandOutcome.rejected("wrong drone stop source")
        self._flight_plan_stopping += 1
        try:
            # Both holds must start even if one adapter is waiting or fails.
            outcomes = await asyncio.gather(
                self._exit_flight_plan(),
                super()._on_stop_cmd(envelope),  # type: ignore[misc]
                return_exceptions=True,
            )
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    self._flight_plan_fault = True
                    logger.error(
                        "Flight-plan stop failed",
                        exc_info=(type(outcome), outcome, outcome.__traceback__),
                    )
                    return CommandOutcome.denied("flight-plan stop failed")
                if isinstance(outcome, CommandOutcome) and not outcome.accepted:
                    self._flight_plan_fault = True
                    return outcome
            return CommandOutcome.accept()
        finally:
            self._flight_plan_stopping -= 1

    async def on_exit_operation(self) -> None:
        self._flight_plan_stopping += 1
        try:
            try:
                await self._exit_flight_plan()
            finally:
                await super().on_exit_operation()  # type: ignore[misc]
        finally:
            self._flight_plan_stopping -= 1

    async def on_shutdown(self) -> None:
        self._flight_plan_stopping += 1
        try:
            try:
                await self._exit_flight_plan()
                self._flight_plan_reference = None
            finally:
                await super().on_shutdown()  # type: ignore[misc]
        finally:
            self._flight_plan_stopping -= 1
