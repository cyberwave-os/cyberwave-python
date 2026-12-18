"""Mission conformance without aircraft, network or vendor libraries."""

import asyncio
import threading
import time
from datetime import datetime, timezone

UTC = timezone.utc  # noqa: UP017 — Python 3.10 compatibility
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cyberwave.driver import (
    BaseDriver,
    CommandArgs,
    CommandOutcome,
    DriverLifecycleState,
    DriverOperationMode,
    DroneMixin,
    FlightPlanMixin,
    FlightPlanReference,
)
from cyberwave.rest.models.flight_plan_schema import FlightPlanSchema

TWIN = "11111111-1111-4111-8111-111111111111"
PLAN = "22222222-2222-4222-8222-222222222222"
OTHER = "33333333-3333-4333-8333-333333333333"
SHA = "a" * 64


def plan(**updates):
    values = {
        "uuid": PLAN,
        "twin_uuid": TWIN,
        "name": "survey",
        "version": 1,
        "status": "approved",
        "plan_sha256": SHA,
        "is_current": True,
        "mission": {"contract": "aerial.mission.v1", "items": [{"type": "waypoint"}]},
        "source_project": {},
        "validation_report": {"ok": True},
        "envelope": {},
        "envelope_provenance": {},
        "created_at": datetime.now(UTC),
        "approved_at": datetime.now(UTC),
        "approved_by_uuid": OTHER,
    }
    values.update(updates)
    return FlightPlanSchema(**values)


class Transport(BaseDriver):
    REGISTRY_ID = "test/flight-plan"

    @classmethod
    def create(cls):
        return cls(auto_register_interface=False)

    async def on_configure(self):
        pass

    async def on_connect_to_device(self):
        pass

    async def on_register_callbacks(self):
        pass

    async def on_activate(self):
        pass

    async def on_shutdown(self):
        self.events.append("cleanup")

    async def on_exit_operation(self):
        self.events.append("exit")


class MissionDrone(FlightPlanMixin, Transport):
    FLIGHT_PLAN_OPERATIONS = frozenset({"load", "start", "pause", "resume", "cancel"})

    def __init__(self, *args, **kwargs):
        self.events = []
        self.ready = CommandOutcome.accept()
        self.ack = CommandOutcome.accept()
        self.block = None
        super().__init__(*args, **kwargs)

    async def validate_flight_plan(self, plan, *, operation):
        self.events.append("validate:" + operation)
        return self.ready

    async def execute_flight_plan(self, plan, *, operation):
        self.events.append(operation)
        if self.block and operation != "cancel":
            try:
                await self.block.wait()
            finally:
                self.events.append("native_joined")
        return self.ack


@pytest.fixture
def drone():
    api = Mock()
    api.get.return_value = plan()
    api.mark_loaded.return_value = plan(status="loaded")
    d = MissionDrone(
        twin=SimpleNamespace(uuid=TWIN, flight_plans=api), auto_register_interface=False
    )
    d._lifecycle_state = DriverLifecycleState.ACTIVE
    d._operation_mode = DriverOperationMode.TELEOP_REMOTE
    return d


@pytest.fixture
def ref():
    return FlightPlanReference(TWIN, PLAN, 1, SHA)


@pytest.fixture
def combined():
    class Combined(FlightPlanMixin, DroneMixin, Transport):
        DRONE_COMMANDS = (CommandArgs("land"),)
        FLIGHT_PLAN_OPERATIONS = MissionDrone.FLIGHT_PLAN_OPERATIONS

        async def validate_flight_plan(self, plan, *, operation):
            self.events.append("validate:" + operation)
            return CommandOutcome.accept()

        async def execute_flight_plan(self, plan, *, operation):
            self.events.append(operation)
            return CommandOutcome.accept()

        async def validate_drone_command(self, command):
            return CommandOutcome.accept()

        async def execute_drone_command(self, command):
            self.events.append(command.spec.name)
            return CommandOutcome.accept()

        async def stop_drone(self, *, reason):
            self.events.append("manual_hold")
            return CommandOutcome.accept()

    api = Mock(
        get=Mock(return_value=plan()),
        mark_loaded=Mock(return_value=plan(status="loaded")),
    )
    driver = Combined(
        twin=SimpleNamespace(uuid=TWIN, flight_plans=api), auto_register_interface=False
    )
    driver.events = []
    driver._lifecycle_state = DriverLifecycleState.ACTIVE
    driver._operation_mode = DriverOperationMode.TELEOP_REMOTE
    return driver


@pytest.mark.asyncio
@pytest.mark.parametrize("read_number", [1, 2])
@pytest.mark.parametrize("operation", ["load", "pause"])
@pytest.mark.parametrize("error", [ConnectionError, TimeoutError])
async def test_rest_lookup_failure_is_retryable_without_blocking_manual_control(
    combined, ref, read_number, operation, error
):
    if operation == "pause":
        assert (await combined.flight_plan_operation("load", ref)).accepted
        assert (await combined.flight_plan_operation("start", ref)).accepted
    combined.events.clear()
    api = combined.twin.flight_plans
    api.get.side_effect = [plan()] * (read_number - 1) + [error("REST unavailable")]
    outcome = await combined.flight_plan_operation(operation, ref)
    assert outcome.status == "rejected"
    assert not combined._flight_plan_fault
    assert operation not in combined.events
    assert "cancel" not in combined.events
    assert combined._flight_plan_engaged == (operation == "pause")
    api.get.side_effect = None
    assert (await combined.flight_plan_operation(operation, ref)).accepted
    assert (
        await combined._on_drone_command(
            {"command": "land", "source_type": "tele", "timestamp": time.time()}
        )
    ).accepted


@pytest.mark.asyncio
@pytest.mark.parametrize("read_number", [1, 2])
async def test_global_timeout_during_rest_lookup_does_not_latch_fault(
    combined, ref, read_number
):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    api = combined.twin.flight_plans
    calls = 0

    def get(*args):
        nonlocal calls
        calls += 1
        if calls == read_number:
            entered.set()
            try:
                assert release.wait(2)
            finally:
                finished.set()
        return plan()

    api.get.side_effect = get
    combined.FLIGHT_PLAN_TIMEOUT_S = 0.1
    try:
        outcome = await combined.flight_plan_operation("load", ref)
        assert entered.is_set()
        assert outcome.status == "timeout"
        assert not combined._flight_plan_fault
        assert "load" not in combined.events
        assert "cancel" not in combined.events
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, 2)
    api.get.side_effect = None
    combined.FLIGHT_PLAN_TIMEOUT_S = 30
    assert (await combined.flight_plan_operation("load", ref)).accepted
    assert (
        await combined._on_drone_command(
            {"command": "land", "source_type": "tele", "timestamp": time.time()}
        )
    ).accepted


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["validation", "confirmation"])
async def test_fault_outside_rest_lookup_still_blocks_manual_control(
    combined, ref, stage
):
    if stage == "confirmation":
        combined.twin.flight_plans.mark_loaded.side_effect = ConnectionError(
            "REST down"
        )
    else:

        async def validation(*args, **kwargs):
            raise ConnectionError("native readiness unavailable")

        combined.validate_flight_plan = validation
    assert not (await combined.flight_plan_operation("load", ref)).accepted
    assert combined._flight_plan_fault
    assert not (
        await combined._on_drone_command(
            {"command": "land", "source_type": "tele", "timestamp": time.time()}
        )
    ).accepted
    assert ("load" in combined.events) == (stage == "confirmation")


def announce(ref):
    return {
        "type": "flight_plan",
        "twin_uuid": ref.twin_uuid,
        "plan_id": ref.plan_uuid,
        "version": ref.version,
        "sha256": ref.plan_sha256,
        "status": "approved",
    }


def test_announcement_is_advisory_and_no_execution_commands(drone, ref):
    for _ in range(3):
        drone._on_flight_plan_announcement(announce(ref))
    assert drone.flight_plan_reference == ref
    assert drone.events == []
    drone.twin.flight_plans.get.assert_not_called()
    drone.twin.flight_plans.mark_loaded.assert_not_called()
    assert "flight_plan" in str(drone.cw_driver)
    assert "start" not in str(drone.cw_driver)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"status": "superseded"},
        {"twin_uuid": OTHER},
        {"version": True},
        {"sha256": "bad"},
    ],
)
def test_invalid_announcement_clears_reference(drone, ref, bad):
    payload = announce(ref)
    if bad:
        payload.update(bad)
    else:
        payload = {}
    drone._on_flight_plan_announcement(payload)
    assert drone.flight_plan_reference is None
    assert drone.events == []


@pytest.mark.asyncio
async def test_upload_ack_precedes_loaded_and_never_starts(drone, ref):
    def confirm(*args, **kwargs):
        assert drone.events == ["validate:load", "load"]
        assert kwargs == {"plan_sha256": SHA}
        return plan(status="loaded")

    drone.twin.flight_plans.mark_loaded.side_effect = confirm
    assert (await drone.flight_plan_operation("load", ref)).accepted
    assert drone.events == ["validate:load", "load"]
    assert drone.twin.flight_plans.get.call_count == 2


@pytest.mark.parametrize(
    "change",
    [
        {"twin_uuid": OTHER},
        {"uuid": OTHER},
        {"version": 2},
        {"plan_sha256": "b" * 64},
        {"status": "validated"},
        {"status": "superseded"},
        {"is_current": False},
        {"archived_at": datetime.now(UTC)},
        {"approved_at": None},
        {"approved_by_uuid": None},
        {"mission": {"contract": "other"}},
        {"envelope": {"speed": float("nan")}},
    ],
)
@pytest.mark.asyncio
async def test_bad_plan_refused_before_device(drone, ref, change):
    drone.twin.flight_plans.get.return_value = plan(**change)
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    assert drone.events == []
    drone.twin.flight_plans.mark_loaded.assert_not_called()


@pytest.mark.asyncio
async def test_superseded_during_validation_refused(drone, ref):
    drone.twin.flight_plans.get.side_effect = [plan(), plan(is_current=False)]
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    assert drone.events == ["validate:load"]


@pytest.mark.parametrize(
    "readiness",
    [CommandOutcome.rejected("unsupported altitude/items/constraint"), None],
)
@pytest.mark.asyncio
async def test_readiness_must_explicitly_accept(drone, ref, readiness):
    drone.ready = readiness
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    assert drone.events == ["validate:load"]
    drone.twin.flight_plans.mark_loaded.assert_not_called()


@pytest.mark.asyncio
async def test_denied_upload_not_reported_loaded(drone, ref):
    drone.ack = CommandOutcome.denied("device refused")
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    drone.twin.flight_plans.mark_loaded.assert_not_called()


@pytest.mark.asyncio
async def test_failed_platform_confirmation_prevents_start(drone, ref):
    drone.twin.flight_plans.mark_loaded.side_effect = RuntimeError("REST down")
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    assert not (await drone.flight_plan_operation("start", ref)).accepted
    assert "start" not in drone.events


@pytest.mark.asyncio
async def test_platform_loaded_does_not_prove_session_device_loaded(drone, ref):
    drone.twin.flight_plans.get.return_value = plan(status="loaded")
    assert not (await drone.flight_plan_operation("start", ref)).accepted
    assert drone.events == []


@pytest.mark.asyncio
async def test_explicit_operations_and_shutdown_cancel_before_cleanup(drone, ref):
    for op in ("load", "start", "pause", "resume"):
        assert (await drone.flight_plan_operation(op, ref)).accepted
    await drone.on_shutdown()
    assert drone.events[-2:] == ["cancel", "cleanup"]
    await drone.on_shutdown()
    assert drone.events.count("cancel") == 1


@pytest.mark.asyncio
async def test_timeout_joins_native_before_safe_cancel(drone, ref, monkeypatch):
    await drone.flight_plan_operation("load", ref)
    drone.block = asyncio.Event()
    loop = asyncio.get_running_loop()
    real_time = loop.time
    wait_for_release = drone.block.wait

    async def wait_past_deadline():
        # Advance the loop clock only once the fake native start is blocked.
        monkeypatch.setattr(loop, "time", lambda: real_time() + drone.FLIGHT_PLAN_TIMEOUT_S + 1)
        return await wait_for_release()

    monkeypatch.setattr(drone.block, "wait", wait_past_deadline)
    result = await drone.flight_plan_operation("start", ref)
    assert result.status == "timeout"
    assert drone.events[-2:] == ["native_joined", "cancel"]
    assert not (await drone.flight_plan_operation("start", ref)).accepted


@pytest.mark.asyncio
async def test_exit_cancels_pending_upload_and_queued_start(drone, ref):
    drone.block = asyncio.Event()
    upload = asyncio.create_task(drone.flight_plan_operation("load", ref))
    while "load" not in drone.events:
        await asyncio.sleep(0)
    start = asyncio.create_task(drone.flight_plan_operation("start", ref))
    await asyncio.sleep(0)
    await drone.on_exit_operation()
    await asyncio.gather(upload, return_exceptions=True)
    assert not (await start).accepted
    assert drone.events[-2:] == ["native_joined", "exit"]
    drone.twin.flight_plans.mark_loaded.assert_not_called()


@pytest.mark.asyncio
async def test_failed_cancel_latches_fault(drone, ref):
    await drone.flight_plan_operation("load", ref)
    await drone.flight_plan_operation("start", ref)
    drone.ack = CommandOutcome.denied("hold failed")
    assert not (await drone.flight_plan_operation("cancel", ref)).accepted
    drone.ack = CommandOutcome.accept()
    assert not (await drone.flight_plan_operation("resume", ref)).accepted


@pytest.mark.asyncio
async def test_cancel_old_plan_does_not_require_current_approval(drone, ref):
    await drone.flight_plan_operation("load", ref)
    await drone.flight_plan_operation("start", ref)
    drone.twin.flight_plans.get.side_effect = RuntimeError("network gone")
    drone._operation_mode = DriverOperationMode.NO_OP
    assert (await drone.flight_plan_operation("cancel", ref)).accepted


@pytest.mark.asyncio
async def test_lifecycle_modes_and_capabilities(drone, ref):
    drone._operation_mode = DriverOperationMode.NO_OP
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    drone._operation_mode = DriverOperationMode.TELEOP_LOCAL
    drone._lifecycle_state = DriverLifecycleState.INACTIVE
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    assert drone.events == []
    drone._lifecycle_state = DriverLifecycleState.ACTIVE
    drone.FLIGHT_PLAN_OPERATIONS = frozenset({"load"})
    assert not (await drone.flight_plan_operation("start", ref)).accepted
    assert await drone.read_flight_plan_progress() is None


@pytest.mark.parametrize(
    "operations",
    [
        frozenset(),
        frozenset({"start"}),
        frozenset({"load", "start"}),
        frozenset({"load", "oops"}),
    ],
)
def test_invalid_capabilities(operations):
    class Bad(MissionDrone):
        FLIGHT_PLAN_OPERATIONS = operations

    with pytest.raises(ValueError):
        Bad()


def test_composition_with_drone_mixin():
    class Combined(FlightPlanMixin, DroneMixin, Transport):
        validate_flight_plan = MissionDrone.validate_flight_plan
        execute_flight_plan = MissionDrone.execute_flight_plan

        async def validate_drone_command(self, command):
            return CommandOutcome.accept()

        async def execute_drone_command(self, command):
            return CommandOutcome.accept()

        async def stop_drone(self, *, reason):
            return CommandOutcome.accept()

    combined = Combined(auto_register_interface=False)
    assert "flight_plan" in str(combined.cw_driver)
    assert "battery/status" in str(combined.cw_driver)


@pytest.mark.asyncio
async def test_stop_cancels_mission_and_preserves_drone_stop_source_gates(ref):
    class Combined(FlightPlanMixin, DroneMixin, Transport):
        FLIGHT_PLAN_OPERATIONS = frozenset({"load", "start", "cancel"})

        async def validate_flight_plan(self, plan, *, operation):
            return CommandOutcome.accept()

        async def execute_flight_plan(self, plan, *, operation):
            self.events.append(operation)
            return CommandOutcome.accept()

        async def validate_drone_command(self, command):
            return CommandOutcome.accept()

        async def execute_drone_command(self, command):
            return CommandOutcome.accept()

        async def stop_drone(self, *, reason):
            return CommandOutcome.accept()

    api = Mock(
        get=Mock(return_value=plan()),
        mark_loaded=Mock(return_value=plan(status="loaded")),
    )
    d = Combined(
        twin=SimpleNamespace(uuid=TWIN, flight_plans=api), auto_register_interface=False
    )
    d.events = []
    d._lifecycle_state = DriverLifecycleState.ACTIVE
    d._operation_mode = DriverOperationMode.TELEOP_REMOTE
    await d.flight_plan_operation("load", ref)
    await d.flight_plan_operation("start", ref)
    assert not (
        await d._on_stop_cmd({"command": "stop", "source_type": "edge"})
    ).accepted
    assert "cancel" not in d.events
    assert (await d._on_stop_cmd({"command": "stop", "source_type": "tele"})).accepted
    assert "cancel" in d.events
    # A failed manual hold must not prevent the independent mission cancel.
    d.events.clear()
    await d.flight_plan_operation("load", ref)
    await d.flight_plan_operation("start", ref)

    async def failed_hold(*, reason):
        return CommandOutcome.denied("manual hold failed")

    d.stop_drone = failed_hold
    d._drone_engaged = True
    assert not (
        await d._on_stop_cmd({"command": "stop", "source_type": "tele"})
    ).accepted
    assert "cancel" in d.events


def test_reverse_mro_is_rejected():
    class Bad(DroneMixin, MissionDrone):
        async def validate_drone_command(self, command):
            return CommandOutcome.accept()

        async def execute_drone_command(self, command):
            return CommandOutcome.accept()

        async def stop_drone(self, *, reason):
            return CommandOutcome.accept()

    with pytest.raises(ValueError, match="before DroneMixin"):
        Bad(auto_register_interface=False)


@pytest.mark.parametrize(
    "updates",
    [
        {"version": 0},
        {"version": True},
        {"twin_uuid": "bad"},
        {"plan_uuid": "bad"},
        {"plan_sha256": "A" * 64},
    ],
)
def test_reference_rejects_ambiguous_identity(updates):
    values = {"twin_uuid": TWIN, "plan_uuid": PLAN, "version": 1, "plan_sha256": SHA}
    values.update(updates)
    with pytest.raises(ValueError):
        FlightPlanReference(**values)


@pytest.mark.asyncio
async def test_adapter_sees_all_fields_without_conversion_or_shared_mutation(
    drone, ref
):
    original = plan(
        mission={
            "contract": "aerial.mission.v1",
            "altitude_reference": "terrain",
            "items": [{"type": "loiter_turns", "turns": 4}],
            "camera_roi": {"latitude": 45},
        }
    )
    drone.twin.flight_plans.get.return_value = original

    async def refuse(p, *, operation):
        assert p.mission == original.mission
        p.mission["items"].clear()
        return CommandOutcome.rejected("terrain/ROI unsupported on this adapter")

    drone.validate_flight_plan = refuse
    assert not (await drone.flight_plan_operation("load", ref)).accepted
    assert original.mission["items"] == [{"type": "loiter_turns", "turns": 4}]
    assert drone.events == []


@pytest.mark.asyncio
async def test_native_value_error_during_start_still_cancels(drone, ref):
    await drone.flight_plan_operation("load", ref)
    native = drone.execute_flight_plan

    async def execute(p, *, operation):
        if operation == "start":
            raise ValueError("native adapter error after issuing start")
        return await native(p, operation=operation)

    drone.execute_flight_plan = execute
    assert not (await drone.flight_plan_operation("start", ref)).accepted
    assert drone.events[-1] == "cancel"
    assert drone._flight_plan_fault


@pytest.mark.asyncio
async def test_caller_cancellation_holds_before_propagating(drone, ref):
    await drone.flight_plan_operation("load", ref)
    drone.block = asyncio.Event()
    task = asyncio.create_task(drone.flight_plan_operation("start", ref))
    while "start" not in drone.events:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert drone.events[-2:] == ["native_joined", "cancel"]


@pytest.mark.asyncio
async def test_cancel_interrupts_pending_start_instead_of_waiting_for_ack(drone, ref):
    await drone.flight_plan_operation("load", ref)
    drone.block = asyncio.Event()
    start = asyncio.create_task(drone.flight_plan_operation("start", ref))
    while "start" not in drone.events:
        await asyncio.sleep(0)
    cancel = asyncio.create_task(drone.flight_plan_operation("cancel", ref))
    try:
        for _ in range(100):
            if "cancel" in drone.events:
                break
            await asyncio.sleep(0)
        assert "cancel" in drone.events, "cancel must preempt the pending start ACK"
        assert (await cancel).accepted
        assert isinstance(
            (await asyncio.gather(start, return_exceptions=True))[0],
            asyncio.CancelledError,
        )
        assert drone._flight_plan_loaded is None
    finally:
        drone.block.set()
        await asyncio.gather(start, cancel, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancel_interrupts_pending_upload_for_the_matching_reference(drone, ref):
    drone.block = asyncio.Event()
    upload = asyncio.create_task(drone.flight_plan_operation("load", ref))
    while "load" not in drone.events:
        await asyncio.sleep(0)
    cancel = asyncio.create_task(drone.flight_plan_operation("cancel", ref))
    try:
        for _ in range(100):
            if cancel.done():
                break
            await asyncio.sleep(0)
        assert cancel.done(), "cancel must interrupt a pending upload"
        assert (await cancel).accepted
        assert isinstance(
            (await asyncio.gather(upload, return_exceptions=True))[0],
            asyncio.CancelledError,
        )
        drone.twin.flight_plans.mark_loaded.assert_not_called()
    finally:
        drone.block.set()
        await asyncio.gather(upload, cancel, return_exceptions=True)


@pytest.mark.asyncio
async def test_stop_starts_manual_and_mission_holds_together(ref):
    manual_started, mission_started = asyncio.Event(), asyncio.Event()
    release_manual, release_mission = asyncio.Event(), asyncio.Event()

    class Combined(FlightPlanMixin, DroneMixin, Transport):
        FLIGHT_PLAN_OPERATIONS = frozenset({"load", "start", "cancel"})

        async def validate_flight_plan(self, plan, *, operation):
            return CommandOutcome.accept()

        async def execute_flight_plan(self, plan, *, operation):
            if operation == "cancel":
                mission_started.set()
                await release_mission.wait()
            return CommandOutcome.accept()

        async def validate_drone_command(self, command):
            return CommandOutcome.accept()

        async def execute_drone_command(self, command):
            return CommandOutcome.accept()

        async def stop_drone(self, *, reason):
            manual_started.set()
            await release_manual.wait()
            return CommandOutcome.accept()

    api = Mock(
        get=Mock(return_value=plan()),
        mark_loaded=Mock(return_value=plan(status="loaded")),
    )
    d = Combined(
        twin=SimpleNamespace(uuid=TWIN, flight_plans=api), auto_register_interface=False
    )
    d.events = []
    d._lifecycle_state = DriverLifecycleState.ACTIVE
    d._operation_mode = DriverOperationMode.TELEOP_REMOTE
    await d.flight_plan_operation("load", ref)
    await d.flight_plan_operation("start", ref)
    d._drone_engaged = True
    stop = asyncio.create_task(
        d._on_stop_cmd({"command": "stop", "source_type": "tele"})
    )
    try:
        await asyncio.wait_for(
            asyncio.gather(manual_started.wait(), mission_started.wait()), 1
        )
        assert not stop.done()
        assert not (await d.flight_plan_operation("load", ref)).accepted
    finally:
        release_manual.set()
        release_mission.set()
    assert (await stop).accepted
    assert d._flight_plan_stopping == 0


@pytest.mark.asyncio
async def test_exit_gates_new_requests_until_parent_cleanup_finishes(
    drone, ref, monkeypatch
):
    cleanup_started, release = asyncio.Event(), asyncio.Event()

    async def cleanup(self):
        cleanup_started.set()
        await release.wait()

    monkeypatch.setattr(Transport, "on_exit_operation", cleanup)
    exit_task = asyncio.create_task(drone.on_exit_operation())
    try:
        await asyncio.wait_for(cleanup_started.wait(), 1)
        assert not (await drone.flight_plan_operation("load", ref)).accepted
        assert drone.events == []
    finally:
        release.set()
        await exit_task
    assert drone._flight_plan_stopping == 0


@pytest.mark.asyncio
async def test_cancel_different_reference_cannot_interrupt_pending_upload(drone, ref):
    drone.block = asyncio.Event()
    upload = asyncio.create_task(drone.flight_plan_operation("load", ref))
    while "load" not in drone.events:
        await asyncio.sleep(0)
    try:
        other = FlightPlanReference(TWIN, OTHER, 1, SHA)
        assert not (await drone.flight_plan_operation("cancel", other)).accepted
        assert not upload.done()
    finally:
        drone.block.set()
        assert (await upload).accepted


@pytest.mark.asyncio
async def test_failed_cancel_keeps_identity_for_safe_retry_but_latches_actuation_fault(
    drone, ref
):
    await drone.flight_plan_operation("load", ref)
    await drone.flight_plan_operation("start", ref)
    drone.ack = CommandOutcome.denied("hold failed")
    assert not (await drone.flight_plan_operation("cancel", ref)).accepted
    assert drone._flight_plan_loaded is not None
    drone.ack = CommandOutcome.accept()
    assert (await drone.flight_plan_operation("cancel", ref)).accepted
    assert drone._flight_plan_loaded is None
    assert not (await drone.flight_plan_operation("load", ref)).accepted


@pytest.mark.parametrize("payload", [None, [], "bad", 1])
def test_non_object_announcement_clears_advisory_reference(drone, ref, payload):
    drone._on_flight_plan_announcement(announce(ref))
    drone._on_flight_plan_announcement(payload)
    assert drone.flight_plan_reference is None
    assert drone.events == []


@pytest.mark.asyncio
async def test_composed_mixins_share_actuation_faults(ref):
    import time

    from cyberwave.driver import CommandArgs

    class Combined(FlightPlanMixin, DroneMixin, Transport):
        DRONE_COMMANDS = (CommandArgs("takeoff"),)
        FLIGHT_PLAN_OPERATIONS = frozenset({"load", "start", "cancel"})

        async def validate_flight_plan(self, plan, *, operation):
            return CommandOutcome.accept()

        async def execute_flight_plan(self, plan, *, operation):
            self.events.append(operation)
            return (
                CommandOutcome.denied("native hold failed")
                if operation == "cancel"
                else CommandOutcome.accept()
            )

        async def validate_drone_command(self, command):
            return CommandOutcome.accept()

        async def execute_drone_command(self, command):
            self.events.append(command.spec.name)
            return CommandOutcome.accept()

        async def stop_drone(self, *, reason):
            self.events.append("manual_hold")
            return CommandOutcome.accept()

    api = Mock(
        get=Mock(return_value=plan()),
        mark_loaded=Mock(return_value=plan(status="loaded")),
    )
    d = Combined(
        twin=SimpleNamespace(uuid=TWIN, flight_plans=api), auto_register_interface=False
    )
    d.events = []
    d._lifecycle_state = DriverLifecycleState.ACTIVE
    d._operation_mode = DriverOperationMode.TELEOP_REMOTE
    await d.flight_plan_operation("load", ref)
    await d.flight_plan_operation("start", ref)
    d._drone_engaged = True
    assert not (await d.flight_plan_operation("cancel", ref)).accepted
    assert "manual_hold" in d.events
    assert not (
        await d._on_drone_command(
            {"command": "takeoff", "source_type": "tele", "timestamp": time.time()}
        )
    ).accepted
    assert "takeoff" not in d.events
    # A standalone manual-control fault must also prevent new mission operations.
    d._flight_plan_fault = False
    d._drone_fault = "manual hold failed"
    d.events.clear()
    assert not (await d.flight_plan_operation("load", ref)).accepted
    assert d.events == []


@pytest.mark.asyncio
async def test_cancel_old_cached_plan_cannot_interrupt_a_new_plan_upload(drone, ref):
    await drone.flight_plan_operation("load", ref)
    next_ref = FlightPlanReference(TWIN, OTHER, 1, SHA)
    drone.twin.flight_plans.get.return_value = plan(uuid=OTHER)
    entered, release = asyncio.Event(), asyncio.Event()

    async def validation(plan, *, operation):
        entered.set()
        await release.wait()
        return CommandOutcome.accept()

    drone.validate_flight_plan = validation
    upload = asyncio.create_task(drone.flight_plan_operation("load", next_ref))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert not (await drone.flight_plan_operation("cancel", ref)).accepted
        assert not upload.done()
    finally:
        upload.cancel()
        await asyncio.gather(upload, return_exceptions=True)
        release.set()
