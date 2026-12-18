"""Drone interface conformance with fake devices only; no vendor SDK or robot."""

import asyncio
import time

import pytest

from cyberwave.driver import (
    BaseDriver,
    CameraStreamMixin,
    CommandArg,
    CommandArgs,
    CommandOutcome,
    DriverLifecycleState,
    DriverOperationMode,
    DroneMixin,
)
from cyberwave.driver.command_response import invoke_command_listener


class FakeTransport(BaseDriver):
    REGISTRY_ID = "test/drone"

    @classmethod
    def create(cls):
        return cls(None, auto_register_interface=False)

    async def on_configure(self):
        pass

    async def on_connect_to_device(self):
        pass

    async def on_register_callbacks(self):
        pass

    async def on_activate(self):
        pass

    async def on_shutdown(self):
        self.events.append("device_cleanup")

    async def on_exit_operation(self):
        self.events.append("parent_exit")

    async def on_tick(self):
        self.events.append("parent_tick")


class FakeDrone(DroneMixin, FakeTransport):
    DRONE_COMMANDS = (
        CommandArgs("takeoff"),
        CommandArgs("land"),
        CommandArgs("hover"),
        CommandArgs(
            "move_forward",
            continuous=True,
            args=(
                CommandArg(
                    "stick", type="number", unit="normalized", minimum=-1, maximum=1
                ),
            ),
        ),
    )

    def __init__(self, *args, **kwargs):
        self.events = []
        self.commands = []
        self.ready = True
        super().__init__(*args, **kwargs)

    async def validate_drone_command(self, command):
        return (
            CommandOutcome.accept()
            if self.ready
            else CommandOutcome.rejected("device link is down")
        )

    async def execute_drone_command(self, command):
        self.commands.append(command)
        return CommandOutcome.accept()

    async def stop_drone(self, *, reason):
        self.events.append(reason)
        return CommandOutcome.accept()


@pytest.fixture
def drone():
    driver = FakeDrone.create()
    driver._lifecycle_state = DriverLifecycleState.ACTIVE
    driver._operation_mode = DriverOperationMode.TELEOP_REMOTE
    return driver


def request(command="takeoff", **kwargs):
    return {
        "command": command,
        "source_type": "tele",
        "timestamp": time.time(),
        "data": {},
        **kwargs,
    }


def test_only_declared_capabilities_and_management_are_exported(drone):
    catalog = drone.cw_driver["mqtt"]["commands"]["supported"]
    assert {c if isinstance(c, str) else c["name"] for c in catalog} == {
        "stop",
        "takeoff",
        "land",
        "hover",
        "move_forward",
    }
    active = drone._interface.command_dispatch_table(DriverOperationMode.TELEOP_REMOTE)
    idle = drone._interface.command_dispatch_table(DriverOperationMode.NO_OP)
    assert "takeoff" in active and "takeoff" not in idle and "stop" in idle
    publishers = drone._interface.tick_publishers_for_mode(DriverOperationMode.NO_OP)
    assert {e.topic.leaf for e in publishers} >= {
        "flight_state",
        "gps",
        "position",
        "rotation",
        "battery/status",
    }


@pytest.mark.asyncio
async def test_dispatch_uses_sdk_outcome_and_preserves_native_takeoff(drone):
    outcome = await invoke_command_listener(drone._on_drone_command, request())
    assert outcome.accepted
    assert drone.commands[0].spec.name == "takeoff"
    assert dict(drone.commands[0].data) == {}  # no invented altitude
    assert drone.commands[0].valid_until > time.monotonic()


@pytest.mark.parametrize(
    "change",
    [
        {"source_type": "edge"},
        {"source_type": "sim_tele"},
        {"source_type": "edit"},
        {"source_type": None},
        {"timestamp": None},
        {"timestamp": True},
        {"timestamp": float("nan")},
        {"timestamp": float("inf")},
        {"timestamp": 10**1000},
        {"timestamp": 0},
        {"timestamp": lambda: time.time() + 10},
        {"timestamp": "123"},
        {"data": {"altitude": 2}},
        {"data": []},
        {"data": None},
        {"command": "emergency_stop"},
        {"command": []},
    ],
)
@pytest.mark.asyncio
async def test_bad_commands_never_reach_device(drone, change):
    change = {
        key: value() if callable(value) else value for key, value in change.items()
    }
    assert not (await drone._on_drone_command(request(**change))).accepted
    assert drone.commands == []


@pytest.mark.parametrize("value", [-2, 2, float("nan"), "0.5", True, None])
@pytest.mark.asyncio
async def test_stick_is_typed_bounded_and_never_a_velocity(drone, value):
    assert not (
        await drone._on_drone_command(request("move_forward", data={"stick": value}))
    ).accepted
    assert not (
        await drone._on_drone_command(request("move_forward", data={"linear_x": 1}))
    ).accepted
    assert not drone.commands


@pytest.mark.asyncio
async def test_manual_request_has_device_lease_and_watchdog_stops(drone):
    original = request("move_forward", data={"stick": 0.25})
    assert (await drone._on_drone_command(original)).accepted
    command = drone.commands[-1]
    assert 0 < command.valid_until - time.monotonic() <= drone.DRONE_MANUAL_TIMEOUT_S
    assert command.data["stick"] == 0.25
    original["data"]["stick"] = 0.9
    assert command.data["stick"] == 0.25
    with pytest.raises(TypeError):
        command.data["stick"] = 0.9
    drone._drone_deadlines["move_forward"] = time.monotonic() - 1
    await drone.on_tick()
    assert drone.events == ["watchdog", "parent_tick"]
    assert not drone._drone_deadlines


@pytest.mark.asyncio
async def test_device_readiness_and_lifecycle_are_not_assumed(drone):
    drone.ready = False
    assert not (await drone._on_drone_command(request())).accepted
    assert not drone.commands
    drone.ready = True
    drone._operation_mode = DriverOperationMode.NO_OP
    assert not (await drone._on_drone_command(request())).accepted
    drone._operation_mode = DriverOperationMode.TELEOP_REMOTE
    drone._lifecycle_state = DriverLifecycleState.RECONNECTING
    assert not (await drone._on_drone_command(request())).accepted
    assert not drone.commands


@pytest.mark.asyncio
async def test_stop_holds_without_disabling_keyboard_and_no_motor_cut(drone):
    await drone._on_drone_command(request("move_forward"))
    assert (await drone._on_stop_cmd(request("stop"))).accepted
    assert drone.operation_mode == DriverOperationMode.TELEOP_REMOTE
    assert drone.events == ["stop"]
    assert (await drone._on_drone_command(request("move_forward"))).accepted
    await drone._set_operation_mode(DriverOperationMode.NO_OP)
    assert drone.events[-2:] == ["control_changed", "parent_exit"]


@pytest.mark.asyncio
async def test_simulation_can_never_actuate_hardware(drone):
    class SimDrone(FakeDrone):
        DRONE_SOURCE_TYPE = "sim"

    sim = SimDrone.create()
    sim._lifecycle_state = DriverLifecycleState.ACTIVE
    sim._operation_mode = DriverOperationMode.TELEOP_REMOTE
    assert not (await sim._on_drone_command(request())).accepted
    assert (await sim._on_drone_command(request(source_type="sim_tele"))).accepted
    assert not (
        await drone._on_stop_cmd(request("stop", source_type="sim_tele"))
    ).accepted


@pytest.mark.asyncio
async def test_stop_cancels_inflight_and_refuses_already_queued_command(drone):
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def blocked(command):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    drone.execute_drone_command = blocked
    first = asyncio.create_task(drone._on_drone_command(request()))
    await started.wait()
    queued = asyncio.create_task(drone._on_drone_command(request("land")))
    await asyncio.sleep(0)
    await drone._on_stop_cmd(request("stop"))
    assert cleaned.is_set()
    assert not (await first).accepted
    assert not (await queued).accepted
    assert drone.events == ["stop"]


@pytest.mark.asyncio
async def test_timeout_stops_before_reporting_failure(drone):
    drone.DRONE_COMMAND_TIMEOUT_S = 0.01

    async def blocked(command):
        await asyncio.Event().wait()

    drone.execute_drone_command = blocked
    assert (await drone._on_drone_command(request())).status == "timeout"
    assert drone.events == ["command_timeout"]


@pytest.mark.asyncio
async def test_parent_cancellation_stops_and_propagates(drone):
    started = asyncio.Event()

    async def blocked(command):
        started.set()
        await asyncio.Event().wait()

    drone.execute_drone_command = blocked
    task = asyncio.create_task(drone._on_drone_command(request()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert drone.events == ["cancelled"]


@pytest.mark.asyncio
async def test_hold_failure_refuses_further_motion_and_teardown_still_runs(drone):
    await drone._on_drone_command(request())

    async def broken(*, reason):
        raise ConnectionError("device lost")

    drone.stop_drone = broken
    assert not (await drone._on_stop_cmd(request("stop"))).accepted
    assert not (await drone._on_drone_command(request("land"))).accepted
    assert len(drone.commands) == 1
    await drone.on_shutdown()
    assert drone.events[-1] == "device_cleanup"


def test_telemetry_is_measured_copied_and_available_in_no_op(drone):
    payload = {"source_type": "edge", "timestamp": time.time(), "percentage": 73}
    drone.update_drone_telemetry("battery/status", payload)
    payload["percentage"] = 0
    assert drone._drone_telemetry_payload("battery/status")["percentage"] == 73
    result = drone._drone_telemetry_payload("battery/status")
    result["percentage"] = 0
    assert drone._drone_telemetry_payload("battery/status")["percentage"] == 73
    drone.update_drone_telemetry("battery/status", None)
    assert drone._drone_telemetry_payload("battery/status") is None
    assert drone._drone_telemetry_payload("position") is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"source_type": "sim", "timestamp": time.time()},
        {"source_type": "edge", "timestamp": True},
        {"source_type": "edge", "timestamp": float("nan")},
        {"source_type": "edge", "timestamp": 10**1000},
        {
            "source_type": "edge",
            "timestamp": time.time(),
            "position": {"x": float("inf")},
        },
    ],
)
def test_invalid_telemetry_is_not_published(drone, payload):
    with pytest.raises(ValueError):
        drone.update_drone_telemetry("position", payload)
    assert drone._drone_telemetry_payload("position") is None


def test_stale_telemetry_is_not_restamped(drone):
    payload = {"source_type": "edge", "timestamp": time.time() - 60, "is_flying": False}
    drone.update_drone_telemetry("flight_state", payload)
    assert drone._drone_telemetry_payload("flight_state") is None
    assert (
        drone._drone_telemetry["flight_state"][1]["timestamp"] == payload["timestamp"]
    )


@pytest.mark.parametrize(
    "specs",
    [
        (CommandArgs("stop"),),
        (CommandArgs("status"),),
        (CommandArgs("takeoff"), CommandArgs("takeoff")),
        (CommandArgs("takeoff", args=(CommandArg("altitude", unit="m"),)),),
    ],
)
def test_invalid_capability_declaration_fails_before_device_setup(specs):
    class Invalid(FakeDrone):
        DRONE_COMMANDS = specs

    with pytest.raises(ValueError):
        Invalid.create()


def test_required_hooks_and_camera_composition_without_camera_dependencies():
    class Incomplete(DroneMixin, FakeTransport):
        pass

    with pytest.raises(TypeError):
        Incomplete.create()

    class WithCamera(CameraStreamMixin, FakeDrone):
        pass

    assert isinstance(WithCamera.create(), DroneMixin)


@pytest.mark.asyncio
async def test_velocity_profile_preserves_units_and_legacy_wire_shape(drone):
    class VelocityDrone(FakeDrone):
        DRONE_COMMANDS = (
            CommandArgs(
                "move_forward",
                continuous=True,
                args=(
                    CommandArg(
                        "linear_x",
                        type="number",
                        unit="m/s",
                        required=True,
                        minimum=0,
                        maximum=2,
                    ),
                ),
            ),
        )

    d = VelocityDrone.create()
    d._operation_mode = DriverOperationMode.TELEOP_REMOTE
    d._lifecycle_state = DriverLifecycleState.ACTIVE
    assert (
        await d._on_drone_command(request("move_forward", data={"linear_x": 1.5}))
    ).accepted
    assert d.commands[-1].data["linear_x"] == 1.5
    assert d.commands[-1].spec.args[0].unit == "m/s"
    assert not (
        await d._on_drone_command(request("move_forward", data={"stick": 0.5}))
    ).accepted


@pytest.mark.asyncio
async def test_frontend_safety_request_id_is_metadata_not_actuation(drone):
    assert (
        await drone._on_drone_command(
            request("land", data={"client_request_id": "safety-1"})
        )
    ).accepted
    assert dict(drone.commands[-1].data) == {}


@pytest.mark.asyncio
async def test_completed_ack_cannot_resurrect_a_stopped_manual_lease(drone):
    completed = asyncio.Event()

    async def execute(command):
        completed.set()
        return CommandOutcome.accept()

    drone.execute_drone_command = execute
    handler = asyncio.create_task(drone._on_drone_command(request("move_forward")))
    await completed.wait()
    await drone._on_stop_cmd(request("stop"))
    assert not (await handler).accepted
    assert not drone._drone_deadlines


@pytest.mark.asyncio
async def test_missing_readiness_never_authorizes_actuation(drone):
    async def invalid(command):
        return None

    drone.validate_drone_command = invalid
    assert not (await drone._on_drone_command(request())).accepted
    assert not drone.commands
    assert not drone.events  # No unauthorized hold when no device action was attempted.


@pytest.mark.asyncio
async def test_enum_required_arguments_and_absent_defaults(drone):
    class Configured(FakeDrone):
        DRONE_COMMANDS = (
            CommandArgs(
                "gimbal_rotate",
                args=(
                    CommandArg(
                        "pitch", type="number", unit="rad", minimum=-1, maximum=1
                    ),
                    CommandArg("yaw", type="number", unit="rad", minimum=-1, maximum=1),
                    CommandArg(
                        "mode", "absolute", type="string", enum=("absolute", "relative")
                    ),
                ),
                required_any_of=("pitch", "yaw"),
            ),
        )

    d = Configured.create()
    d._lifecycle_state = DriverLifecycleState.ACTIVE
    d._operation_mode = DriverOperationMode.TELEOP_REMOTE
    assert not (await d._on_drone_command(request("gimbal_rotate"))).accepted
    assert not (
        await d._on_drone_command(
            request("gimbal_rotate", data={"pitch": 0, "mode": "bad"})
        )
    ).accepted
    assert (
        await d._on_drone_command(request("gimbal_rotate", data={"pitch": 0}))
    ).accepted
    assert dict(d.commands[-1].data) == {"pitch": 0}  # No inserted mode/default.
