"""Monotonic source stamps on measured joint state (environment sync stage 1).

Covers :func:`cyberwave.utils.source_time.enrich_joint_update` and the three
publish paths that call it: ``update_joints_state``, registry tick publishers and
ROS 2 forwards.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from cyberwave.driver import (
    BaseDriver,
    CallbackGroup,
    DriverInterfaceRegistry,
    DriverLifecycleState,
    DriverOperationMode,
    PublisherArgs,
    TopicSpec,
)
from cyberwave.driver.ros2.message_payload import (
    joint_positions_from_transport_payload,
)
from cyberwave.driver.ros2.ros_publishers import _publish_forward_payload
from cyberwave.mqtt import CyberwaveMQTTClient
from cyberwave.utils import source_time
from cyberwave.utils.source_time import enrich_joint_update, local_clock_id

CLOCK = "boottime:11111111-2222-3333-4444-555555555555"
TWIN = "00000000-0000-0000-0000-000000000042"
OFFSET = 1_700_000_000_000_000_000


@pytest.fixture(autouse=True)
def _fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    local_clock_id.cache_clear()
    monkeypatch.setattr(source_time, "local_clock_id", lambda: CLOCK)
    monkeypatch.setattr(source_time, "monotonic_ns", lambda: 123_456_789)
    monkeypatch.setattr(source_time, "clock_epoch_offset_ns", lambda: OFFSET)
    yield
    local_clock_id.cache_clear()


# --- the helper ------------------------------------------------------------


def test_flat_payload_becomes_aggregated() -> None:
    flat = {"source_type": "edge", "_1": 0.5, "_2": -0.25, "timestamp": 10.0}

    out = enrich_joint_update(TWIN, flat, source_timestamp_ns=42)

    assert out == {
        "source_type": "edge",
        "timestamp": 10.0,
        "positions": {"_1": 0.5, "_2": -0.25},
        "source_timestamp_ns": 42,
        "clock_id": CLOCK,
        "clock_epoch_offset_ns": OFFSET,
    }
    # Neither field reads back as a joint.
    assert joint_positions_from_transport_payload(out) == {"_1": 0.5, "_2": -0.25}
    assert flat == {"source_type": "edge", "_1": 0.5, "_2": -0.25, "timestamp": 10.0}


def test_nan_joint_moves_into_positions_with_the_rest() -> None:
    flat = {"source_type": "edge", "_1": 0.5, "_2": float("nan")}

    out = enrich_joint_update(TWIN, flat)

    assert set(out["positions"]) == {"_1", "_2"}
    assert "_2" not in out
    assert joint_positions_from_transport_payload(out) == {"_1": 0.5}


def test_flat_payload_keeps_sibling_maps_and_gains_a_timestamp() -> None:
    flat = {"source_type": "edge", "_1": 0.5, "velocities": {"_1": 0.1}}

    out = enrich_joint_update(TWIN, flat)

    assert out["positions"] == {"_1": 0.5}
    assert out["velocities"] == {"_1": 0.1}
    assert isinstance(out["timestamp"], float)
    assert out["source_timestamp_ns"] == 123_456_789


def test_aggregated_payload_gains_the_fields() -> None:
    payload = {"source_type": "edge", "positions": {"_1": 0.5}, "timestamp": 1.0}

    out = enrich_joint_update(TWIN, payload, source_timestamp_ns=7)

    assert out == {
        **payload,
        "source_timestamp_ns": 7,
        "clock_id": CLOCK,
        "clock_epoch_offset_ns": OFFSET,
    }


@pytest.mark.parametrize(
    "command",
    [
        {"source_type": "tele", "target_positions": {"_1": 0.5}},
        {"source_type": "tele", "target_velocities": {"_1": 0.5}},
        {"source_type": "tele", "_1": 0.5, "as_targets": True},
    ],
)
def test_commands_are_untouched(command: dict[str, Any]) -> None:
    assert enrich_joint_update(TWIN, command) is command


def test_driver_supplied_stamp_wins() -> None:
    payload = {
        "positions": {"_1": 0.5},
        "source_timestamp_ns": 99,
        "clock_id": "ptp:arm-0",
    }

    out = enrich_joint_update(TWIN, payload, source_timestamp_ns=1)

    assert out["source_timestamp_ns"] == 99
    assert out["clock_id"] == "ptp:arm-0"
    # Another clock's offset can't be read here.
    assert "clock_epoch_offset_ns" not in out


def test_driver_offset_for_its_own_clock_is_kept() -> None:
    payload = {
        "positions": {"_1": 0.5},
        "source_timestamp_ns": 99,
        "clock_id": "ptp:arm-0",
        "clock_epoch_offset_ns": 5,
    }

    assert enrich_joint_update(TWIN, payload)["clock_epoch_offset_ns"] == 5


def test_driver_stamp_without_a_clock_gets_this_computers_clock() -> None:
    payload = {"positions": {"_1": 0.5}, "source_timestamp_ns": 99}

    out = enrich_joint_update(TWIN, payload, source_timestamp_ns=1)

    assert out["source_timestamp_ns"] == 99
    assert out["clock_id"] == CLOCK


@pytest.mark.parametrize(
    "half",
    [
        {"clock_id": "ptp:arm-0"},
        {"source_timestamp_ns": -1, "clock_id": "ptp:arm-0"},
        {"source_timestamp_ns": 1.5, "clock_id": "ptp:arm-0"},
        {"source_timestamp_ns": True, "clock_id": "ptp:arm-0"},
        {"source_timestamp_ns": 99, "clock_id": ""},
    ],
)
def test_half_a_stamp_is_removed_not_published(half: dict[str, Any]) -> None:
    payload = {"source_type": "edge", "_1": 0.5, **half}

    out = enrich_joint_update(TWIN, payload, source_timestamp_ns=1)

    assert "source_timestamp_ns" not in out
    assert "clock_id" not in out
    assert "clock_epoch_offset_ns" not in out
    assert out["positions"] == {"_1": 0.5}


def test_caller_clock_id_is_used() -> None:
    out = enrich_joint_update(
        TWIN, {"positions": {"_1": 0.5}}, source_timestamp_ns=5, clock_id="ptp:x"
    )

    assert (out["source_timestamp_ns"], out["clock_id"]) == (5, "ptp:x")


@pytest.mark.parametrize(
    ("stamp", "clock"),
    [
        (None, "ptp:x"),
        (-1, None),
        (1.0, None),
        (True, None),
        (1, ""),
        (1, " boottime:x"),
        (1, "boottime:x\n"),
    ],
)
def test_validate_source_stamp_refuses_what_cannot_be_aligned(
    stamp: Any, clock: Any
) -> None:
    with pytest.raises(ValueError):
        source_time.validate_source_stamp(stamp, clock)


def test_driver_stamp_on_a_flat_payload_is_not_read_as_a_joint() -> None:
    payload = {"_1": 0.5, "source_timestamp_ns": 99, "clock_id": "ptp:arm-0"}

    out = enrich_joint_update(TWIN, payload)

    assert out["positions"] == {"_1": 0.5}
    assert out["source_timestamp_ns"] == 99


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "joint_state", "joint_name": "_1", "joint_state": {"position": 1}},
        {"source_type": "edge", "timestamp": 1.0},
        "not a dict",
    ],
)
def test_non_joint_payloads_are_untouched(payload: Any) -> None:
    assert enrich_joint_update(TWIN, payload) is payload


def test_no_clock_id_means_no_stamp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source_time, "local_clock_id", lambda: None)
    flat = {"source_type": "edge", "_1": 0.5}

    assert enrich_joint_update(TWIN, flat) is flat


# --- clock_id minting ------------------------------------------------------


def test_epoch_offset_maps_the_monotonic_clock_onto_the_wall_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    walls = iter([1_000, 1_010, 2_000, 2_002, 3_000, 3_020])
    monkeypatch.setattr(source_time.time, "time_ns", lambda: next(walls))
    monos = iter([500, 1_500, 2_500])
    monkeypatch.setattr(source_time, "monotonic_ns", lambda: next(monos))

    # The tightest bracket (2_000..2_002) wins: midpoint 2_001 minus 1_500.
    assert source_time.clock_epoch_offset_ns() == 501


def test_linux_clock_id_is_boottime_boot_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    local_clock_id.cache_clear()
    monkeypatch.setattr(source_time.sys, "platform", "linux")
    monkeypatch.setattr(source_time, "MONOTONIC_CLOCK_NAME", "CLOCK_BOOTTIME")
    monkeypatch.setattr(source_time, "_read_linux_boot_id", lambda: "abc-123")

    assert local_clock_id() == "boottime:abc-123"


def test_linux_without_boot_id_has_no_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    local_clock_id.cache_clear()
    monkeypatch.setattr(source_time.sys, "platform", "linux")
    monkeypatch.setattr(source_time, "_read_linux_boot_id", lambda: None)

    assert local_clock_id() is None


def test_macos_clock_id_is_boot_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    local_clock_id.cache_clear()
    monkeypatch.setattr(source_time.sys, "platform", "darwin")
    monkeypatch.setattr(
        source_time, "_read_darwin_boot_session_uuid", lambda: "SESSION-UUID"
    )

    assert local_clock_id() == "monotonic:SESSION-UUID"


def test_other_platforms_have_no_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    local_clock_id.cache_clear()
    monkeypatch.setattr(source_time.sys, "platform", "win32")

    assert local_clock_id() is None


# --- path 1: update_joints_state -------------------------------------------


@pytest.fixture
def mqtt_client() -> CyberwaveMQTTClient:
    with patch("cyberwave.mqtt.mqtt.Client"):
        client = CyberwaveMQTTClient(
            mqtt_broker="localhost",
            mqtt_port=1883,
            mqtt_username="user",
            api_key="api_key_secret",
            auto_connect=False,
            source_type="edge",
        )
    client._handle_twin_update_with_telemetry = MagicMock()
    client.publish = MagicMock()
    return client


def test_update_joints_state_stamps_measured_state(
    mqtt_client: CyberwaveMQTTClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cyberwave.mqtt.monotonic_ns", lambda: 555)

    mqtt_client.update_joints_state(TWIN, {"_1": 0.5})

    topic, message = mqtt_client.publish.call_args.args[:2]
    assert topic == f"cyberwave/joint/{TWIN}/update"
    assert message["positions"] == {"_1": 0.5}
    assert "_1" not in message
    assert message["source_timestamp_ns"] == 555
    assert message["clock_id"] == CLOCK


def test_update_joints_state_keeps_the_read_time_of_a_delayed_publish(
    mqtt_client: CyberwaveMQTTClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Read at 100, published at 555: the stamp says when the joints were read.
    monkeypatch.setattr("cyberwave.mqtt.monotonic_ns", lambda: 555)

    mqtt_client.update_joints_state(TWIN, {"_1": 0.5}, source_timestamp_ns=100)

    _, message = mqtt_client.publish.call_args.args[:2]
    assert message["source_timestamp_ns"] == 100
    assert message["clock_id"] == CLOCK


def test_update_joints_state_takes_a_stamp_from_another_clock(
    mqtt_client: CyberwaveMQTTClient,
) -> None:
    mqtt_client.update_joints_state(
        TWIN, {"_1": 0.5}, source_timestamp_ns=100, clock_id="ptp:arm-0"
    )

    _, message = mqtt_client.publish.call_args.args[:2]
    assert (message["source_timestamp_ns"], message["clock_id"]) == (100, "ptp:arm-0")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"clock_id": "ptp:arm-0"},
        {"source_timestamp_ns": -5},
        {"source_timestamp_ns": 1, "as_targets": True},
    ],
)
def test_update_joints_state_refuses_a_bad_stamp(
    mqtt_client: CyberwaveMQTTClient, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        mqtt_client.update_joints_state(TWIN, {"_1": 0.5}, **kwargs)
    mqtt_client.publish.assert_not_called()


def test_update_joints_state_leaves_targets_alone(
    mqtt_client: CyberwaveMQTTClient,
) -> None:
    mqtt_client.update_joints_state(TWIN, {"_1": 0.5}, as_targets=True)

    _, message = mqtt_client.publish.call_args.args[:2]
    assert message["target_positions"] == {"_1": 0.5}
    assert "source_timestamp_ns" not in message
    assert "clock_id" not in message


# --- path 2: registry tick publishers ---------------------------------------


class _JointDriver(BaseDriver):
    REGISTRY_ID = "acme/arm"
    driver_family = "python"
    TICK_RATE_HZ = 10.0

    def __init__(self, twin: Any, topic: TopicSpec) -> None:
        self._topic = topic
        super().__init__(None, twin=twin)

    @classmethod
    def create(cls, *args: Any, **kwargs: Any) -> _JointDriver:
        raise NotImplementedError

    async def on_configure(self) -> None: ...

    async def on_connect_to_device(self) -> None: ...

    async def on_register_callbacks(self) -> None: ...

    async def on_activate(self) -> None: ...

    async def on_shutdown(self) -> None: ...

    def define_interface(self, iface: DriverInterfaceRegistry) -> None:
        iface.add_publisher(
            self._topic,
            CallbackGroup(callback=lambda: {"source_type": "edge", "_1": 0.5}),
            publisher=PublisherArgs(rate_hz=10.0),
            operation_modes=frozenset(DriverOperationMode),
        )


def _run_registry_tick(topic: TopicSpec) -> list[tuple[str, dict[str, Any]]]:
    published: list[tuple[str, dict[str, Any]]] = []
    twin = SimpleNamespace(uuid=TWIN, environment_id="env-1", name="arm", client=None)
    driver = _JointDriver(twin, topic)
    driver._lifecycle_state = DriverLifecycleState.ACTIVE
    driver._operation_mode = DriverOperationMode.NO_OP
    driver._publisher_tick_counter = 0
    driver._cw = SimpleNamespace(
        mqtt=SimpleNamespace(
            publish=lambda path, payload: published.append((path, payload)),
            topic_prefix="",
        )
    )
    asyncio.run(driver._run_registry_publishers())
    return published


def test_registry_joint_publisher_is_stamped() -> None:
    published = _run_registry_tick(
        TopicSpec(namespace="joint", leaf="update", payload_schema_ref="JointState")
    )

    [(path, payload)] = published
    assert path == f"cyberwave/joint/{TWIN}/update"
    assert payload["positions"] == {"_1": 0.5}
    assert payload["clock_id"] == CLOCK
    assert isinstance(payload["source_timestamp_ns"], int)


def test_registry_other_topics_are_not_stamped() -> None:
    published = _run_registry_tick(
        TopicSpec(namespace="twin", leaf="telemetry", payload_schema_ref="Telemetry")
    )

    [(_, payload)] = published
    assert payload == {"source_type": "edge", "_1": 0.5}


# --- path 3: ROS 2 forwards ------------------------------------------------


def _forward(topic: TopicSpec, payload: dict[str, Any]) -> dict[str, Any]:
    iface = DriverInterfaceRegistry()
    iface.add_publisher(topic, CallbackGroup())
    [entry] = iface._publishers
    driver = MagicMock()
    asyncio.run(
        _publish_forward_payload(
            driver,
            entry,
            payload,
            twin_uuid=TWIN,
            prefix="",
            received_ns=777,
        )
    )
    return driver._require_client.return_value.mqtt.publish.call_args.args[1]


def test_ros_joint_forward_is_stamped_with_receive_time() -> None:
    sent = _forward(
        TopicSpec(namespace="joint", leaf="update", payload_schema_ref="JointState"),
        {"source_type": "edge", "joint1": 0.1, "timestamp": 1.0},
    )

    assert sent["positions"] == {"joint1": 0.1}
    assert sent["source_timestamp_ns"] == 777
    assert sent["clock_id"] == CLOCK


def test_ros_other_forwards_are_not_stamped() -> None:
    payload = {"source_type": "edge", "value": 1.0}

    sent = _forward(
        TopicSpec(topic_slug="cyberwave/test/{twin_uuid}/x", payload_schema_ref="X"),
        payload,
    )

    assert sent == payload
