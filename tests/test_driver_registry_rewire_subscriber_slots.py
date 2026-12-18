"""Registry re-wires keep the mixins' slots on the shared command topic (CYB-5354).

Uses the real MQTT client: ``FakeMqtt`` and ``MagicMock`` have no real ``unsubscribe``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _mqtt_fakes import mqtt_client, v5_message

from cyberwave.driver import BaseCameraDriver
from cyberwave.driver.base import BaseDriver
from cyberwave.driver.interface.args import (
    CallbackGroup,
    CommandArgs,
    DriverOperationMode,
    TopicSpec,
)
from cyberwave.driver.interface.registry import DriverInterfaceRegistry
from cyberwave.driver.interface.registry_mixin import InterfaceRegistryMixin
from cyberwave.driver.sensors import camera_source
from cyberwave.driver.sensors.audio import AudioStreamMixin
from cyberwave.driver.sensors.video import VideoStreamMixin

TWIN = "00000000-0000-0000-0000-000000005354"
VIDEO = "video_commands"
AUDIO = "audio_commands"
NO_OP = DriverOperationMode.NO_OP
LOCAL = DriverOperationMode.TELEOP_LOCAL
REMOTE = DriverOperationMode.TELEOP_REMOTE
COMMAND_TOPIC = TopicSpec(
    namespace="twin", leaf="command", payload_schema_ref="TwinCommandPayload"
)
EVENTS_TOPIC = TopicSpec(
    namespace="twin", leaf="p1_probe_events", payload_schema_ref="TwinCommandPayload"
)


class _Probe(VideoStreamMixin, AudioStreamMixin, InterfaceRegistryMixin):
    """Registry plus video and audio mixins on one real client."""

    def __init__(
        self,
        mqtt: Any,
        extra: Callable[[_Probe, DriverInterfaceRegistry], None] | None = None,
    ) -> None:
        self._cw = SimpleNamespace(mqtt=mqtt, config=SimpleNamespace(source_type="edge"))
        self.twin_uuid = TWIN
        self._mqtt_prefix = mqtt.topic_prefix
        self._extra = extra
        self.grips = 0
        self.events = 0
        self._init_interface_registry(auto_register_interface=False)

    def define_interface(self, iface: DriverInterfaceRegistry) -> None:
        iface.add_listener(
            COMMAND_TOPIC,
            CallbackGroup(self._on_grip),
            command=CommandArgs(name="grip", args=()),
        )
        if self._extra is not None:
            self._extra(self, iface)

    async def _on_grip(self, _envelope: dict[str, Any]) -> None:
        self.grips += 1

    async def _on_start_video_async(self) -> None:
        pass

    async def _on_stop_video_async(self) -> None:
        pass

    async def _on_start_audio_async(self) -> None:
        pass

    async def _on_stop_audio_async(self) -> None:
        pass

    def _transition_to(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    async def _wire_zenoh_from_registry(self) -> None:
        pass

    async def _teardown_zenoh_registry(self) -> None:
        pass


def _command_topic(client: Any) -> str:
    return f"{client.topic_prefix}cyberwave/twin/{TWIN}/command"


def _slots(client: Any, topic: str) -> set[Any]:
    return set(client._handlers.get(topic, {}))


def _broker_unsubscribed(client: Any, topic: str) -> bool:
    return any(call.args[0] == topic for call in client.client.unsubscribe.call_args_list)


def _broker_subscribes(client: Any, topic: str) -> int:
    return sum(1 for call in client.client.subscribe.call_args_list if call.args[0] == topic)


async def _deliver(client: Any, topic: str, payload: dict[str, Any]) -> None:
    """Hand *payload* to the client as paho's network thread would."""
    await asyncio.to_thread(client._on_message, None, None, v5_message(topic, payload))


async def _eventually(predicate: Callable[[], bool], timeout: float = 2.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


async def _settle() -> None:
    await asyncio.sleep(0.1)


async def _started(client: Any, **kwargs: Any) -> _Probe:
    """Startup order of ``BaseDriver.run_async``: mixin slots first, then the registry."""
    probe = _Probe(client, **kwargs)
    await probe.register_video_commands_async()
    await probe.register_audio_commands_async()
    await probe._wire_interface_from_registry()
    return probe


def _status_replies(client: Any, command: str) -> int:
    topic = f"{client.topic_prefix}cyberwave/twin/{TWIN}/{command}/status"
    return sum(
        1 for call in client.client.publish.call_args_list if call.args and call.args[0] == topic
    )


async def _assert_mixin_commands_work(client: Any) -> None:
    """Counts status replies, not start hooks: a repeated start only acknowledges."""
    topic = _command_topic(client)
    assert {None, VIDEO, AUDIO} <= _slots(client, topic)
    videos = _status_replies(client, "start_video")
    audios = _status_replies(client, "start_audio")
    await _deliver(client, topic, {"command": "start_video", "source_type": "tele"})
    await _deliver(client, topic, {"command": "start_audio", "source_type": "tele"})
    assert await _eventually(
        lambda: _status_replies(client, "start_video") == videos + 1
        and _status_replies(client, "start_audio") == audios + 1
    )


async def test_a_controller_attached_at_startup_keeps_the_mixin_command_slots() -> None:
    client = mqtt_client()
    probe = await _started(client)

    # As _derive_initial_operation_mode does with a controller attached.
    await probe._set_operation_mode(REMOTE)

    await _assert_mixin_commands_work(client)


async def test_the_builtin_stop_from_teleop_keeps_the_mixin_command_slots() -> None:
    client = mqtt_client()
    probe = await _started(client)
    await probe._set_operation_mode(REMOTE)

    await _deliver(client, _command_topic(client), {"command": "stop", "source_type": "tele"})
    assert await _eventually(lambda: probe.operation_mode == NO_OP)
    await _settle()

    await _assert_mixin_commands_work(client)


@pytest.mark.parametrize(
    "modes",
    [
        (LOCAL,),
        (REMOTE,),
        (LOCAL, REMOTE),
        (REMOTE, NO_OP),
        (LOCAL, REMOTE, NO_OP),
    ],
    ids=["to-local", "to-remote", "local-to-remote", "round-trip", "local-remote-round-trip"],
)
async def test_every_mode_transition_keeps_the_mixin_command_slots(
    modes: tuple[DriverOperationMode, ...],
) -> None:
    client = mqtt_client()
    probe = await _started(client)

    for mode in modes:
        await probe._set_operation_mode(mode)
        assert {None, VIDEO, AUDIO} <= _slots(client, _command_topic(client)), mode

    await _assert_mixin_commands_work(client)


async def test_controller_changes_keep_the_mixin_command_slots() -> None:
    client = mqtt_client()
    probe = await _started(client)

    await probe._on_controller_changed_cmd(
        {
            "command": "controller-changed",
            "controller": {"uuid": "policy-1", "controller_type": "keyboard"},
        }
    )
    assert probe.operation_mode == REMOTE
    await _assert_mixin_commands_work(client)

    await probe._on_controller_changed_cmd({"command": "controller-changed", "controller": None})
    assert probe.operation_mode == NO_OP
    await _assert_mixin_commands_work(client)


async def test_stop_in_no_op_does_not_rewire() -> None:
    client = mqtt_client()
    probe = await _started(client)
    wired = list(probe._wired_mqtt_handlers)

    await probe._on_stop_cmd({"command": "stop"})

    assert probe._wired_mqtt_handlers == wired
    assert not _broker_unsubscribed(client, _command_topic(client))


class _ReconnectingVideoDriver(VideoStreamMixin, BaseDriver):
    REGISTRY_ID = "vendor/camera"

    def __init__(self, mqtt: Any) -> None:
        super().__init__(
            twin=SimpleNamespace(uuid=TWIN, environment_id="env-uuid"),
            client=SimpleNamespace(mqtt=mqtt, config=SimpleNamespace(source_type="edge")),
        )
        self.video_starts = 0

    @classmethod
    def create(cls) -> _ReconnectingVideoDriver:
        return cls(mqtt_client())

    async def on_configure(self) -> None:
        pass

    async def on_connect_to_device(self) -> None:
        pass

    async def on_register_callbacks(self) -> None:
        await self.register_video_commands_async()

    async def on_activate(self) -> None:
        pass

    async def on_shutdown(self) -> None:
        pass

    async def on_reconnect(self) -> bool:
        return True

    async def _on_start_video_async(self) -> None:
        self.video_starts += 1

    async def _on_stop_video_async(self) -> None:
        pass


async def test_a_device_reconnect_keeps_the_video_command_slot() -> None:
    client = mqtt_client()
    driver = _ReconnectingVideoDriver(client)
    driver._transition_to = MagicMock()  # type: ignore[method-assign]
    driver._activate_registry_zenoh = AsyncMock()  # type: ignore[method-assign]
    await driver.on_register_callbacks()
    await driver._wire_interface_from_registry()
    topic = _command_topic(client)

    reconnect = asyncio.create_task(driver._reconnect_loop_async())
    await asyncio.sleep(0)
    driver._connection_lost.set()
    try:
        assert await _eventually(lambda: not driver._connection_lost.is_set())
        await _settle()
        assert {None, VIDEO} <= _slots(client, topic)
        await _deliver(client, topic, {"command": "start_video", "source_type": "tele"})
        assert await _eventually(lambda: driver.video_starts == 1)
    finally:
        driver.request_shutdown()
        await reconnect


@pytest.mark.parametrize(
    "key", ["video_commands", "audio_commands", "speaker_commands", "microphone_commands"]
)
async def test_any_keyed_slot_on_the_command_topic_survives_a_rewire(key: str) -> None:
    client = mqtt_client()
    probe = _Probe(client)
    topic = _command_topic(client)
    received: list[Any] = []
    client.subscribe(topic, received.append, subscriber_key=key)
    await probe._wire_interface_from_registry()

    await probe._set_operation_mode(REMOTE)

    assert key in _slots(client, topic)
    await _deliver(client, topic, {"command": "anything", "source_type": "tele"})
    assert await _eventually(lambda: len(received) == 1)


async def test_a_keyed_slot_on_a_listener_topic_survives_a_rewire() -> None:
    def events_listener(probe: _Probe, iface: DriverInterfaceRegistry) -> None:
        async def on_event(_envelope: dict[str, Any]) -> None:
            probe.events += 1

        iface.add_listener(
            EVENTS_TOPIC,
            CallbackGroup(on_event),
            operation_modes=frozenset(DriverOperationMode),
        )

    client = mqtt_client()
    probe = _Probe(client, extra=events_listener)
    topic = f"{client.topic_prefix}cyberwave/twin/{TWIN}/p1_probe_events"
    received: list[Any] = []
    client.subscribe(topic, received.append, subscriber_key="observer")
    await probe._wire_interface_from_registry()

    await probe._set_operation_mode(REMOTE)

    assert {None, "observer"} <= _slots(client, topic)
    await _deliver(client, topic, {"source_type": "tele"})
    assert await _eventually(lambda: len(received) == 1 and probe.events == 1)


async def test_a_rewire_sends_no_broker_traffic_for_a_shared_topic() -> None:
    client = mqtt_client()
    probe = await _started(client)
    topic = _command_topic(client)
    subscribes = _broker_subscribes(client, topic)

    await probe._set_operation_mode(REMOTE)

    assert not _broker_unsubscribed(client, topic)
    assert _broker_subscribes(client, topic) == subscribes


async def test_a_rewire_still_releases_a_topic_only_the_registry_uses() -> None:
    client = mqtt_client()
    probe = _Probe(client)
    await probe._wire_interface_from_registry()
    topic = _command_topic(client)

    await probe._set_operation_mode(REMOTE)

    assert _broker_unsubscribed(client, topic)
    assert _slots(client, topic) == {None}


async def test_rewires_do_not_accumulate_registry_handlers() -> None:
    client = mqtt_client()
    probe = await _started(client)
    for mode in (REMOTE, NO_OP, LOCAL, REMOTE, NO_OP):
        await probe._set_operation_mode(mode)

    await _deliver(client, _command_topic(client), {"command": "grip", "source_type": "tele"})
    assert await _eventually(lambda: probe.grips >= 1)
    await _settle()

    assert probe.grips == 1
    assert len(probe._wired_mqtt_handlers) == 1


async def test_shutdown_still_releases_the_whole_topic() -> None:
    client = mqtt_client()
    probe = await _started(client)
    probe._shutdown = asyncio.Event()  # type: ignore[attr-defined]
    probe._shutdown.set()  # type: ignore[attr-defined]

    await probe._unwire_interface_from_registry()

    topic = _command_topic(client)
    assert _slots(client, topic) == set()
    assert _broker_unsubscribed(client, topic)


class _StopAfterWiring(Exception):
    pass


async def test_run_async_teardown_releases_the_whole_topic() -> None:
    """``_shutdown`` must be set before the final unwire, or mixin slots outlive it."""
    client = mqtt_client()
    driver = _ReconnectingVideoDriver(client)
    driver._auto_register_interface = False
    driver._transition_to = MagicMock()  # type: ignore[method-assign]
    driver._connect_cloud_async = AsyncMock()  # type: ignore[method-assign]
    driver._start_driver_telemetry_session = MagicMock()  # type: ignore[method-assign]
    driver._end_driver_telemetry_session = MagicMock()  # type: ignore[method-assign]
    driver._start_edge_health = MagicMock()  # type: ignore[method-assign]
    driver._stop_edge_health = MagicMock()  # type: ignore[method-assign]
    driver._alert_manager = MagicMock()
    driver._disconnect_cloud_client = MagicMock()  # type: ignore[method-assign]
    driver.on_activate = AsyncMock(side_effect=_StopAfterWiring())  # type: ignore[method-assign]
    topic = _command_topic(client)

    with pytest.raises(_StopAfterWiring):
        await driver.run_async()

    assert _slots(client, topic) == set()
    assert _broker_unsubscribed(client, topic)
    driver._disconnect_cloud_client.assert_called_once()


class _OverridingProbe(_Probe):
    """Overrides unwire without parameters, as the UGV driver does."""

    def __init__(self, mqtt: Any) -> None:
        super().__init__(mqtt)
        self.unwires = 0

    async def _unwire_interface_from_registry(self) -> None:
        self.unwires += 1
        await super()._unwire_interface_from_registry()


async def test_an_unwire_override_without_parameters_still_rewires() -> None:
    client = mqtt_client()
    probe = _OverridingProbe(client)
    await probe._wire_interface_from_registry()

    await probe._set_operation_mode(REMOTE)

    assert probe.unwires == 1
    assert None in _slots(client, _command_topic(client))
    assert len(probe._wired_mqtt_handlers) == 1


async def test_the_command_topic_runs_at_qos_1_from_startup() -> None:
    client = mqtt_client()
    probe = await _started(client)
    topic = _command_topic(client)
    assert client._subscribe_qos[topic] == 1

    await probe._set_operation_mode(REMOTE)
    assert client._subscribe_qos[topic] == 1

    await probe._unwire_interface_from_registry()
    await probe._wire_interface_from_registry()
    assert client._subscribe_qos[topic] == 1


class _Camera(BaseCameraDriver):
    VIDEO_SYNC_REQUIRED = False


@pytest.fixture
def _camera_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(camera_source, "gstreamer_available", lambda: True)
    for name in (
        "CYBERWAVE_TWIN_JSON_FILE",
        "CYBERWAVE_DATA_BACKEND",
        "CYBERWAVE_METADATA_FRAME_FILTER_ENABLED",
        "CYBERWAVE_METADATA_VIDEO_DEVICE",
        "CYBERWAVE_METADATA_GST_SOURCE",
        "CYBERWAVE_DETECTION_OVERLAYS",
        "CYBERWAVE_SYNC_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("_camera_env")
async def test_a_base_camera_driver_keeps_video_commands_through_a_mode_round_trip() -> None:
    client = mqtt_client()
    twin = SimpleNamespace(
        uuid=TWIN,
        capabilities={"sensors": [{"id": "color_camera", "type": "rgb"}]},
        default_camera_name="color_camera",
    )
    driver = _Camera(
        twin=twin,
        client=SimpleNamespace(mqtt=client, config=SimpleNamespace(source_type="edge")),
    )
    driver.raise_alert = lambda _alert: None  # type: ignore[method-assign]
    driver.resolve_alert = lambda *_args: None  # type: ignore[method-assign]
    driver._handle_start_video_async = AsyncMock()  # type: ignore[method-assign]
    await driver.on_register_callbacks()
    await driver._wire_interface_from_registry()
    topic = _command_topic(client)

    for mode in (REMOTE, NO_OP):
        await driver._set_operation_mode(mode)
        assert {None, VIDEO} <= _slots(client, topic), mode

    await _deliver(client, topic, {"command": "start_video"})
    assert await _eventually(lambda: driver._handle_start_video_async.await_count == 1)
