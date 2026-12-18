"""Device mixins together: several microphones, several speakers, both, and both with cameras.

One driver, one twin: each device keeps its own status, alert, Zenoh channel
and command slot, a failing device leaves the others running, and the
mixins share one data bus and one MQTT command topic without stepping on each
other or on the driver's own dispatch.
"""

from __future__ import annotations

import asyncio
import time
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("aiortc")

from cyberwave.driver import (  # noqa: E402
    BaseDriver,
    CameraSourceConfig,
    CameraStreamMixin,
    DeviceStatus,
    MicrophoneHardwareError,
    MicrophoneMixin,
    MicrophoneSourceConfig,
    SpeakerMixin,
    SpeakerSinkConfig,
)
from cyberwave.driver.status import DriverLifecycleState  # noqa: E402
from cyberwave.driver.sensors import microphone as mic_module  # noqa: E402
from tests.test_driver_camera_mixin import FakeStreamer, _env  # noqa: E402,F401  (_env: autouse)
from tests.test_driver_microphone_mixin import (  # noqa: E402
    TWIN_UUID,
    FakeMqtt,
    FakeUplink,
    PresenceBus,
    _opus_packets,
)
from tests.test_driver_speaker_mixin import FakeDevice  # noqa: E402

TOPIC = f"cyberwave/twin/{TWIN_UUID}/command"


class Bus(PresenceBus):
    def __init__(self) -> None:
        super().__init__(present=True)
        self.closed = 0
        self.key_prefix = "cw"
        self.backend = self._backend = self  # what the camera's publisher reads

    def publish_raw(self, channel: str, payload: bytes) -> None:
        self.published.append((channel, payload, None))

    def close(self) -> None:
        self.closed += 1


class Client:
    """Serves cameras (``_build_video_streamer``) and the shared data bus."""

    def __init__(self, bus: Bus) -> None:
        self.mqtt = FakeMqtt()
        self.bus = bus
        self.buses_opened = 0
        self.streams: list[dict[str, Any]] = []

    def data_bus_for(self, _twin: str) -> Bus:
        self.buses_opened += 1
        return self.bus

    def _build_video_streamer(self, **kwargs: Any) -> FakeStreamer:
        self.streams.append(kwargs)
        return FakeStreamer(fail=kwargs["camera_id"] == "broken")


class Twin:
    uuid = TWIN_UUID
    capabilities: dict[str, Any] = {}
    default_camera_name = "front_camera"


class Robot(SpeakerMixin, MicrophoneMixin, CameraStreamMixin, BaseDriver):
    """A robot with every kind of device: the order of the mixins does not matter."""

    REGISTRY_ID = "acme/robot"
    CAMERA_START_RETRY_S = MICROPHONE_START_RETRY_S = SPEAKER_START_RETRY_S = 0.01
    MICROPHONE_HEALTH_CHECK_S = SPEAKER_HEALTH_CHECK_S = 0.01
    CAMERAS = [
        CameraSourceConfig(camera_id="/dev/video0", camera_name="front_camera"),
        CameraSourceConfig(camera_id="/dev/video2", camera_name="wrist_camera"),
    ]
    MICROPHONES = [
        MicrophoneSourceConfig.push(mic_name="head_mic", codec="opus"),
        MicrophoneSourceConfig.push(mic_name="sdk_mic", codec="pcm", rate_hz=16000),
        MicrophoneSourceConfig.device("hw:CARD=Broken", mic_name="broken_mic"),
    ]
    SPEAKERS = [
        SpeakerSinkConfig.device(None, speaker_name="head_speaker", rate_hz=16000),
        SpeakerSinkConfig.device(None, speaker_name="base_speaker", rate_hz=16000),
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.statuses: list[tuple[str, DeviceStatus]] = []
        self.devices: dict[str, FakeDevice] = {}
        self.raise_alert = MagicMock()  # type: ignore[method-assign]
        self.resolve_alert = MagicMock()  # type: ignore[method-assign]

    @classmethod
    def create(cls) -> Robot:
        return cls()

    def _build_uplink(self, stream: Any) -> FakeUplink:
        return FakeUplink(stream)

    def _build_output(self, sink: Any) -> FakeDevice:
        device = FakeDevice(sink)
        self.devices[sink.name] = device
        return device

    def on_camera_status(self, camera: str, status: DeviceStatus, reason: str | None) -> None:
        self.statuses.append((camera, status))

    def on_microphone_status(self, mic: str, status: DeviceStatus, reason: str | None) -> None:
        self.statuses.append((mic, status))

    def on_speaker_status(self, speaker: str, status: DeviceStatus, reason: str | None) -> None:
        self.statuses.append((speaker, status))

    async def on_configure(self) -> None: ...
    async def on_connect_to_device(self) -> None: ...
    async def on_register_callbacks(self) -> None: ...
    async def on_activate(self) -> None: ...
    async def on_shutdown(self) -> None: ...


@pytest.fixture(autouse=True)
def _broken_mic(monkeypatch: pytest.MonkeyPatch, _env: None) -> None:  # noqa: F811  (after the camera env reset)
    class Busy(mic_module._DeviceInput):
        def open(self) -> None:
            raise MicrophoneHardwareError("device busy")

    monkeypatch.setattr(mic_module, "_DeviceInput", Busy)
    monkeypatch.setenv("CYBERWAVE_DATA_BACKEND", "zenoh")
    monkeypatch.setenv("CYBERWAVE_PUBLISH_MODE", "dual")


async def _until(condition: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def _tone_file(tmp_path: Path) -> str:
    path = tmp_path / "alert.wav"
    t = np.arange(4800) / 16000
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes((np.sin(2 * np.pi * 880 * t) * 6000).astype(np.int16).tobytes())
    return str(path)


def test_cameras_microphones_and_speakers_in_one_driver(tmp_path: Path) -> None:
    bus = Bus()
    clip = _tone_file(tmp_path)

    async def run() -> tuple[Robot, dict[Any, Any], list[str]]:
        driver = Robot(twin=Twin(), client=Client(bus))
        dispatch = MagicMock()
        driver._cw.mqtt.subscribe(TOPIC, dispatch)  # the driver's own command dispatch
        task = asyncio.create_task(driver.on_start_monitoring())
        streaming = {"front_camera", "wrist_camera", "head_mic", "sdk_mic", "head_speaker", "base_speaker"}
        await _until(lambda: streaming <= {name for name, status in driver.statuses if status is DeviceStatus.STREAMING})
        await _until(lambda: driver.statuses.count(("broken_mic", DeviceStatus.RETRYING)) >= 2)
        handlers = driver._cw.mqtt.handlers(TOPIC)
        driver._transition_to(DriverLifecycleState.ACTIVE)

        # Audio in: Opus forwarded, PCM encoded, both on the bus.
        for packet in _opus_packets(5):
            driver.push_opus(packet, mic="head_mic")
        driver.push_audio(np.zeros(1600, np.int16), mic="sdk_mic")
        # Audio out: a sound on one speaker, a voice on the other.
        assert driver.play_sound(clip, speaker="head_speaker", priority=20)
        voice = driver.speakers["base_speaker"].open_channel("assistant", priority=10, rate_hz=16000)
        voice.write(np.full(1600, 500, np.int16))
        for device in driver.devices.values():
            device.source.read()

        # Commands go to their own device kind, in their own slot.
        handlers["video_commands"]({"command": "stop_video", "source_type": "tele"})
        handlers["microphone_commands"]({"command": "mute", "source_type": "tele", "data": {"sensor": "head_mic"}})
        handlers["speaker_commands"]({"command": "set_volume", "source_type": "tele", "data": {"volume": 0.5}})
        await _until(lambda: driver.microphones["head_mic"].muted)
        assert driver.microphones["sdk_mic"].muted is False
        assert driver.microphones["head_mic"].streamer is not None, "stop_video leaves audio alone"
        handlers["audio_commands"]({"command": "stop_audio", "source_type": "tele", "data": {"sensor": "sdk_mic"}})
        await _until(lambda: driver.microphones["sdk_mic"].streamer is None)
        assert driver.microphones["head_mic"].streamer is not None
        assert all(camera.streamer is not None for camera in driver.cameras.values()), "stop_audio leaves video alone"
        await _until(lambda: any(c.endswith("/status") and "set_volume" in c for c, _ in driver._cw.mqtt.published))
        lifecycle = driver._lifecycle_state

        await _until(lambda: {"audio_opus/head_mic", "audio_opus/sdk_mic", "playback/head_speaker", "playback/base_speaker"}
                     <= {c for c, *_ in bus.published})
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=10)
        channels = sorted({c for c, *_ in bus.published})
        return driver, {**handlers, "lifecycle": lifecycle}, channels

    driver, handlers, channels = asyncio.run(run())
    lifecycle = handlers.pop("lifecycle")
    # One slot per command family, next to the driver's own dispatch.
    assert set(handlers) == {None, "video_commands", "audio_commands", "microphone_commands", "speaker_commands"}
    assert isinstance(handlers[None], MagicMock)
    # Robot drivers keep their lifecycle: device commands never move it.
    assert lifecycle is DriverLifecycleState.ACTIVE
    # Each device has its own channels on one shared bus.
    assert {"audio/head_mic", "audio_opus/head_mic", "audio/sdk_mic", "audio_opus/sdk_mic",
            "playback/head_speaker", "playback/base_speaker"} <= set(channels)
    # Audio opens one bus for both kinds; the camera mixin opens its own on the same session.
    assert driver._cw.buses_opened == 2
    assert bus.closed == 1, "only the camera mixin closes the shared session, once, at shutdown"
    # Only the broken microphone raised an alert, with its own component.
    assert {call.args[0].component for call in driver.raise_alert.call_args_list} == {"microphone/broken_mic"}
    # Everything stopped cleanly.
    assert all(s.status is DeviceStatus.STOPPED for s in driver.cameras.values())
    assert all(s.status is DeviceStatus.STOPPED for s in driver.speakers.values())
    assert driver.microphones["head_mic"].status is DeviceStatus.STOPPED
    assert driver.devices["head_speaker"].volume == 0.5 and driver.devices["base_speaker"].volume == 0.5


def test_microphones_and_speakers_without_cameras(tmp_path: Path) -> None:
    bus = Bus()

    class Intercom(SpeakerMixin, MicrophoneMixin, BaseDriver):
        REGISTRY_ID = "acme/intercom"
        MICROPHONE_START_RETRY_S = SPEAKER_START_RETRY_S = 0.01
        MICROPHONE_HEALTH_CHECK_S = SPEAKER_HEALTH_CHECK_S = 0.01
        MICROPHONES = [
            MicrophoneSourceConfig.push(mic_name="door_mic", codec="opus"),
            MicrophoneSourceConfig.push(mic_name="room_mic", codec="pcm", rate_hz=16000),
        ]
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="door_speaker", rate_hz=16000)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.raise_alert = MagicMock()  # type: ignore[method-assign]
            self.resolve_alert = MagicMock()  # type: ignore[method-assign]

        @classmethod
        def create(cls) -> Intercom:
            return cls()

        def _build_uplink(self, stream: Any) -> FakeUplink:
            return FakeUplink(stream)

        def _build_output(self, sink: Any) -> FakeDevice:
            self.device = FakeDevice(sink)
            return self.device

        async def on_configure(self) -> None: ...
        async def on_connect_to_device(self) -> None: ...
        async def on_register_callbacks(self) -> None: ...
        async def on_activate(self) -> None: ...
        async def on_shutdown(self) -> None: ...

    async def run() -> tuple[Intercom, np.ndarray]:
        driver = Intercom(twin=Twin(), client=Client(bus))
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.speakers and driver.speakers["door_speaker"].status is DeviceStatus.STREAMING
                     and all(m.status is DeviceStatus.STREAMING for m in driver.microphones.values()))
        # A microphone heard on the speaker, in the same driver: a tap into a channel.
        door = driver.speakers["door_speaker"].open_channel("door", rate_hz=16000)
        driver.microphones["room_mic"].subscribe(door.write, rate_hz=16000)
        driver.push_audio(np.full(1600, 700, np.int16), mic="room_mic")
        chunk = driver.device.source.read()
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=10)
        return driver, chunk

    driver, chunk = asyncio.run(run())
    assert chunk is not None and int(chunk[0, 0]) == 700
    assert driver._cw.buses_opened == 1, "microphones and speakers share one bus"
    assert bus.closed == 0, "the audio mixins never close the shared session"
