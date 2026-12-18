"""SpeakerMixin: several sinks, isolation, the mixer's channels, playback state, RTP out, commands."""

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
    AudioStreamMixin,
    BaseDriver,
    BaseSpeakerDriver,
    DeviceStatus,
    SpeakerHardwareError,
    SpeakerMixin,
    SpeakerSinkConfig,
)
from cyberwave.driver.sensors import speaker as speaker_module  # noqa: E402
from cyberwave.sensor.audio_mixing import PriorityMixer  # noqa: E402
from cyberwave.sensor.rtp import RtpPacket  # noqa: E402
from cyberwave.sensor.rtp_audio import UdpAudioRtpReceiver, decode_pcm, opus_packet_samples  # noqa: E402
from tests.test_driver_microphone_mixin import TWIN_UUID, FakeBus, FakeClient, FakeTwin  # noqa: E402


class FakeDevice:
    """A HostSpeakerCapture without PortAudio: the test pulls the mix itself."""

    def __init__(self, sink: Any, fail: bool = False) -> None:
        self.sample_rate, self.channels = sink.rate_hz, sink.channels
        self.fail = fail
        self.running = False
        self.source: Any = None
        self.volume = 1.0
        self.gains: dict[int, float] = {}

    @property
    def is_running(self) -> bool:
        return self.running

    def start(self) -> None:
        if self.fail:
            raise RuntimeError("PortAudio: device unavailable")
        self.running = True

    def stop(self) -> None:
        self.running = False

    def set_source(self, source: Any) -> None:
        self.source = source

    def _get_active_source(self) -> Any:
        return self.source

    def set_volume(self, volume: float) -> None:
        self.volume = volume

    def set_channel_gain(self, index: int, gain: float) -> None:
        self.gains[index] = gain


class Robot(SpeakerMixin, BaseDriver):
    REGISTRY_ID = "acme/robot"
    SPEAKER_START_RETRY_S = 0.01
    SPEAKER_HEALTH_CHECK_S = 0.01

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.statuses: list[tuple[str, DeviceStatus]] = []
        self.devices: dict[str, FakeDevice] = {}
        self.raise_alert = MagicMock()  # type: ignore[method-assign]
        self.resolve_alert = MagicMock()  # type: ignore[method-assign]

    @classmethod
    def create(cls) -> Robot:
        return cls()

    def _build_output(self, sink: Any) -> Any:
        if sink.config.kind != "device":
            return super()._build_output(sink)
        device = FakeDevice(sink, fail=sink.config.output_device == "broken")
        self.devices[sink.name] = device
        return device

    def on_speaker_status(self, speaker: str, status: DeviceStatus, reason: str | None) -> None:
        self.statuses.append((speaker, status))

    async def on_configure(self) -> None: ...
    async def on_connect_to_device(self) -> None: ...
    async def on_register_callbacks(self) -> None: ...
    async def on_activate(self) -> None: ...
    async def on_shutdown(self) -> None: ...


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CYBERWAVE_TWIN_JSON_FILE", "CYBERWAVE_DATA_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _robot(cls: type[Robot], bus: FakeBus | None = None) -> Robot:
    return cls(twin=FakeTwin(), client=FakeClient(bus))


async def _until(condition: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def _tone(rate: int, seconds: float, freq: float = 440.0, amplitude: int = 8000) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (np.sin(2 * np.pi * freq * t) * amplitude).astype(np.int16)


def test_several_speakers_one_failing_the_others_keep_playing() -> None:
    pushed: list[np.ndarray] = []

    class Speakers(Robot):
        SPEAKERS = [
            SpeakerSinkConfig.device("broken", speaker_name="rear"),
            SpeakerSinkConfig.device(None, speaker_name="front"),
            SpeakerSinkConfig.push(pushed.append, speaker_name="sdk", rate_hz=16000),
        ]

    async def run() -> Robot:
        driver = _robot(Speakers)
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.statuses.count(("rear", DeviceStatus.RETRYING)) >= 2)
        assert driver.speakers["front"].status is DeviceStatus.STREAMING
        assert driver.speakers["sdk"].status is DeviceStatus.STREAMING
        driver.speakers["sdk"].open_channel("assistant", rate_hz=24000).write(_tone(24000, 0.2))
        await _until(lambda: len(pushed) >= 5)
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return driver

    driver = asyncio.run(run())
    components = {call.args[0].component for call in driver.raise_alert.call_args_list}
    assert components == {"speaker/rear"}
    assert pushed[0].shape == (320, 1), "20 ms at the sink's 16 kHz"
    assert all(s.status is DeviceStatus.STOPPED for s in driver.speakers.values())


def test_channels_duck_and_clear_through_the_device() -> None:
    class One(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="speaker", rate_hz=16000)

    async def run() -> tuple[list[np.ndarray], Any]:
        driver = _robot(One)
        await driver.start_speakers_async()
        sink = driver.speakers["speaker"]
        device = driver.devices["speaker"]
        assert device.source is sink.mixer and isinstance(sink.mixer, PriorityMixer)
        music = sink.open_channel("music", rate_hz=16000)
        voice = sink.open_channel("assistant", priority=10, rate_hz=16000)
        music.write(np.full(16000, 1000, np.int16))
        voice.write(np.full(320, 400, np.int16))
        chunks = [device.source.read() for _ in range(2)]
        assert voice.played_until_ts is not None
        voice.write(np.full(3200, 400, np.int16))
        assert voice.playing
        voice.clear()
        assert not voice.playing
        chunks.append(device.source.read())
        await driver.stop_speakers_async()
        return chunks, sink

    chunks, sink = asyncio.run(run())
    assert int(chunks[0][0, 0]) == 400 + 250, "music ducked under the voice"
    assert int(chunks[1][0, 0]) == 1000 and int(chunks[2][0, 0]) == 1000
    assert sink.channel_names == ["music", "assistant"]


def test_playback_state_is_published_per_speaker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CYBERWAVE_DATA_BACKEND", "zenoh")
    monkeypatch.setenv("CYBERWAVE_PUBLISH_MODE", "dual")
    bus = FakeBus()

    class One(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="speaker", rate_hz=16000)

    async def run() -> None:
        driver = _robot(One, bus)
        await driver.start_speakers_async()
        sink = driver.speakers["speaker"]
        sink.open_channel("assistant", rate_hz=16000).write(np.ones(960, np.int16))
        for _ in range(4):
            driver.devices["speaker"].source.read()
        await _until(lambda: any(p[1]["playing"] is False and len(bus.published) > 1 for p in bus.published))
        await driver.stop_speakers_async()

    asyncio.run(run())
    states = [payload for channel, payload, _ in bus.published if channel == "playback/speaker"]
    playing = [s for s in states if s["playing"]]
    assert playing and playing[0]["channel"] == "assistant" and playing[0]["played_until_ts"] > 0
    assert states[-1]["playing"] is False
    assert {"playing", "channel", "played_until_ts", "speaker"} <= set(states[-1])


@pytest.mark.parametrize("codec", ["opus", "pcmu"])
def test_to_url_sends_rtp_that_parses(codec: str) -> None:
    got: list[Any] = []
    receiver = UdpAudioRtpReceiver("127.0.0.1", 0, codec=codec, on_payload=got.append, reorder_window=0)
    receiver.start()
    host, port = receiver.address

    class Door(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.to_url(f"rtp://{host}:{port}", speaker_name="door", codec=codec)

    async def run() -> None:
        driver = _robot(Door)
        await driver.start_speakers_async()
        sink = driver.speakers["door"]
        sink.open_channel("assistant", rate_hz=16000).write(_tone(16000, 0.3, freq=500))
        await _until(lambda: len(got) >= 8)
        await driver.stop_speakers_async()

    try:
        asyncio.run(run())
    finally:
        receiver.stop()
    assert receiver.error is None
    if codec == "opus":
        assert {p.payload_type for p in got} == {111}
        assert all(opus_packet_samples(p.payload) == 960 for p in got)
    else:
        assert {p.payload_type for p in got} == {0}
        audio = np.frombuffer(b"".join(decode_pcm("pcmu", p.payload) for p in got), np.int16)
        assert np.abs(audio).max() > 2000
    assert [b.sequence - a.sequence for a, b in zip(got, got[1:])] == [1] * (len(got) - 1)
    assert got[0].marker


def test_commands_volume_play_and_stop(tmp_path: Path) -> None:
    sounds = tmp_path / "sounds"
    sounds.mkdir()
    clip = sounds / "chime.wav"
    with wave.open(str(clip), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(_tone(16000, 1.0).tobytes())

    class One(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="speaker", rate_hz=16000)
        SPEAKER_SOUND_ROOTS = (str(sounds),)

    async def run() -> tuple[Robot, list[Any]]:
        driver = _robot(One)
        topic = f"cyberwave/twin/{TWIN_UUID}/command"
        dispatch = MagicMock()
        driver._cw.mqtt.subscribe(topic, dispatch)
        await driver.start_speakers_async()
        await driver.register_speaker_commands_async()
        handlers = driver._cw.mqtt.handlers(topic)
        handler = handlers["speaker_commands"]
        handler({"command": "set_volume", "data": {"volume": 1.5}})
        handler({"command": "play_audio", "data": {"resource": "chime.wav", "channel": "files"}})
        handler({"command": "play_audio", "data": {"resource": "../../etc/passwd"}})
        sink = driver.speakers["speaker"]
        await _until(lambda: sink.channel("files") is not None and sink.channel("files").playing)
        await _until(lambda: driver.devices["speaker"].source.read() is not None)
        handler({"command": "stop_audio_playback", "data": {"channel": "files"}})
        await _until(lambda: not sink.channel("files").playing)
        statuses = [p for t, p in driver._cw.mqtt.published if t.endswith("/status")]
        await driver.stop_speakers_async()
        return driver, [handlers, statuses]

    driver, (handlers, statuses) = asyncio.run(run())
    assert set(handlers) == {None, "speaker_commands"}
    device = driver.devices["speaker"]
    assert device.volume == 1.0 and device.gains == {0: 1.5}
    assert [(s["type"], s["status"]) for s in statuses] == [
        ("set_volume", "ok"),
        ("play_audio", "ok"),
        ("play_audio", "error"),
        ("stop_audio_playback", "ok"),
    ]


def test_cues_play_on_the_cues_channel_once(tmp_path: Path) -> None:
    clip = tmp_path / "ding.wav"
    with wave.open(str(clip), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(_tone(16000, 0.2).tobytes())

    class One(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="speaker", rate_hz=16000)
        SPEAKER_CUES = {("commands/recording_signaling", "start_recording"): str(clip)}

    async def run() -> list[bool]:
        driver = _robot(One)
        await driver.start_speakers_async()
        payload = {"command": "start_recording"}
        played = [
            driver.handle_speaker_cue("commands/recording_signaling", payload),
            driver.handle_speaker_cue("commands/recording_signaling", payload),
            driver.handle_speaker_cue("commands/recording_signaling", {"command": "other"}),
        ]
        cues = driver.speakers["speaker"].channel("cues")
        assert cues is not None and cues.priority == One.SPEAKER_CUE_PRIORITY
        await driver.stop_speakers_async()
        return played

    assert asyncio.run(run()) == [True, False, False]


def test_a_speaker_driver_whose_only_device_cannot_open_raises_hardware_error() -> None:
    class Speaker(BaseSpeakerDriver):
        SPEAKER_SINK = SpeakerSinkConfig.device("broken")

        def _build_output(self, sink: Any) -> Any:
            return FakeDevice(sink, fail=True)

    async def run() -> None:
        driver = Speaker(twin=FakeTwin(), client=FakeClient())
        driver.raise_alert = MagicMock()  # type: ignore[method-assign]
        await driver.on_configure()
        await driver.on_activate()

    with pytest.raises(SpeakerHardwareError):
        asyncio.run(run())


def test_speaker_module_docstring_says_there_is_no_passthrough() -> None:
    assert "no passthrough" in (speaker_module.SpeakerMixin.__doc__ or "").lower()
    assert "no passthrough" in (speaker_module.SpeakerSink.__doc__ or "").lower()


def test_a_speaker_that_failed_at_activation_is_retried_by_monitoring() -> None:
    attempts: list[int] = []

    class Flaky(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="speaker")

        def _build_output(self, sink: Any) -> Any:
            attempts.append(1)
            device = FakeDevice(sink, fail=len(attempts) < 3)
            self.devices[sink.name] = device
            return device

    async def run() -> Robot:
        driver = _robot(Flaky)
        with pytest.raises(SpeakerHardwareError):
            await driver.start_speakers_async()
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.speakers["speaker"].status is DeviceStatus.STREAMING)
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return driver

    asyncio.run(run())
    assert len(attempts) == 3


def test_a_docked_microphones_opus_is_decoded_once_into_a_channel() -> None:
    from cyberwave.sensor.audio_passthrough import OpusChunkEncoder
    from cyberwave.sensor.opus_frames import pack_opus_frame

    other = "00000000-0000-0000-0000-0000000000b3"
    bus = FakeBus()

    class One(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="speaker", rate_hz=16000)

    async def run() -> Any:
        driver = _robot(One)
        await driver.start_speakers_async()
        sink = driver.speakers["speaker"]
        channel = sink.add_zenoh_source(bus, twin_uuid=other, sensor="mic_array")
        callback, kwargs = bus.subscriptions["audio_opus/mic_array"]
        packets = OpusChunkEncoder().encode(_tone(48000, 0.2))
        for i, packet in enumerate(packets):
            callback(pack_opus_frame(packet, 960 * i, 960))
        playing = channel.playing
        chunk = driver.devices["speaker"].source.read()
        await driver.stop_speakers_async()
        return playing, chunk, kwargs, channel

    playing, chunk, kwargs, channel = asyncio.run(run())
    assert kwargs["twin_uuid"] == other and channel.name == f"zenoh/{other}"
    assert playing and chunk is not None and chunk.shape == (320, 1)


def test_play_sound_is_a_one_liner_with_no_stream_involved(tmp_path: Path) -> None:
    clip = tmp_path / "alert.wav"
    with wave.open(str(clip), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(_tone(16000, 0.3).tobytes())

    class One(Robot):
        SPEAKER_SINK = SpeakerSinkConfig.device(None, speaker_name="speaker", rate_hz=16000)

    async def run() -> tuple[bool, bool, Any, Any]:
        driver = _robot(One)
        before = driver.play_sound(str(clip))  # not configured yet: nothing to play on
        await driver.start_speakers_async()
        played = driver.play_sound(str(clip), priority=20)
        sink = driver.speakers["speaker"]
        await _until(lambda: driver.devices["speaker"].source.read() is not None)
        files = sink.channel("files")
        await driver.stop_speakers_async()
        return before, played, files, sink

    before, played, files, sink = asyncio.run(run())
    assert before is False and played is True
    assert files is not None and files.priority == 20
    assert not hasattr(sink, "streamer"), "a speaker is the device, not a WebRTC stream"
    assert not issubclass(SpeakerMixin, AudioStreamMixin)
