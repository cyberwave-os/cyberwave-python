"""MicrophoneMixin: forwarding without re-encoding, decoded paths, taps, isolation, mute, commands.

The forwarding tests drive aiortc's real ``RTCRtpSender._next_encoded_frame``
with the real ``OpusEncoder``, so "forwarded" means what it says: the packet
reaches ``OpusEncoder.pack()`` unchanged and ``encode()`` is never called.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
import subprocess
import sys
import time
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("aiortc")

from aiortc.codecs.opus import OpusEncoder  # noqa: E402
from aiortc.rtcrtpparameters import RTCRtpCodecParameters  # noqa: E402
from aiortc.rtcrtpsender import RTCRtpSender  # noqa: E402
from av import AudioFrame, Packet  # noqa: E402

from cyberwave.driver import (  # noqa: E402
    BaseDriver,
    BaseMicrophoneDriver,
    DeviceStatus,
    MicrophoneHardwareError,
    MicrophoneMixin,
    MicrophoneSourceConfig,
)
from cyberwave.driver.sensors import microphone as mic_module  # noqa: E402
from cyberwave.driver.sensors.device import HARDWARE_CONNECTION_EXIT_CODE  # noqa: E402
from cyberwave.sensor.audio_passthrough import OpusChunkEncoder, OpusPacketDecoder, OpusPassthroughTrack  # noqa: E402
from cyberwave.sensor.opus_frames import unpack_opus_frame  # noqa: E402
from cyberwave.sensor.rtp import RtpPacket, UdpRtpSender  # noqa: E402
from cyberwave.sensor.rtp_audio import AudioRtpPacketizer, encode_pcmu, opus_packet_samples  # noqa: E402

TWIN_UUID = "00000000-0000-0000-0000-0000000000a1"
OPUS_CODEC = RTCRtpCodecParameters(mimeType="audio/opus", clockRate=48000, channels=2, payloadType=111)


# ── Fakes ────────────────────────────────────────────────────────────────────


class FakeMqtt:
    topic_prefix = ""

    def __init__(self) -> None:
        self.published: list[tuple[str, Any]] = []
        self.subscriptions: list[tuple[str, Any, Any]] = []

    def publish(self, topic: str, payload: Any, **_kw: Any) -> None:
        self.published.append((topic, payload))

    def subscribe(self, topic: str, handler: Any, *, subscriber_key: Any = None) -> None:
        self.subscriptions.append((topic, subscriber_key, handler))

    def handlers(self, topic: str) -> dict[Any, Any]:
        """The handler in each slot, as an MQTT client keeps them (one per key)."""
        return {key: handler for t, key, handler in self.subscriptions if t == topic}


class FakeBus:
    def __init__(self) -> None:
        self.published: list[tuple[str, Any, Any]] = []
        self.subscriptions: dict[str, Any] = {}

    def publish(self, channel: str, payload: Any, metadata: Any = None) -> None:
        self.published.append((channel, payload, metadata))

    def subscribe(self, channel: str, callback: Any, **kw: Any) -> Any:
        self.subscriptions[channel] = (callback, kw)
        return MagicMock()

    def close(self) -> None:
        pass


class FakeClient:
    def __init__(self, bus: FakeBus | None = None) -> None:
        self.mqtt = FakeMqtt()
        self.bus = bus

    def data_bus_for(self, _twin: str) -> FakeBus:
        assert self.bus is not None
        return self.bus


class FakeTwin:
    uuid = TWIN_UUID
    capabilities: dict[str, Any] = {}


class FakeUplink:
    """Stands in for the WebRTC streamer; builds the real track the real one would."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.track = stream._make_track()
        self.pc = object()
        self.recording_commands: list[str] = []
        self._run_task: Any = None
        self._run_stop_event: Any = None

    async def run_with_auto_reconnect(self, stop_event: asyncio.Event, subscribe_to_commands: bool) -> None:
        assert subscribe_to_commands is False
        await stop_event.wait()

    async def stop(self) -> None:
        self._run_stop_event.set()
        await self._run_task

    def _publish_webrtc_recording_command(self, command: str) -> None:
        self.recording_commands.append(command)


class Robot(MicrophoneMixin, BaseDriver):
    REGISTRY_ID = "acme/robot"
    MICROPHONE_START_RETRY_S = 0.01
    MICROPHONE_HEALTH_CHECK_S = 0.01

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.statuses: list[tuple[str, DeviceStatus]] = []
        self.raise_alert = MagicMock()  # type: ignore[method-assign]
        self.resolve_alert = MagicMock()  # type: ignore[method-assign]

    @classmethod
    def create(cls) -> Robot:
        return cls()

    def _build_uplink(self, stream: Any) -> FakeUplink:
        return FakeUplink(stream)

    def on_microphone_status(self, mic: str, status: DeviceStatus, reason: str | None) -> None:
        self.statuses.append((mic, status))

    async def on_configure(self) -> None: ...
    async def on_connect_to_device(self) -> None: ...
    async def on_register_callbacks(self) -> None: ...
    async def on_activate(self) -> None: ...
    async def on_shutdown(self) -> None: ...


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CYBERWAVE_TWIN_JSON_FILE", "CYBERWAVE_DATA_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _robot(cls: type[Robot] = Robot, bus: FakeBus | None = None) -> Robot:
    return cls(twin=FakeTwin(), client=FakeClient(bus))


def _opus_packets(count: int, freq: float = 440.0) -> list[bytes]:
    t = np.arange(960 * count) / 48000
    pcm = (np.sin(2 * np.pi * freq * t) * 8000).astype(np.int16)
    return OpusChunkEncoder(channels=1).encode(pcm)


async def _until(condition: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


async def _pull(track: Any, codec: RTCRtpCodecParameters = OPUS_CODEC) -> list[Any]:
    """Run frames through aiortc's real sender, as it does before packetizing."""
    sender = RTCRtpSender(track, MagicMock(state="new"))
    frames = []
    while True:
        try:
            frame = await asyncio.wait_for(sender._next_encoded_frame(codec), timeout=0.5)
        except asyncio.TimeoutError:
            return frames
        if frame is not None:
            frames.append(frame)


def _rtp_opus_driver(**kwargs: Any) -> Robot:
    class Intercom(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.from_url("rtp://127.0.0.1:0", mic_name="intercom", **kwargs)

    return _robot(Intercom)


# ── Forwarding ───────────────────────────────────────────────────────────────


def test_rtp_opus_is_forwarded_byte_for_byte_with_rtp_timing() -> None:
    packets = _opus_packets(6)

    async def run() -> tuple[list[Any], list[int]]:
        driver = _rtp_opus_driver(reorder_window=1)
        await driver.start_microphones_async()
        stream = driver.microphones["intercom"]
        assert stream.forwarded and isinstance(stream.streamer.track, OpusPassthroughTrack)
        packetizer = AudioRtpPacketizer(111, initial_timestamp=0xFFFFFF00)
        datagrams = [packetizer.packetize(p, 960) for p in packets]
        del datagrams[3]  # a lost packet: a gap, not a stall
        # Deliver through the real socket.
        host, port = stream._input.receiver.address
        sender = UdpRtpSender(host, port)
        for datagram in datagrams:
            sender.send(datagram)
        sender.close()
        await _until(lambda: stream.opus_packets >= 4)
        with patch.object(OpusEncoder, "encode", side_effect=AssertionError("re-encoded")) as encode, patch.object(
            OpusEncoder, "pack", autospec=True, side_effect=OpusEncoder.pack
        ) as pack:
            frames = await _pull(stream.streamer.track)
        assert encode.call_count == 0
        assert pack.call_count == len(frames)
        await driver.stop_microphones_async()
        return frames, [f.timestamp for f in frames]

    frames, timestamps = asyncio.run(run())
    expected = [p for i, p in enumerate(packets) if i != 3]
    assert [f.payloads for f in frames] == [[p] for p in expected[: len(frames)]]
    assert len(frames) >= 4
    # pts follows the RTP timestamp (wrapped past 2^32), gap included.
    assert timestamps[:5] == [0, 960, 1920, 3840, 4800][: min(5, len(timestamps))]


def test_push_opus_is_forwarded_and_push_audio_is_encoded() -> None:
    class Pushed(Robot):
        MICROPHONES = [
            MicrophoneSourceConfig.push(mic_name="sdk_opus", codec="opus"),
            MicrophoneSourceConfig.push(mic_name="sdk_pcm", codec="pcm", rate_hz=16000),
        ]

    packets = _opus_packets(3)

    async def run() -> tuple[list[Any], list[Any], Any]:
        driver = _robot(Pushed)
        await driver.start_microphones_async()
        for i, packet in enumerate(packets):
            assert driver.push_opus(packet, mic="sdk_opus", capture_time=1000.0 + 0.02 * i)
        # A one-second pause in the source becomes a timestamp gap.
        driver.push_opus(packets[0], mic="sdk_opus", capture_time=1001.04)
        t = np.arange(16000) / 16000
        assert driver.push_audio((np.sin(2 * np.pi * 500 * t) * 6000).astype(np.int16), mic="sdk_pcm")
        opus_track = driver.microphones["sdk_opus"].streamer.track
        pcm_track = driver.microphones["sdk_pcm"].streamer.track
        with patch.object(OpusEncoder, "encode", side_effect=AssertionError("encoded by aiortc")):
            forwarded = await _pull(opus_track)
            encoded = await _pull(pcm_track)
        pcm = driver.microphones["sdk_pcm"]
        await driver.stop_microphones_async()
        return forwarded, encoded, pcm

    forwarded, encoded, pcm = asyncio.run(run())
    assert [f.payloads[0] for f in forwarded] == packets + [packets[0]]
    assert [f.timestamp for f in forwarded] == [0, 960, 1920, 49920]
    # One second of PCM, encoded once by the mixin into 50 Opus packets; aiortc only packs them.
    assert pcm.encoded_packets == len(encoded) >= 49  # the resampler holds back a few ms
    assert all(opus_packet_samples(f.payloads[0]) == 960 for f in encoded)
    assert [f.timestamp for f in encoded[:3]] == [0, 960, 1920]


def test_rtp_pcmu_is_decoded_then_encoded_not_forwarded() -> None:
    class Phone(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.from_url("rtp://127.0.0.1:0", mic_name="phone", codec="pcmu")

    async def run() -> tuple[Any, Any]:
        driver = _robot(Phone)
        await driver.start_microphones_async()
        stream = driver.microphones["phone"]
        assert not stream.forwarded
        t = np.arange(160 * 20) / 8000
        tone = (np.sin(2 * np.pi * 1000 * t) * 8000).astype(np.int16)
        packetizer = AudioRtpPacketizer(0)
        for i in range(20):
            datagram = packetizer.packetize(encode_pcmu(tone[i * 160 : (i + 1) * 160].tobytes()), 160)
            stream._input.receiver.handle_datagram(datagram, "127.0.0.1")
        with patch.object(OpusEncoder, "encode", side_effect=AssertionError("encoded by aiortc")):
            frames = await _pull(stream.streamer.track)
        await driver.stop_microphones_async()
        return stream, frames

    stream, frames = asyncio.run(run())
    assert stream.pcm_chunks == 20 and stream.opus_packets == 0
    # G.711 is decoded and encoded to Opus once, by the mixin; never forwarded as G.711.
    assert stream.encoded_packets == len(frames) >= 19
    decoder = OpusPacketDecoder()
    audio = np.concatenate([decoder.decode(f.payloads[0]) for f in frames])
    assert np.abs(audio).max() > 4000, "the tone survived, not silence"


def test_rtp_l16_is_decoded() -> None:
    class Line(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.from_url(
            "rtp://127.0.0.1:0", mic_name="line", codec="l16", rate_hz=16000
        )

    async def run() -> Any:
        driver = _robot(Line)
        await driver.start_microphones_async()
        stream = driver.microphones["line"]
        got: list[np.ndarray] = []
        stream.subscribe(got.append, rate_hz=16000)
        payload = np.full(320, 1234, dtype=">i2").tobytes()
        stream._input.receiver.handle_datagram(
            RtpPacket(payload_type=96, sequence=1, timestamp=0, ssrc=1, payload=payload).serialize(), "127.0.0.1"
        )
        await driver.stop_microphones_async()
        return got

    got = asyncio.run(run())
    assert got and got[0].shape == (320, 1) and int(got[0][0, 0]) == 1234


# ── Decoded branch and taps ──────────────────────────────────────────────────


def test_the_decoded_branch_follows_the_taps() -> None:
    packets = _opus_packets(25, freq=1000.0)

    async def run() -> tuple[list[np.ndarray], list[np.ndarray], list[bool]]:
        driver = _rtp_opus_driver(reorder_window=0)
        await driver.start_microphones_async()
        stream = driver.microphones["intercom"]
        receiver = stream._input.receiver
        packetizer = AudioRtpPacketizer(111)
        states = [stream.decoding]
        speech: list[np.ndarray] = []
        stereo: list[np.ndarray] = []
        first = stream.subscribe(speech.append, rate_hz=16000, channels=1)
        second = stream.subscribe(stereo.append, rate_hz=24000, channels=2)
        states.append(stream.decoding)
        for packet in packets:
            receiver.handle_datagram(packetizer.packetize(packet, 960), "127.0.0.1")
        first.close()
        states.append(stream.decoding)
        second.close()
        states.append(stream.decoding)
        receiver.handle_datagram(packetizer.packetize(packets[0], 960), "127.0.0.1")
        await driver.stop_microphones_async()
        return speech, stereo, states

    speech, stereo, states = asyncio.run(run())
    assert states == [False, True, True, False]
    audio = np.concatenate(speech)[:, 0].astype(np.float64)
    assert np.concatenate(stereo).shape[1] == 2
    # 25 packets of 20 ms at 16 kHz, give or take the resampler's delay.
    assert abs(audio.shape[0] - 25 * 320) <= 320
    spectrum = np.abs(np.fft.rfft(audio[2000:]))
    peak = np.argmax(spectrum) * 16000 / (audio.shape[0] - 2000)
    assert abs(peak - 1000) < 30, peak
    assert all(not chunk.flags.writeable for chunk in speech)


def test_pcm_taps_share_one_resample_per_format() -> None:
    class Pushed(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.push(mic_name="m", codec="pcm", rate_hz=48000)

    async def run() -> tuple[list[np.ndarray], list[np.ndarray]]:
        driver = _robot(Pushed)
        await driver.start_microphones_async()
        stream = driver.microphones["m"]
        a: list[np.ndarray] = []
        b: list[np.ndarray] = []
        stream.subscribe(a.append, rate_hz=16000)
        stream.subscribe(b.append, rate_hz=16000)
        driver.push_audio(np.zeros(4800, dtype=np.int16))
        assert len(stream._hub._resamplers) == 1
        await driver.stop_microphones_async()
        return a, b

    a, b = asyncio.run(run())
    assert a and a[0] is b[0], "the same converted array for every tap of a format"


def test_zenoh_publishes_pcm_on_the_generic_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CYBERWAVE_DATA_BACKEND", "zenoh")
    monkeypatch.setenv("CYBERWAVE_PUBLISH_MODE", "dual")
    bus = FakeBus()

    class Pushed(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.push(mic_name="Mic Array", codec="opus")

    async def run() -> Robot:
        driver = _robot(Pushed, bus)
        await driver.start_microphones_async()
        assert driver.microphones["Mic Array"].decoding, "the Zenoh channel needs PCM"
        for packet in _opus_packets(5):
            driver.push_opus(packet)
        await _until(lambda: len(bus.published) >= 3)
        await driver.stop_microphones_async()
        return driver

    asyncio.run(run())
    pcm = [(payload, metadata) for channel, payload, metadata in bus.published if channel == "audio/mic_array"]
    payload, metadata = pcm[0]
    assert payload.dtype == np.int16
    assert metadata == {"sample_rate_hz": 48000, "channels": 1, "encoding": "pcm_s16le", "layout": "mono"}


class PresenceBus(FakeBus):
    """A bus that reports subscribers, like the Zenoh backend."""

    def __init__(self, present: bool | None) -> None:
        super().__init__()
        self.present = present
        self.listeners: dict[str, Any] = {}

    def has_subscribers(self, channel: str, **_kw: Any) -> bool | None:
        return self.present

    def on_subscribers_changed(self, channel: str, callback: Any, **_kw: Any) -> Any:
        self.listeners[channel] = callback
        return MagicMock()

    def flip(self, channel: str, present: bool) -> None:
        self.present = present
        self.listeners[channel](present)  # as the transport thread would


def _opus_mic_with_bus(monkeypatch: pytest.MonkeyPatch, bus: FakeBus) -> type[Robot]:
    monkeypatch.setenv("CYBERWAVE_DATA_BACKEND", "zenoh")
    monkeypatch.setenv("CYBERWAVE_PUBLISH_MODE", "dual")

    class Pushed(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.push(mic_name="intercom", codec="opus")

    return Pushed


def test_forwarded_audio_is_decoded_for_zenoh_only_while_someone_subscribes(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = PresenceBus(present=False)
    packets = _opus_packets(20)

    async def run() -> list[tuple[bool, int, int]]:
        driver = _robot(_opus_mic_with_bus(monkeypatch, bus), bus)
        await driver.start_microphones_async()
        stream = driver.microphones["intercom"]
        seen = []

        def push(batch: list[bytes]) -> None:
            for packet in batch:
                driver.push_opus(packet)

        push(packets[:5])  # nobody listens: forwarded, not decoded
        await asyncio.sleep(0.05)
        seen.append((stream.decoding, stream.decoded_packets, len(bus.published)))
        bus.flip("audio/intercom", True)
        push(packets[5:10])
        await _until(lambda: len(bus.published) >= 4)
        seen.append((stream.decoding, stream.decoded_packets, len(bus.published)))
        bus.flip("audio/intercom", False)
        push(packets[10:15])
        await asyncio.sleep(0.05)
        seen.append((stream.decoding, stream.decoded_packets, len(bus.published)))
        assert stream.opus_packets == 15, "every packet is still forwarded"
        await driver.stop_microphones_async()
        return seen

    idle, listening, left = asyncio.run(run())
    assert idle == (False, 0, 0)
    assert listening[0] and listening[1] == 5 and listening[2] >= 4
    assert left[0] is False and left[1] == 5, "decoding stopped with the last subscriber"
    assert left[2] <= 5, "nothing published beyond the five decoded chunks"


def test_unknown_presence_keeps_publishing_like_the_generic_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = PresenceBus(present=None)

    async def run() -> bool:
        driver = _robot(_opus_mic_with_bus(monkeypatch, bus), bus)
        await driver.start_microphones_async()
        decoding = driver.microphones["intercom"].decoding
        for packet in _opus_packets(3):
            driver.push_opus(packet)
        await _until(lambda: len(bus.published) >= 1)
        await driver.stop_microphones_async()
        return decoding

    assert asyncio.run(run()) is True


def test_opus_channel_carries_the_source_bytes_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = PresenceBus(present=False)
    packets = _opus_packets(6)

    async def run() -> Any:
        driver = _robot(_opus_mic_with_bus(monkeypatch, bus), bus)
        await driver.start_microphones_async()
        stream = driver.microphones["intercom"]
        bus.flip("audio_opus/intercom", True)  # an Opus subscriber, no PCM one
        for i, packet in enumerate(packets):
            driver.push_opus(packet, capture_time=10.0 + 0.02 * i)
        await _until(lambda: sum(1 for c, *_ in bus.published if c == "audio_opus/intercom") == 6)
        decoding = stream.decoding
        await driver.stop_microphones_async()
        return decoding

    decoding = asyncio.run(run())
    samples = [(p, m) for c, p, m in bus.published if c == "audio_opus/intercom"]
    frames = [unpack_opus_frame(p) for p, _ in samples]
    assert [f.packet for f in frames] == packets, "the source's bytes, not re-encoded"
    assert [f.pts for f in frames] == [960 * i for i in range(6)]
    assert samples[0][1] == {"encoding": "opus", "framing": "cw_opus_v1", "sample_rate_hz": 48000, "channels": 1}
    assert decoding is False, "Opus consumers need no decode"
    assert not any(c == "audio/intercom" for c, *_ in bus.published)


def test_pcm_is_encoded_only_while_opus_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CYBERWAVE_DATA_BACKEND", "zenoh")
    monkeypatch.setenv("CYBERWAVE_PUBLISH_MODE", "dual")
    bus = PresenceBus(present=False)

    class TapsOnly(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.push(mic_name="arr", codec="pcm", rate_hz=16000)

        def _build_uplink(self, stream: Any) -> Any:
            raise AssertionError("no uplink")

    TapsOnly.MICROPHONE_SOURCE = dataclasses.replace(TapsOnly.MICROPHONE_SOURCE, webrtc=False)

    async def run() -> tuple[int, int, list[Any]]:
        driver = _robot(TapsOnly, bus)
        await driver.start_microphones_async()
        stream = driver.microphones["arr"]
        chunk = np.zeros(320, np.int16)
        for _ in range(10):
            driver.push_audio(chunk)
        idle = stream.encoded_packets
        bus.flip("audio_opus/arr", True)
        for _ in range(10):
            driver.push_audio(chunk)
        busy = stream.encoded_packets
        await _until(lambda: any(c == "audio_opus/arr" for c, *_ in bus.published))
        bus.flip("audio_opus/arr", False)
        driver.push_audio(chunk)
        await driver.stop_microphones_async()
        return idle, busy, [stream.encoding]

    idle, busy, (encoding_after,) = asyncio.run(run())
    assert idle == 0, "no uplink and no Opus subscriber: nothing is encoded"
    assert busy >= 9
    assert encoding_after is False


def test_a_docked_twins_opus_is_forwarded_to_this_uplink(monkeypatch: pytest.MonkeyPatch) -> None:
    from cyberwave.sensor.opus_frames import pack_opus_frame

    monkeypatch.setenv("CYBERWAVE_DATA_BACKEND", "zenoh")
    monkeypatch.setenv("CYBERWAVE_PUBLISH_MODE", "dual")
    bus = PresenceBus(present=False)
    other = "00000000-0000-0000-0000-0000000000b2"
    packets = _opus_packets(4)

    class Docked(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.zenoh(other, "mic_array", mic_name="head")

    async def run() -> tuple[list[Any], Any, Any]:
        driver = _robot(Docked, bus)
        await driver.start_microphones_async()
        stream = driver.microphones["head"]
        callback, kwargs = bus.subscriptions["audio_opus/mic_array"]
        for i, packet in enumerate(packets):
            callback(pack_opus_frame(packet, 4800 + 960 * i, 960))
        with patch.object(OpusEncoder, "encode", side_effect=AssertionError("re-encoded")):
            frames = await _pull(stream.streamer.track)
        await driver.stop_microphones_async()
        return frames, kwargs, stream

    frames, kwargs, stream = asyncio.run(run())
    assert kwargs["twin_uuid"] == other and stream.forwarded
    assert [f.payloads[0] for f in frames] == packets
    assert stream.decoded_packets == 0 and stream.encoded_packets == 0


def test_device_capture_is_processed_off_the_audio_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    import queue as queue_module
    import threading

    from cyberwave.sensor import microphone as sensor_microphone

    class FakeCapture:
        instances: list[Any] = []

        def __init__(self, **kwargs: Any) -> None:
            assert kwargs.get("on_chunk") is None, "nothing runs inside the PortAudio callback"
            self.queue: queue_module.Queue[bytes] = queue_module.Queue()
            self._stream = MagicMock(active=True)
            FakeCapture.instances.append(self)

        def start(self) -> None: ...

        def stop(self) -> None:
            self._stream = None

        def get_audio(self, timeout: float = 0.02) -> bytes | None:
            try:
                return self.queue.get(timeout=timeout)
            except queue_module.Empty:
                return None

    monkeypatch.setattr(sensor_microphone, "HostMicrophoneCapture", FakeCapture)
    threads: list[str] = []

    class Mic(Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.device(0, mic_name="arr")

    async def run() -> Any:
        driver = _robot(Mic)
        await driver.start_microphones_async()
        stream = driver.microphones["arr"]
        stream.subscribe(lambda pcm: threads.append(threading.current_thread().name), rate_hz=48000)
        for _ in range(5):
            FakeCapture.instances[0].queue.put(np.zeros(960, np.int16).tobytes())
        await _until(lambda: stream.encoded_packets >= 5)
        await driver.stop_microphones_async()
        return stream

    stream = asyncio.run(run())
    assert stream.pcm_chunks == 5 and threads and set(threads) == {"mic-arr"}


# ── Isolation, mute, commands ────────────────────────────────────────────────


def test_a_failing_microphone_leaves_the_others_and_the_driver_running(monkeypatch: pytest.MonkeyPatch) -> None:
    class Busy(mic_module._DeviceInput):
        def open(self) -> None:
            raise MicrophoneHardwareError("device busy")

    monkeypatch.setattr(mic_module, "_DeviceInput", Busy)

    class Arrays(Robot):
        MICROPHONES = [
            MicrophoneSourceConfig.device("hw:CARD=Broken", mic_name="broken"),
            MicrophoneSourceConfig.from_url("rtp://127.0.0.1:0", mic_name="intercom"),
            MicrophoneSourceConfig.push(mic_name="sdk", codec="pcm"),
        ]

    async def run() -> Robot:
        driver = _robot(Arrays)
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.statuses.count(("broken", DeviceStatus.RETRYING)) >= 2)
        assert driver.microphones["intercom"].status is DeviceStatus.STREAMING
        assert driver.microphones["sdk"].status is DeviceStatus.STREAMING
        assert driver.push_audio(np.zeros(960, np.int16), mic="sdk")
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return driver

    driver = asyncio.run(run())
    components = {call.args[0].component for call in driver.raise_alert.call_args_list}
    assert components == {"microphone/broken"}
    assert all(s.status is DeviceStatus.STOPPED for s in driver.microphones.values())


def test_a_codec_mismatch_fails_that_microphone_only() -> None:
    class Two(Robot):
        MICROPHONES = [
            MicrophoneSourceConfig.from_url("rtp://127.0.0.1:0", mic_name="intercom"),
            MicrophoneSourceConfig.push(mic_name="sdk", codec="opus"),
        ]

    async def run() -> Robot:
        driver = _robot(Two)
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.microphones and driver.microphones["intercom"]._input is not None)
        receiver = driver.microphones["intercom"]._input.receiver
        receiver.handle_datagram(RtpPacket(0, 1, 0, 1, b"\xff" * 160).serialize(), "10.0.0.9")
        await _until(lambda: driver.microphones["intercom"].status is DeviceStatus.FAILED)
        assert driver.microphones["sdk"].status is DeviceStatus.STREAMING
        assert driver.microphones["intercom"]._input is None, "the socket is closed"
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return driver

    driver = asyncio.run(run())
    stream = driver.microphones["intercom"]
    assert "codec='pcmu'" in (stream.error or "")
    alert = driver.raise_alert.call_args_list[-1].args[0]
    assert alert.component == "microphone/intercom" and "codec=" in json.dumps(alert.details)


def test_mute_closes_the_socket_and_unmute_reopens_it() -> None:
    async def run() -> list[Any]:
        driver = _rtp_opus_driver()
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.microphones and driver.microphones["intercom"]._input is not None)
        stream = driver.microphones["intercom"]
        receiver = stream._input.receiver
        driver.set_microphone_muted(True)
        observed = [stream._input, receiver._sock, receiver.is_running]
        driver.set_microphone_muted(False)
        await _until(lambda: stream._input is not None)
        observed.append(stream._input.receiver._sock is not None)
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return observed

    assert asyncio.run(run()) == [None, None, False, True]


def test_stop_audio_survives_the_source_reopening() -> None:
    async def run() -> list[bool]:
        driver = _rtp_opus_driver()
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.microphones and driver.microphones["intercom"].streamer is not None)
        stream = driver.microphones["intercom"]
        await driver._handle_stop_audio_async({"command": "stop_audio"})
        observed = [stream.streamer is None]
        driver.set_microphone_muted(True)
        driver.set_microphone_muted(False)
        await _until(lambda: stream._input is not None)
        await asyncio.sleep(0.05)
        observed.append(stream.streamer is None)
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return observed

    assert asyncio.run(run()) == [True, True]


def test_start_audio_survives_the_source_reopening_without_config_webrtc() -> None:
    class NoUplink(Robot):
        MICROPHONE_SOURCE = dataclasses.replace(
            MicrophoneSourceConfig.from_url("rtp://127.0.0.1:0", mic_name="intercom"), webrtc=False
        )

    async def run() -> list[bool]:
        driver = _robot(NoUplink)
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.microphones and driver.microphones["intercom"]._input is not None)
        stream = driver.microphones["intercom"]
        observed = [stream.streamer is None]
        await driver._handle_start_audio_async({"command": "start_audio"})
        observed.append(stream.streamer is not None)
        driver.set_microphone_muted(True)
        driver.set_microphone_muted(False)
        await _until(lambda: stream.streamer is not None)
        observed.append(True)
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return observed

    assert asyncio.run(run()) == [True, True, True]


def test_commands_have_their_own_slots_and_keep_the_drivers_dispatch() -> None:
    async def run() -> tuple[Robot, dict[Any, Any]]:
        driver = _rtp_opus_driver()
        topic = f"cyberwave/twin/{TWIN_UUID}/command"
        dispatch = MagicMock()
        driver._cw.mqtt.subscribe(topic, dispatch)  # the driver's own command dispatch
        task = asyncio.create_task(driver.on_start_monitoring())
        await _until(lambda: driver.microphones and driver.microphones["intercom"].streamer is not None)
        handlers = driver._cw.mqtt.handlers(topic)
        handlers["microphone_commands"]({"command": "mute", "source_type": "tele"})
        await _until(lambda: driver.microphones["intercom"].muted)
        handlers["microphone_commands"]({"command": "start_recording", "source_type": "tele"})
        handlers["microphone_commands"]({"command": "unmute", "source_type": "tele"})
        await _until(lambda: driver.microphones["intercom"]._input is not None)
        handlers["audio_commands"]({"command": "stop_audio", "source_type": "tele"})
        await _until(lambda: driver.microphones["intercom"].streamer is None)
        driver.request_shutdown()
        await asyncio.wait_for(task, timeout=5)
        return driver, handlers

    driver, handlers = asyncio.run(run())
    assert set(handlers) == {None, "audio_commands", "microphone_commands"}
    assert isinstance(handlers[None], MagicMock), "the driver's dispatch is still in its slot"
    topics = [topic.rsplit("/", 2)[-2] for topic, _ in driver._cw.mqtt.published]
    assert {"mute", "unmute", "start_recording", "stop_audio"} <= set(topics)


def test_recording_commands_follow_enable_recording() -> None:
    driver = _rtp_opus_driver()
    driver.configure_microphones()
    stream = driver.microphones["intercom"]
    uplink = FakeUplink.__new__(FakeUplink)
    uplink.pc, uplink.recording_commands = object(), []
    stream.streamer = uplink
    driver._forward_recording_command(stream, "start_recording")
    assert uplink.recording_commands == ["start_recording"]
    stream.config = stream.config.__class__(**{**stream.config.__dict__, "recording_commands": False})
    driver._forward_recording_command(stream, "stop_recording")
    assert uplink.recording_commands == ["start_recording"]


def test_microphone_and_camera_style_hooks_compose_with_a_speaker() -> None:
    from cyberwave.driver import SpeakerMixin

    class Combined(SpeakerMixin, MicrophoneMixin, BaseDriver):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.from_url("rtp://0.0.0.0:5004", mic_name="intercom")

    mro = [cls.__name__ for cls in Combined.__mro__]
    assert mro.index("SpeakerMixin") < mro.index("MicrophoneMixin") < mro.index("AudioStreamMixin")


# ── Base driver ──────────────────────────────────────────────────────────────


def test_a_microphone_driver_whose_only_device_cannot_open_exits_66(monkeypatch: pytest.MonkeyPatch) -> None:
    class Busy(mic_module._DeviceInput):
        def open(self) -> None:
            raise MicrophoneHardwareError("no such device")

    monkeypatch.setattr(mic_module, "_DeviceInput", Busy)
    reached_active: list[bool] = []

    class Mic(BaseMicrophoneDriver):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.device("hw:CARD=Missing")

        @classmethod
        def create(cls) -> Mic:
            driver = cls(twin=FakeTwin(), client=FakeClient())
            driver.raise_alert = MagicMock()  # type: ignore[method-assign]
            return driver

        async def on_start_monitoring(self) -> None:
            reached_active.append(True)

    async def run() -> None:
        driver = Mic.create()
        await driver.on_configure()
        await driver.on_activate()

    with pytest.raises(MicrophoneHardwareError):
        asyncio.run(run())

    async def fail() -> None:
        raise MicrophoneHardwareError("no such device")

    monkeypatch.setattr(Mic, "create_and_run_async", classmethod(lambda cls: fail()))
    with pytest.raises(SystemExit) as info:
        Mic.main()
    assert info.value.code == HARDWARE_CONNECTION_EXIT_CODE == 66
    assert reached_active == []


def test_the_registry_id_comes_from_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CYBERWAVE_METADATA_ASSET_KEY", "acme/respeaker")

    class Mic(BaseMicrophoneDriver):
        pass

    assert Mic(twin=FakeTwin(), client=FakeClient()).registry_id == "acme/respeaker"
    assert Mic.EDGE_HEALTH_ENABLED is False and Mic.auto_register_interface is False


# ── A real sender, when GStreamer is installed ───────────────────────────────


@pytest.mark.skipif(shutil.which("gst-launch-1.0") is None, reason="GStreamer is not installed")
def test_gstreamer_opus_rtp_is_forwarded_unchanged() -> None:
    async def run() -> list[Any]:
        driver = _rtp_opus_driver(reorder_window=3)
        await driver.start_microphones_async()
        stream = driver.microphones["intercom"]
        received: list[bytes] = []
        original = stream._on_opus

        def spy(payload: bytes, pts: int, duration: int) -> None:
            received.append(payload)
            original(payload, pts, duration)

        stream._on_opus = spy  # type: ignore[method-assign]
        host, port = stream._input.receiver.address
        proc = subprocess.Popen(
            [
                "gst-launch-1.0", "-q", "audiotestsrc", "num-buffers=50", "!", "audioconvert", "!",
                "audioresample", "!", "opusenc", "!", "rtpopuspay", "pt=111", "!",
                "udpsink", f"host={host}", f"port={port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        await asyncio.to_thread(proc.wait, 20)
        await _until(lambda: len(received) >= 20)
        with patch.object(OpusEncoder, "encode", side_effect=AssertionError("re-encoded")):
            frames = await _pull(stream.streamer.track)
        await driver.stop_microphones_async()
        assert [f.payloads[0] for f in frames] == received[: len(frames)]
        return frames

    frames = asyncio.run(run())
    assert len(frames) >= 20
    assert all(opus_packet_samples(f.payloads[0]) > 0 for f in frames)


def test_forwarded_packets_are_av_packets_not_frames() -> None:
    async def run() -> Any:
        track = OpusPassthroughTrack()
        track.feed(_opus_packets(1)[0], 0)
        return await track.recv()

    packet = asyncio.run(run())
    assert isinstance(packet, Packet) and not isinstance(packet, AudioFrame)
    assert sys.modules.get("cyberwave.sensor.rtp_audio") is not None


def test_stop_during_negotiation_leaves_no_track_and_no_encoding() -> None:
    """A stop that lands inside BaseAudioStreamer's pre-negotiation sleep (real streamer)."""

    class Client(FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.mqtt.client_id = "edge"  # type: ignore[attr-defined]
            self.mqtt.publish = lambda topic, payload, **kw: True  # type: ignore[method-assign]

    class Pushed(MicrophoneMixin, BaseDriver):
        REGISTRY_ID = "acme/robot"
        MICROPHONE_SOURCE = MicrophoneSourceConfig.push(mic_name="m", codec="pcm", rate_hz=16000)

        @classmethod
        def create(cls) -> Pushed:
            return cls()

        async def on_configure(self) -> None: ...
        async def on_connect_to_device(self) -> None: ...
        async def on_register_callbacks(self) -> None: ...
        async def on_activate(self) -> None: ...
        async def on_shutdown(self) -> None: ...

    async def run() -> tuple[bool, bool, int]:
        driver = Pushed(twin=FakeTwin(), client=Client())
        await driver.start_microphones_async()
        stream = driver.microphones["m"]
        await asyncio.sleep(0.05)  # before the streamer builds its track (0.1 s)
        driver._audio_command_payload = {"command": "stop_audio"}
        await driver._on_stop_audio_async()
        for _ in range(5):
            driver.push_audio(np.zeros(320, np.int16))
        result = (stream._track is not None, stream.encoding, stream.encoded_packets)
        await driver.stop_microphones_async()
        return result

    assert asyncio.run(run()) == (False, False, 0)


def test_a_command_naming_another_device_never_reaches_the_only_microphone() -> None:
    from cyberwave.driver import SpeakerMixin, SpeakerSinkConfig

    class Intercom(SpeakerMixin, Robot):
        MICROPHONE_SOURCE = MicrophoneSourceConfig.push(mic_name="door_mic", codec="opus")
        SPEAKER_SINK = SpeakerSinkConfig.push(lambda chunk: None, speaker_name="door_speaker")

    async def run() -> list[Any]:
        driver = _robot(Intercom)
        driver.configure_speakers()
        await driver.start_microphones_async()
        mic = driver.microphones["door_mic"]
        seen = []
        # stop_audio / mute that name the speaker leave the microphone alone.
        await driver._handle_stop_audio_async({"command": "stop_audio", "data": {"sensor": "door_speaker"}})
        seen.append(mic.streamer is not None)
        await driver._handle_microphone_command_async({"command": "mute", "data": {"sensor": "door_speaker"}})
        seen.append(mic.muted)
        # A name no device has still reaches a driver's only microphone (v1 twins).
        await driver._handle_microphone_command_async({"command": "mute", "data": {"sensor": "audio"}})
        seen.append(mic.muted)
        await driver.stop_microphones_async()
        return seen

    assert asyncio.run(run()) == [True, False, True]
