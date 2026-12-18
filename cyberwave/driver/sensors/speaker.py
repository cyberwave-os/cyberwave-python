"""Speakers on :class:`~cyberwave.driver.BaseDriver`: the audio output hardware, one mixer each.

:class:`SpeakerMixin` runs every speaker a driver has, each on its own. It is
the output device only: it is not tied to any stream. Whatever should be heard
writes to a channel of the speaker's mixer: an assistant's voice, a sound when
an alert is raised (:meth:`~SpeakerMixin.play_sound`), another twin's
microphone. Receiving the platform's audio over WebRTC is not part of it (a
WebRTC audio consumer, like the video one, is a follow-up).

- **Sinks**: one :class:`~cyberwave.driver.sensors.audio_sink.SpeakerSinkConfig`
  per speaker (:attr:`~SpeakerMixin.SPEAKERS`), or a single one from
  :attr:`~SpeakerMixin.SPEAKER_SINK` or twin metadata (the ``generic-speaker``
  driver's keys): an ALSA device, an RTP destination, or a callback into the
  robot's SDK.
- **Mixer**: each speaker mixes named channels
  (:meth:`SpeakerSink.open_channel`). Files and ``play_audio`` use ``files``
  (or the channel named), cues use ``cues``, another twin's microphone is
  ``zenoh/<twin>`` (read as Opus and decoded once). A higher-priority channel
  that plays ducks the others.
- **No passthrough**: unlike a microphone, a speaker never forwards encoded
  audio. The mixer needs PCM; an RTP sink encodes the mix once.
- **Playback state**: ``playback/<speaker>`` on Zenoh, latest value,
  ``{playing, channel, played_until_ts}``, for echo gating.
- **Isolation**: a speaker that fails to open is retried with backoff, raises
  its own alert (``speaker/<name>``, or ``speaker`` for a driver's only one)
  and reports through :meth:`~SpeakerMixin.on_speaker_status`.
- **Commands** in their own MQTT subscriber slot: ``set_volume``,
  ``play_audio`` and ``stop_audio_playback``.

:class:`BaseSpeakerDriver` wires it into every lifecycle hook.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from ...sensor.audio_mixing import MixerInput, PlaybackState, PriorityMixer
from ...sensor.audio_resample import InboundAudioAdapter
from ..base import BaseDriver
from ..cloud.alerts import AlertCode, create_config_error_alert, create_sensor_failure_alert
from .audio_sink import (
    KIND_DEVICE,
    KIND_RTP,
    SpeakerConfigurationError,
    SpeakerHardwareError,
    SpeakerSinkConfig,
    speaker_asset_key_from_env,
)
from .camera_source import load_twin_json
from .device import MAX_RETRY_DELAY_S, DeviceStatus, device_alert_component, shared_data_bus
from .microphone import _run_main

logger = logging.getLogger(__name__)

_CHUNK_S = 0.020
_SPEAKER_COMMANDS_KEY = "speaker_commands"
_SPEAKER_COMMANDS = ("set_volume", "play_audio", "play", "stop_audio_playback")
#: Volume above 1.0 is software gain on every channel, as the generic speaker does.
MAX_SOFTWARE_VOLUME = 2.0
FILES_CHANNEL = "files"
CUES_CHANNEL = "cues"
CUE_DEDUP_WINDOW_S = 0.25


def _as_frames(pcm: Any, channels: int) -> np.ndarray:
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        data = bytes(pcm)
        array = np.frombuffer(data[: len(data) - len(data) % (2 * channels)], dtype=np.int16)
    else:
        array = np.asarray(pcm)
        if array.dtype != np.int16:
            array = array.astype(np.int16)
    return array.reshape(-1, channels)


class AudioChannel:
    """One named input of a speaker's mixer. Get it from :meth:`SpeakerSink.open_channel`.

    :meth:`write` takes s16 PCM at the channel's rate and channel count, from
    any thread; it is resampled once into the speaker's format and queued.
    """

    def __init__(self, sink: SpeakerSink, mixer_input: MixerInput, *, rate_hz: int, channels: int) -> None:
        self.sink = sink
        self.rate_hz = rate_hz
        self.channels = channels
        self._input = mixer_input
        self._adapter = InboundAudioAdapter(output_sample_rate=sink.rate_hz, output_channels=sink.channels)
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._input.name

    @property
    def priority(self) -> int:
        return self._input.priority

    @priority.setter
    def priority(self, value: int) -> None:
        self._input.priority = int(value)

    @property
    def playing(self) -> bool:
        """Audio is queued or a file is playing on this channel."""
        return self._input.pending

    @property
    def played_until_ts(self) -> float | None:
        """``time.time()`` when the last chunk handed to the output ends."""
        return self._input.played_until

    def write(self, pcm: bytes | np.ndarray) -> None:
        """Queue s16 PCM (``bytes`` or an array ``(samples, channels)``) at :attr:`rate_hz`."""
        frames = _as_frames(pcm, self.channels)
        if frames.size == 0:
            return
        with self._lock:
            converted = self._adapter.convert(frames, input_sample_rate=self.rate_hz, input_channels=self.channels)
        if converted.size:
            self._input.push(converted)

    def clear(self) -> None:
        """Drop everything not played yet (barge-in), including a playing file."""
        self._input.clear()

    def play_file(self, path: str, *, loop: bool = False) -> None:
        """Decode *path* (any PyAV container) onto this channel, replacing what it played."""
        from ...sensor.speaker import open_file_audio_source

        self._input.clear()
        self._input.set_source(
            open_file_audio_source(path, sample_rate=self.sink.rate_hz, channels=self.sink.channels, loop=loop)
        )

    def __repr__(self) -> str:
        return f"AudioChannel({self.name!r}, priority={self.priority}, playing={self.playing})"


# ── Outputs ──────────────────────────────────────────────────────────────────


class _ClockedOutput:
    """Pulls the mix every 20 ms on a thread and hands it to *deliver* (RTP, a callback).

    Shaped like ``HostSpeakerCapture`` (``set_source``, ``start``, DSP volume),
    so every sink is driven the same way.
    """

    def __init__(self, *, sample_rate: int, channels: int, deliver: Callable[[np.ndarray | None], None], name: str) -> None:
        from ...sensor.speaker import DSPState

        self.sample_rate = sample_rate
        self.channels = channels
        self.bit_depth = 16
        self.device_index = None
        self.frames_per_chunk = int(sample_rate * _CHUNK_S)
        self.dsp = DSPState(channels=channels)
        self._deliver = deliver
        self._name = name
        self._source: Any = None
        self._source_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"speaker-{self._name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def set_source(self, source: Any) -> None:
        with self._source_lock:
            previous, self._source = self._source, source
        if previous is not None and previous is not source:
            with contextlib.suppress(Exception):
                previous.close()

    def clear_source(self) -> None:
        self.set_source(None)

    def _get_active_source(self) -> Any:
        with self._source_lock:
            return self._source

    def set_volume(self, volume: float) -> None:
        self.dsp.set_volume(volume)

    def get_volume(self) -> float:
        return self.dsp.get_volume()

    def set_channel_gain(self, channel_idx: int, gain: float) -> None:
        self.dsp.set_channel_gain(channel_idx, gain)

    def get_physical_info(self) -> dict[str, Any]:
        return {"sample_rate": self.sample_rate, "channels": self.channels, "device": self._name}

    def tick(self) -> None:
        """Pull and deliver one chunk (the thread's body; callable from tests)."""
        source = self._get_active_source()
        chunk = source.read() if source is not None else None
        if chunk is None or chunk.size == 0:
            self._deliver(None)
            return
        processed = self.dsp.process(chunk.reshape(-1, self.channels) if chunk.ndim == 1 else chunk)
        self._deliver(np.rint(processed * 32767.0).astype(np.int16))

    def _run(self) -> None:
        start = time.monotonic()
        ticks = 0
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                logger.exception("Speaker '%s' output failed; continuing", self._name)
            ticks += 1
            delay = start + ticks * _CHUNK_S - time.monotonic()
            if delay < -0.2:  # fell far behind (suspend, overload): do not burst
                start, ticks = time.monotonic(), 0
            elif delay > 0:
                self._stop.wait(delay)


class _RtpSinkWriter:
    """Encode mixed chunks once (Opus or G.711) and send them as RTP."""

    def __init__(self, config: SpeakerSinkConfig) -> None:
        from ...sensor.rtp import UdpRtpSender
        from ...sensor.rtp_audio import AudioRtpPacketizer

        host, port = config.rtp_address
        self.codec = config.codec
        self.sender = UdpRtpSender(host, port)
        self.packetizer = AudioRtpPacketizer(config.rtp_payload_type)
        self._encoder: Any = None
        if self.codec == "opus":
            from ...sensor.audio_passthrough import OpusChunkEncoder

            self._encoder = OpusChunkEncoder(channels=config.channels)

    def __call__(self, chunk: np.ndarray | None) -> None:
        from ...sensor.audio_passthrough import OPUS_FRAME_SAMPLES
        from ...sensor.rtp_audio import encode_pcma, encode_pcmu

        if chunk is None:
            # Silence: send nothing, but keep the RTP clock running.
            self.packetizer.skip(OPUS_FRAME_SAMPLES if self.codec == "opus" else 160)
            return
        if self._encoder is not None:
            for packet in self._encoder.encode(chunk):
                self.sender.send(self.packetizer.packetize(packet, OPUS_FRAME_SAMPLES))
            return
        encode = encode_pcmu if self.codec == "pcmu" else encode_pcma
        payload = encode(np.ascontiguousarray(chunk).tobytes())
        self.sender.send(self.packetizer.packetize(payload, chunk.shape[0]))

    def close(self) -> None:
        self.sender.close()


class _PushSinkWriter:
    def __init__(self, config: SpeakerSinkConfig) -> None:
        assert config.callback is not None
        self.callback = config.callback
        self._encoder: Any = None
        if config.codec == "opus":
            from ...sensor.audio_passthrough import OpusChunkEncoder

            self._encoder = OpusChunkEncoder(channels=config.channels)

    def __call__(self, chunk: np.ndarray | None) -> None:
        if chunk is None:
            return
        try:
            if self._encoder is None:
                self.callback(chunk)
            else:
                for packet in self._encoder.encode(chunk):
                    self.callback(packet)
        except Exception:
            logger.exception("Speaker push callback failed")

    def close(self) -> None:
        pass


# ── Per-speaker object ───────────────────────────────────────────────────────


class SpeakerSink:
    """One speaker of a driver: its output, mixer, channels and state.

    Read it from :attr:`SpeakerMixin.speakers`. There is no passthrough on the
    speaker side: the mixer needs PCM, so every input is decoded PCM and an
    encoded sink (RTP, ``push(codec="opus")``) encodes the mix once.
    """

    def __init__(self, name: str, config: SpeakerSinkConfig) -> None:
        self.name = name
        self.config = config
        self.status = DeviceStatus.STOPPED
        #: The configuration error that failed this speaker, if any.
        self.error: str | None = None
        self.rate_hz = config.rate_hz
        self.channels = config.channels
        #: The output: ``HostSpeakerCapture`` for a device, else a clocked writer.
        self.output: Any = None
        self.mixer = PriorityMixer(
            target_channels=config.channels,
            frames_per_chunk=int(config.rate_hz * _CHUNK_S),
            sample_rate=config.rate_hz,
            on_state=self._on_state,
        )
        self.volume = config.volume
        self._channels: dict[str, AudioChannel] = {}
        self._writer: Any = None
        self._state_listener: Callable[[PlaybackState], None] | None = None
        self._zenoh_subscriptions: list[Any] = []

    @property
    def playback_state(self) -> PlaybackState:
        return self.mixer.state

    def open_channel(self, name: str, *, priority: int = 0, rate_hz: int = 24_000, channels: int = 1) -> AudioChannel:
        """The mixer channel *name* (created on first call; later calls update its priority)."""
        existing = self._channels.get(name)
        if existing is not None:
            existing.priority = priority
            return existing
        channel = AudioChannel(
            self, self.mixer.open_input(name, priority=priority), rate_hz=rate_hz, channels=channels
        )
        self._channels[name] = channel
        return channel

    def channel(self, name: str) -> AudioChannel | None:
        return self._channels.get(name)

    @property
    def channel_names(self) -> list[str]:
        return [inp.name for inp in self.mixer.inputs]

    def clear(self, channel: str | None = None) -> bool:
        """Drop what *channel* (or every channel) has not played. ``False`` for an unknown channel."""
        if channel is None:
            for inp in self.mixer.inputs:
                inp.clear()
            return True
        named = self.mixer.input(channel)
        if named is None:
            return False
        named.clear()
        return True

    def set_volume(self, volume: float) -> None:
        """0..1 is the output volume; up to 2.0 adds software gain on every channel."""
        volume = max(0.0, min(MAX_SOFTWARE_VOLUME, float(volume)))
        self.volume = volume
        output = self.output
        if output is not None:
            output.set_volume(min(1.0, volume))
            for index in range(self.channels):
                output.set_channel_gain(index, max(1.0, volume))

    def add_zenoh_source(
        self,
        bus: Any,
        *,
        twin_uuid: str | None,
        sensor: str = "audio",
        codec: str = "opus",
        rate_hz: int = 48_000,
        channels: int = 1,
        priority: int = 0,
        name: str | None = None,
    ) -> AudioChannel:
        """Mix another twin's microphone, read from Zenoh, as channel ``zenoh/<twin>``.

        ``codec="opus"`` (the default) reads ``audio_opus/<sensor>``, which an
        SDK microphone publishes, and decodes it once here (the mixer needs
        PCM). ``codec="pcm"`` reads the PCM16 ``audio/<sensor>`` channel of a
        twin run by the ``generic-microphone`` driver; *rate_hz* and
        *channels* describe that PCM.
        """
        from ...sensor.opus_frames import opus_channel_for, unpack_opus_frame
        from .audio_source import build_audio_channel

        codec = codec.strip().lower()
        if codec not in ("opus", "pcm"):
            raise SpeakerConfigurationError(f"Zenoh speaker source codec must be 'opus' or 'pcm', got {codec!r}")
        pcm_channel = build_audio_channel(sensor)
        target = self.open_channel(
            name or f"zenoh/{twin_uuid or 'self'}",
            priority=priority,
            rate_hz=48_000 if codec == "opus" else rate_hz,
            channels=channels,
        )
        callback: Callable[[Any], None]
        if codec == "opus":
            from ...sensor.audio_passthrough import OpusPacketDecoder

            decoder = OpusPacketDecoder(channels=channels)

            def _on_opus(payload: Any) -> None:
                if not isinstance(payload, (bytes, bytearray)):
                    return
                try:
                    frame = unpack_opus_frame(payload)
                    pcm = decoder.decode(frame.packet, frame.pts)
                except Exception:
                    logger.debug("Speaker '%s': undecodable Opus sample", self.name, exc_info=True)
                    return
                if pcm.size:
                    target.write(pcm)

            channel, callback = opus_channel_for(pcm_channel), _on_opus
        else:

            def _on_pcm(payload: Any) -> None:
                if isinstance(payload, (bytes, np.ndarray)):
                    target.write(payload)
                elif isinstance(payload, bytearray):
                    target.write(bytes(payload))

            channel, callback = pcm_channel, _on_pcm
        self._zenoh_subscriptions.append(bus.subscribe(channel, callback, policy="fifo", twin_uuid=twin_uuid))
        return target

    def _on_state(self, state: PlaybackState) -> None:
        listener = self._state_listener
        if listener is not None:
            listener(state)

    def __repr__(self) -> str:
        return f"SpeakerSink({self.name!r}, {self.config.describe()}, {self.status.value})"


class _PlaybackPublisher:
    """Latest-value ``playback/<speaker>``: every transition, and every 0.25 s while playing.

    States that only move ``played_until_ts`` coalesce into the newest one; a
    change of ``playing`` or ``channel`` is never coalesced away.
    """

    def __init__(self, bus: Any, sink: SpeakerSink) -> None:
        self.bus = bus
        self.channel = f"playback/{sink.name}"
        self.sink = sink
        self._queue: list[PlaybackState] = [sink.playback_state]
        self._last_sent = 0.0
        self._event = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        sink._state_listener = self._on_state
        self._thread = threading.Thread(target=self._run, name=f"playback-{sink.name}", daemon=True)
        self._thread.start()

    def _on_state(self, state: PlaybackState) -> None:
        with self._lock:
            last = self._queue[-1] if self._queue else None
            if last is not None and (last.playing, last.channel) == (state.playing, state.channel):
                self._queue[-1] = state
                due = time.monotonic() - self._last_sent >= 0.25
            else:
                self._queue.append(state)
                due = True
        if due:
            self._event.set()

    def _run(self) -> None:
        self._event.set()  # publish the initial state
        while not self._stop.is_set():
            self._event.wait(0.5)
            self._event.clear()
            with self._lock:
                states, self._queue = self._queue, []
            for state in states:
                payload = {**state.as_dict(), "speaker": self.sink.name, "ts": time.time()}
                try:
                    self.bus.publish(self.channel, payload)
                    self._last_sent = time.monotonic()
                except Exception as exc:
                    logger.debug("playback state publish failed: %s", exc)

    def close(self) -> None:
        self.sink._state_listener = None
        self._stop.set()
        self._event.set()
        self._thread.join(timeout=2.0)


# ── Mixin ────────────────────────────────────────────────────────────────────


class SpeakerMixin:
    """Open a driver's speakers and play named channels on each. Not tied to any stream.

    ::

        class MyRobot(SpeakerMixin, MicrophoneMixin, BaseDriver):
            SPEAKER_SINK = SpeakerSinkConfig.device("hw:CARD=ReSpeaker", speaker_name="speaker")

            async def on_connect_to_device(self) -> None:
                self.voice = self.speakers["speaker"].open_channel("assistant", priority=10)

            def on_alert(self, alert) -> None:
                self.play_sound("/sounds/alert.wav", priority=20)

    There is no passthrough on the speaker side: the mixer needs PCM.
    """

    SPEAKERS: Sequence[SpeakerSinkConfig] = ()
    SPEAKER_SINK: SpeakerSinkConfig | None = None
    SPEAKER_START_RETRY_S: float = 5.0
    SPEAKER_HEALTH_CHECK_S: float = 1.0
    #: Directories ``play_audio`` may play from (by file name or relative path).
    SPEAKER_SOUND_ROOTS: Sequence[str] = ()
    #: Cues: ``(zenoh_channel, command) -> sound file``, played on the ``cues``
    #: channel of the first speaker when a payload with that ``command`` arrives
    #: (the generic speaker's cue player).
    SPEAKER_CUES: Mapping[tuple[str, str], str] = {}
    SPEAKER_CUE_PRIORITY: int = 20
    #: ``source_type`` values whose speaker commands are honoured (a missing
    #: ``source_type`` counts as ``tele``); ``None`` accepts every source.
    SPEAKER_COMMAND_SOURCE_TYPES: frozenset[str] | None = frozenset({"tele"})

    _speaker_sinks: dict[str, SpeakerSink] | None = None
    _speaker_state_ready: bool = False
    _speaker_commands_registered: bool = False
    _speaker_bus: Any = None
    _speaker_publishers: list[_PlaybackPublisher]
    _speaker_cue_subscriptions: list[Any]
    _speaker_last_cue: tuple[str, str, float] | None = None

    # ── Hooks ────────────────────────────────────────────────────────────────

    def speaker_sinks(self) -> list[SpeakerSinkConfig]:
        if self.SPEAKERS:
            return list(self.SPEAKERS)
        return [self.speaker_sink_config()]

    def speaker_sink_config(self) -> SpeakerSinkConfig:
        return self.SPEAKER_SINK if self.SPEAKER_SINK is not None else SpeakerSinkConfig.from_env()

    def on_speaker_status(self, speaker: str, status: DeviceStatus, reason: str | None) -> None:
        """Called whenever *speaker* changes state."""

    def resolve_speaker_resource(self, resource: str) -> str | None:
        """The file ``play_audio`` plays for *resource*: under :attr:`SPEAKER_SOUND_ROOTS`, else ``None``."""
        name = resource.strip()
        if not name:
            return None
        for root in self.SPEAKER_SOUND_ROOTS:
            base = Path(root).resolve()
            candidate = (base / name).resolve()
            if candidate.is_relative_to(base) and candidate.is_file():
                return str(candidate)
            matches = sorted(base.rglob(Path(name).name)) if "/" not in name else []
            if matches and matches[0].is_file():
                return str(matches[0])
        return None

    # ── Accessors ────────────────────────────────────────────────────────────

    @property
    def speakers(self) -> Mapping[str, SpeakerSink]:
        return MappingProxyType(self._speaker_sinks or {})

    def play_sound(
        self,
        path: str,
        *,
        speaker: str | None = None,
        channel: str = FILES_CHANNEL,
        priority: int = 0,
        loop: bool = False,
    ) -> bool:
        """Play a sound file (any format PyAV reads) on a speaker, e.g. when an alert is raised.

        It plays on the *channel* of *speaker* (the driver's first one by
        default), replacing what that channel played; a higher *priority*
        ducks the other channels. Returns ``False`` while that speaker is not
        open. Any thread.
        """
        sinks = self._speaker_sinks or {}
        if speaker is not None and speaker not in sinks:
            raise ValueError(f"no speaker named {speaker!r}; speakers: {', '.join(sinks)}")
        sink = sinks[speaker] if speaker is not None else next(iter(sinks.values()), None)
        if sink is None or sink.output is None:
            return False
        sink.open_channel(channel, priority=priority).play_file(path, loop=loop)
        return True

    # ── Lifecycle helpers ────────────────────────────────────────────────────

    def configure_speakers(self) -> list[SpeakerSinkConfig]:
        self._init_speaker_state()
        if self._speaker_sinks:
            return [sink.config for sink in self._speaker_sinks.values()]
        try:
            configs = self.speaker_sinks()
        except SpeakerConfigurationError as exc:
            raise self._speaker_config_error("speaker_sink", str(exc)) from exc
        if not configs:
            raise self._speaker_config_error("speakers", "the driver declares no speaker")
        names = self._speaker_names(configs)
        self._speaker_sinks = {name: SpeakerSink(name, config) for name, config in zip(names, configs)}
        for sink in self._speaker_sinks.values():
            logger.info("Speaker '%s': %s", sink.name, sink.config.describe())
        return configs

    async def start_speakers_async(self) -> None:
        self._init_speaker_state()
        if not self._speaker_sinks:
            self.configure_speakers()
        self._open_speaker_bus()
        sinks = self._speaker_list()
        failures: list[tuple[SpeakerSink, Exception]] = []
        for sink in sinks:
            if sink.output is not None:
                continue
            try:
                await self._start_speaker(sink)
            except (SpeakerHardwareError, SpeakerConfigurationError) as exc:
                failures.append((sink, exc))
        none_started = len(failures) == len(sinks)
        for sink, error in failures:
            if isinstance(error, SpeakerConfigurationError):
                sink.error = str(error)
            failed = none_started or sink.error is not None
            self._set_speaker_status(sink, DeviceStatus.FAILED if failed else DeviceStatus.RETRYING, str(error))
        if failures and none_started:
            raise failures[0][1]

    async def on_start_monitoring(self) -> None:
        await self._run_speakers(super().on_start_monitoring)  # type: ignore[misc]

    async def _run_speakers(self, alongside: Callable[[], Awaitable[None]]) -> None:
        self._init_speaker_state()
        if not self._speaker_sinks:
            self.configure_speakers()
        await self.register_speaker_commands_async()
        try:
            self._open_speaker_bus()
            self._subscribe_cues()
            await asyncio.gather(*(self._run_speaker(sink) for sink in self._speaker_list()), alongside())
        finally:
            await self.stop_speakers_async()

    async def _run_speaker(self, sink: SpeakerSink) -> None:
        shutdown: asyncio.Event = self._shutdown  # type: ignore[attr-defined]
        delay = self.SPEAKER_START_RETRY_S
        try:
            while not shutdown.is_set():
                if sink.error is not None:
                    return
                if sink.output is None:
                    try:
                        await self._start_speaker(sink)
                        delay = self.SPEAKER_START_RETRY_S
                    except SpeakerConfigurationError as exc:
                        logger.error("Speaker '%s' cannot play: %s", sink.name, exc)
                        sink.error = str(exc)
                        self._set_speaker_status(sink, DeviceStatus.FAILED, str(exc))
                        return
                    except Exception as exc:
                        logger.warning("Speaker '%s' did not start (%s); retrying in %.0fs", sink.name, exc, delay)
                        self._set_speaker_status(sink, DeviceStatus.RETRYING, str(exc))
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(shutdown.wait(), timeout=delay)
                        delay = min(delay * 2, MAX_RETRY_DELAY_S)
                    continue
                if not sink.output.is_running:
                    reason = "the audio output stopped (device unplugged or reset)"
                    logger.warning("Speaker '%s': %s; reopening", sink.name, reason)
                    self._raise_speaker_alert(sink, reason)
                    self._set_speaker_status(sink, DeviceStatus.RETRYING, reason)
                    self._close_output(sink)
                    continue
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(shutdown.wait(), timeout=self.SPEAKER_HEALTH_CHECK_S)
        except Exception as exc:
            logger.exception("Speaker '%s' stopped unexpectedly", sink.name)
            self._set_speaker_status(sink, DeviceStatus.FAILED, str(exc))

    async def stop_speakers_async(self) -> None:
        self._init_speaker_state()
        for subscription in self._speaker_cue_subscriptions:
            with contextlib.suppress(Exception):
                subscription.close()
        self._speaker_cue_subscriptions = []
        for publisher in self._speaker_publishers:
            publisher.close()
        self._speaker_publishers = []
        for sink in self._speaker_list():
            for subscription in sink._zenoh_subscriptions:
                with contextlib.suppress(Exception):
                    subscription.close()
            sink._zenoh_subscriptions = []
            self._close_output(sink)
            if sink.status is not DeviceStatus.FAILED:
                self._set_speaker_status(sink, DeviceStatus.STOPPED, None)
        # The bus is shared with the driver's other devices: never closed here.
        self._speaker_bus = None

    # ── Commands ─────────────────────────────────────────────────────────────

    async def register_speaker_commands_async(self) -> None:
        """Subscribe ``set_volume`` / ``play_audio`` / ``stop_audio_playback`` in their own slot. Idempotent."""
        if self._speaker_commands_registered:
            return
        cw: Any = self._cw  # type: ignore[attr-defined]
        loop = asyncio.get_running_loop()
        topic = f"{self._mqtt_prefix}cyberwave/twin/{self.twin_uuid}/command"  # type: ignore[attr-defined]

        def _on_command(data: Any) -> None:
            try:
                payload = data if isinstance(data, dict) else json.loads(data)
            except Exception:
                return
            if not isinstance(payload, dict) or payload.get("command") not in _SPEAKER_COMMANDS:
                return
            allowed = type(self).SPEAKER_COMMAND_SOURCE_TYPES
            if allowed is not None and payload.get("source_type", "tele") not in allowed:
                return
            asyncio.run_coroutine_threadsafe(self._handle_speaker_command_async(payload), loop)

        cw.mqtt.subscribe(topic, _on_command, subscriber_key=_SPEAKER_COMMANDS_KEY)
        self._speaker_commands_registered = True

    async def _handle_speaker_command_async(self, payload: dict[str, Any]) -> None:
        command = str(payload.get("command"))
        raw_data = payload.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}

        def arg(key: str, default: Any = None) -> Any:
            value = payload.get(key)
            return data.get(key, default) if value is None else value

        try:
            sinks = self._command_sinks(arg("speaker") or arg("sensor"))
            if command == "set_volume":
                volume = arg("volume")
                if not isinstance(volume, (int, float)) or isinstance(volume, bool):
                    raise ValueError(f'payload must include a numeric "volume" (0.0-{MAX_SOFTWARE_VOLUME})')
                for sink in sinks:
                    sink.set_volume(float(volume))
            elif command in ("play_audio", "play"):
                resource = arg("resource") or arg("file") or arg("path")
                if not isinstance(resource, str) or not resource.strip():
                    raise ValueError("play_audio needs a resource (a sound under SPEAKER_SOUND_ROOTS)")
                path = self.resolve_speaker_resource(resource)
                if path is None:
                    raise ValueError(f"resource not found: {resource}")
                channel = str(arg("channel") or FILES_CHANNEL)
                for sink in sinks:
                    sink.open_channel(channel, priority=int(arg("priority", 0))).play_file(
                        path, loop=bool(arg("loop", False))
                    )
            else:
                channel = arg("channel")
                for sink in sinks:
                    sink.clear(str(channel) if channel else None)
            self._publish_speaker_status(command, "ok")
        except Exception as exc:
            logger.warning("Speaker command %s failed: %s", command, exc)
            self._publish_speaker_status(command, "error", str(exc))

    def _command_sinks(self, name: Any) -> list[SpeakerSink]:
        sinks = self._speaker_sinks or {}
        if name and str(name) in sinks:
            return [sinks[str(name)]]
        if name and len(sinks) > 1:
            raise ValueError(f"no speaker named {name!r}")
        return list(sinks.values())

    def _publish_speaker_status(self, command: str, status: str, message: str | None = None) -> None:
        payload: dict[str, Any] = {"type": command, "status": status, "source_type": "edge", "timestamp": time.time()}
        if message:
            payload["message"] = message
        self._cw.mqtt.publish(  # type: ignore[attr-defined]
            f"{self._mqtt_prefix}cyberwave/twin/{self.twin_uuid}/{command}/status",  # type: ignore[attr-defined]
            payload,
        )

    # ── Internals ────────────────────────────────────────────────────────────

    def _init_speaker_state(self) -> None:
        if self._speaker_state_ready:
            return
        self._speaker_state_ready = True
        self._speaker_sinks = {}
        self._speaker_publishers = []
        self._speaker_cue_subscriptions = []

    def _speaker_list(self) -> list[SpeakerSink]:
        return list((self._speaker_sinks or {}).values())

    def _speaker_names(self, configs: Sequence[SpeakerSinkConfig]) -> list[str]:
        if len(configs) == 1:
            return [configs[0].speaker_name or "audio"]
        names = [config.speaker_name for config in configs]
        if not all(names):
            raise self._speaker_config_error("speakers", "with several speakers, each needs a speaker_name")
        duplicates = sorted({n for n in names if n and names.count(n) > 1})
        if duplicates:
            raise self._speaker_config_error("speakers", f"speaker names must be distinct; repeated: {', '.join(duplicates)}")
        return [str(n) for n in names]

    def _set_speaker_status(self, sink: SpeakerSink, status: DeviceStatus, reason: str | None) -> None:
        if status is sink.status and status is not DeviceStatus.RETRYING:
            return
        sink.status = status
        try:
            self.on_speaker_status(sink.name, status, reason)
        except Exception:
            logger.exception("on_speaker_status failed")

    def _build_output(self, sink: SpeakerSink) -> Any:
        """The output for *sink* (override in tests)."""
        config = sink.config
        if config.kind == KIND_DEVICE:
            from ...sensor.speaker import HostSpeakerCapture

            device = config.output_device
            if isinstance(device, str) and device.lower().startswith("hw:card="):
                device = _resolve_output_device(device)
            return HostSpeakerCapture(
                sample_rate=config.rate_hz,
                channels=config.channels,
                device_index=device,  # type: ignore[arg-type]
                bit_depth=config.bit_depth,
            )
        writer: Any = _RtpSinkWriter(config) if config.kind == KIND_RTP else _PushSinkWriter(config)
        sink._writer = writer
        return _ClockedOutput(sample_rate=config.rate_hz, channels=config.channels, deliver=writer, name=sink.name)

    async def _start_speaker(self, sink: SpeakerSink) -> None:
        self._set_speaker_status(sink, DeviceStatus.STARTING, None)
        try:
            output = self._build_output(sink)
            output.set_source(sink.mixer)
            await asyncio.to_thread(output.start)
        except SpeakerConfigurationError:
            raise
        except Exception as exc:
            reason = str(exc)
            self._raise_speaker_alert(sink, reason)
            writer, sink._writer = sink._writer, None
            if writer is not None:
                writer.close()
            raise SpeakerHardwareError(f"speaker '{sink.name}' could not open: {reason}") from exc
        sink.output = output
        sink.set_volume(sink.volume)
        self._attach_playback_publisher(sink)
        self._resolve_speaker_alert(sink)
        self._set_speaker_status(sink, DeviceStatus.STREAMING, None)

    def _close_output(self, sink: SpeakerSink) -> None:
        output, sink.output = sink.output, None
        if output is not None:
            with contextlib.suppress(Exception):
                output.stop()
        writer, sink._writer = sink._writer, None
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close()

    def _attach_playback_publisher(self, sink: SpeakerSink) -> None:
        bus = self._speaker_bus
        if bus is None or sink._state_listener is not None:
            return
        self._speaker_publishers.append(_PlaybackPublisher(bus, sink))

    def _open_speaker_bus(self) -> None:
        """Use the driver's shared data bus (:func:`~cyberwave.driver.sensors.device.shared_data_bus`)."""
        if self._speaker_bus is None:
            self._speaker_bus = shared_data_bus(self)

    def _subscribe_cues(self) -> None:
        cues = dict(self.SPEAKER_CUES)
        bus = self._speaker_bus
        if not cues or self._speaker_cue_subscriptions:
            return
        if bus is None:
            logger.warning("Speaker cues need the Zenoh data bus; cues will not play")
            return
        for channel in sorted({channel for channel, _ in cues}):
            self._speaker_cue_subscriptions.append(
                bus.subscribe(channel, lambda payload, _ch=channel: self.handle_speaker_cue(_ch, payload))
            )

    def handle_speaker_cue(self, channel: str, payload: Any) -> bool:
        """Play the cue mapped to ``(channel, payload["command"])`` (deduplicated over 250 ms)."""
        if not isinstance(payload, dict) or not isinstance(payload.get("command"), str):
            return False
        command = payload["command"]
        now = time.monotonic()
        last = self._speaker_last_cue
        if last is not None and last[:2] == (channel, command) and now - last[2] < CUE_DEDUP_WINDOW_S:
            return False
        self._speaker_last_cue = (channel, command, now)
        clip = self.SPEAKER_CUES.get((channel, command))
        sinks = self._speaker_list()
        if clip is None or not sinks or not Path(clip).is_file():
            return False
        sinks[0].open_channel(CUES_CHANNEL, priority=self.SPEAKER_CUE_PRIORITY).play_file(clip)
        return True

    def _speaker_component(self, sink: SpeakerSink) -> str:
        return device_alert_component("speaker", sink.name, len(self._speaker_sinks or {}))

    def _raise_speaker_alert(self, sink: SpeakerSink, reason: str) -> None:
        try:
            self.raise_alert(  # type: ignore[attr-defined]
                create_sensor_failure_alert(
                    component=self._speaker_component(sink), sensor_name=sink.name, failure_description=reason
                )
            )
        except Exception:
            logger.debug("Could not raise speaker alert", exc_info=True)

    def _resolve_speaker_alert(self, sink: SpeakerSink) -> None:
        try:
            self.resolve_alert(self._speaker_component(sink), AlertCode.SENSOR_FAILURE)  # type: ignore[attr-defined]
        except Exception:
            logger.debug("Could not resolve speaker alert", exc_info=True)

    def _speaker_config_error(self, field: str, reason: str) -> SpeakerConfigurationError:
        try:
            self.raise_alert(  # type: ignore[attr-defined]
                create_config_error_alert(
                    component="speaker",
                    resource_type="Speaker metadata",
                    resource_id=field,
                    details={"reason": reason},
                )
            )
        except Exception:
            logger.debug("Could not raise speaker config alert", exc_info=True)
        return SpeakerConfigurationError(f"{field}: {reason}")


def _resolve_output_device(selector: str) -> int | str:
    card = selector[len("hw:card=") :].split(",", 1)[0]
    try:
        import sounddevice as sd  # type: ignore[import-not-found,import-untyped,unused-ignore]

        devices = sd.query_devices()
    except Exception:
        return card
    for index, device in enumerate(devices):
        if card.lower() in str(device.get("name", "")).lower() and device.get("max_output_channels", 0) > 0:
            return index
    raise SpeakerHardwareError(f"no output device matches {selector!r}")


class BaseSpeakerDriver(SpeakerMixin, BaseDriver):
    """A complete speaker driver: subclass it, call :meth:`main`.

    Registers no driver schema on the twin, so it can replace the
    ``generic-speaker`` driver on an existing twin.
    """

    auto_register_interface = False

    @property
    def registry_id(self) -> str:
        key = type(self)._class_registry_id()
        if key:
            return key
        asset = load_twin_json().get("asset") or {}
        return str(asset.get("registry_id") or speaker_asset_key_from_env())

    @classmethod
    def create(cls) -> BaseSpeakerDriver:
        return cls()

    async def on_configure(self) -> None:
        self.configure_speakers()

    async def on_connect_to_device(self) -> None:
        """The speakers open in :meth:`on_activate`."""

    async def on_register_callbacks(self) -> None:
        await self.register_speaker_commands_async()

    async def on_activate(self) -> None:
        await self.start_speakers_async()

    async def on_shutdown(self) -> None:
        await self.stop_speakers_async()

    @classmethod
    def main(cls) -> None:
        """Process entrypoint: exits 66 when no speaker can open, ``1`` on any other failure."""
        _run_main(cls, (SpeakerHardwareError,), "speaker")


__all__ = [
    "AudioChannel",
    "BaseSpeakerDriver",
    "SpeakerMixin",
    "SpeakerSink",
]
