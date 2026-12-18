"""Microphones on :class:`~cyberwave.driver.BaseDriver`: open, stream, recover, publish, tap.

:class:`MicrophoneMixin` runs every microphone a driver has, each on its own,
the way :class:`~cyberwave.driver.CameraStreamMixin` runs cameras:

- **Sources**: one :class:`~cyberwave.driver.sensors.audio_source.MicrophoneSourceConfig`
  per microphone (:attr:`~MicrophoneMixin.MICROPHONES`), or a single one from
  :attr:`~MicrophoneMixin.MICROPHONE_SOURCE` or twin metadata (the
  ``generic-microphone`` driver's keys).
- **Opus, once**: every microphone becomes Opus exactly once. A source that
  already delivers Opus (RTP, RTSP with ``codec="opus"``,
  :meth:`~MicrophoneMixin.push_opus`, another twin's ``audio_opus`` channel)
  is **forwarded**, never decoded or re-encoded. Any other source is captured
  or decoded to PCM and encoded here, once, only while something takes Opus.
- **WebRTC**: one audio uplink per microphone, carrying those Opus packets as
  ``av.Packet``s through aiortc's ``OpusEncoder.pack()`` (the media service
  takes Opus only).
- **Zenoh**: the same Opus packets on ``audio_opus/<sensor>`` (the preferred
  channel: see :mod:`cyberwave.sensor.opus_frames`), and PCM16 on
  ``audio/<sensor>`` for existing consumers. Each is published only while
  something subscribes to it.
- **PCM**: for taps (:meth:`MicrophoneStream.subscribe`), ``audio/<sensor>``
  subscribers and :meth:`~MicrophoneMixin.on_microphone_chunk`. An Opus
  source is decoded only while one of those is active.
- **Isolation**: a microphone that fails to open is retried with backoff,
  raises its own alert (component ``microphone/<name>``, or ``microphone``
  for a driver's only one) and reports through
  :meth:`~MicrophoneMixin.on_microphone_status`; the driver and the other
  devices keep running. A configuration error (e.g. an RTP payload type that
  is not the configured ``codec=``) marks it ``failed`` instead.
- **Mute**: :meth:`~MicrophoneMixin.set_microphone_muted` and the ``mute`` /
  ``unmute`` commands close the capture or socket; nothing is read while muted.
- **Commands** in their own MQTT subscriber slots: ``start_audio`` /
  ``stop_audio`` (the WebRTC uplink), ``mute`` / ``unmute``,
  ``start_recording`` / ``stop_recording`` (when recording commands are on).

:class:`BaseMicrophoneDriver` wires it into every lifecycle hook, so a complete
driver is::

    from cyberwave.driver import BaseMicrophoneDriver

    class MyMicrophoneDriver(BaseMicrophoneDriver):
        pass

    if __name__ == "__main__":
        MyMicrophoneDriver.main()
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np

from ...sensor.audio_resample import AudioResampler
from ...sensor.gst_sources import redact_credentials
from ..base import BaseDriver
from ..cloud.alerts import AlertCode, create_config_error_alert, create_sensor_failure_alert
from ..transports.zenoh_publisher import ZenohPublisherMixin
from .audio import AudioStreamMixin
from .audio_source import (
    KIND_DEVICE,
    KIND_PUSH,
    KIND_RTP,
    KIND_RTSP,
    KIND_ZENOH,
    MicrophoneConfigurationError,
    MicrophoneHardwareError,
    MicrophoneSourceConfig,
    asset_key_from_env,
    build_audio_channel,
    zenoh_channel_segment,
)
from .camera_source import load_twin_json
from .device import (
    HARDWARE_CONNECTION_EXIT_CODE,
    MAX_RETRY_DELAY_S,
    DeviceStatus,
    Subscription,
    device_alert_component,
    shared_data_bus,
)

logger = logging.getLogger(__name__)

UPLINK_RATE_HZ = 48_000
_MIC_COMMANDS_KEY = "microphone_commands"
_MIC_COMMANDS = ("mute", "unmute", "start_recording", "stop_recording")

#: A tap callback: one chunk of s16 PCM shaped ``(samples, channels)``, read-only.
TapCallback = Callable[[np.ndarray], None]


def _as_frames(pcm: Any, channels: int) -> np.ndarray:
    """``bytes`` or an int16 array -> ``(samples, channels)`` int16."""
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        array = np.frombuffer(bytes(pcm)[: len(pcm) - len(pcm) % (2 * channels)], dtype=np.int16)
    else:
        array = np.asarray(pcm)
        if array.dtype != np.int16:
            array = array.astype(np.int16)
    return array.reshape(-1, channels)


def _command_sensor(payload: Mapping[str, Any]) -> str | None:
    data = payload.get("data")
    sensor = data.get("sensor") if isinstance(data, dict) else None
    sensor = sensor or payload.get("sensor")
    return str(sensor) if sensor else None


# ── Buffers ──────────────────────────────────────────────────────────────────


class _TapHub:
    """In-process taps, grouped by format: each format is resampled once and shared."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._taps: dict[tuple[int, int], dict[int, TapCallback]] = {}
        self._resamplers: dict[tuple[int, int], tuple[tuple[int, int], AudioResampler]] = {}
        self._next_id = 0

    @property
    def active(self) -> bool:
        with self._lock:
            return any(self._taps.values())

    @property
    def formats(self) -> list[tuple[int, int]]:
        with self._lock:
            return [fmt for fmt, taps in self._taps.items() if taps]

    def add(self, callback: TapCallback, rate_hz: int, channels: int) -> int:
        with self._lock:
            tap_id = self._next_id
            self._next_id += 1
            self._taps.setdefault((rate_hz, channels), {})[tap_id] = callback
            return tap_id

    def remove(self, tap_id: int) -> None:
        with self._lock:
            for fmt, taps in list(self._taps.items()):
                if taps.pop(tap_id, None) is not None and not taps:
                    del self._taps[fmt]
                    self._resamplers.pop(fmt, None)

    def deliver(self, pcm: np.ndarray, rate_hz: int, channels: int) -> None:
        with self._lock:
            groups = [(fmt, list(taps.values())) for fmt, taps in self._taps.items() if taps]
        for fmt, callbacks in groups:
            out = self._convert(pcm, (rate_hz, channels), fmt)
            if out.size == 0:
                continue
            out.setflags(write=False)
            for callback in callbacks:
                try:
                    callback(out)
                except Exception:
                    logger.exception("Microphone tap callback failed")

    def _convert(self, pcm: np.ndarray, source: tuple[int, int], target: tuple[int, int]) -> np.ndarray:
        if source == target:
            return pcm.copy() if pcm.flags.writeable else pcm
        with self._lock:
            entry = self._resamplers.get(target)
            if entry is None or entry[0] != source:
                entry = (
                    source,
                    AudioResampler(
                        input_sample_rate=source[0],
                        input_channels=source[1],
                        output_sample_rate=target[0],
                        output_channels=target[1],
                    ),
                )
                self._resamplers[target] = entry
        return entry[1].resample(pcm)


class _ZenohAudioPublisher:
    """Publish one audio channel on the Zenoh bus from a dedicated thread, in order.

    Publishes only while a subscriber matches the channel
    (``DataBus.on_subscribers_changed``), so nothing is decoded or encoded for
    nobody. When the bus cannot report subscribers it publishes always, as the
    ``generic-microphone`` driver does.
    """

    def __init__(
        self,
        bus: Any,
        channel: str,
        *,
        metadata: dict[str, Any],
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.bus = bus
        self.channel = channel
        self.metadata: dict[str, Any] | None = dict(metadata)
        self.dropped = 0
        self.published = 0
        self.failures = 0
        #: A subscriber matches the channel (or presence is unknown).
        self.active = True
        #: Presence is reported by the bus; ``False`` means "always publish".
        self.gated = False
        self._on_change = on_change
        self._presence: Any = None
        self._watch_subscribers()
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=100)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"zenoh-{channel}", daemon=True)
        self._thread.start()

    def _watch_subscribers(self) -> None:
        has, watch = getattr(self.bus, "has_subscribers", None), getattr(self.bus, "on_subscribers_changed", None)
        if not (callable(has) and callable(watch)):
            logger.info("[ZENOH] %s: the bus cannot report subscribers; publishing always", self.channel)
            return
        try:
            # Watch first, then read: a subscriber arriving in between is not missed.
            self._presence = watch(self.channel, self._on_presence)
            state = has(self.channel)
        except Exception as exc:  # NotImplementedError, or a transport error
            logger.info("[ZENOH] %s: subscriber presence unavailable (%s); publishing always", self.channel, exc)
            self._close_presence()
            return
        if state is None:
            logger.info("[ZENOH] %s: subscriber presence unknown; publishing always", self.channel)
            self._close_presence()
            return
        self.gated = True
        self.active = bool(state)

    def _on_presence(self, matching: bool) -> None:
        # Runs on a transport thread: set the flag, let the audio thread act on it.
        self.active = bool(matching)
        if self._on_change is not None:
            self._on_change()

    def _close_presence(self) -> None:
        presence, self._presence = self._presence, None
        if presence is not None:
            with contextlib.suppress(Exception):
                presence.close()

    def put(self, sample: Any) -> None:
        if not self.active:
            return
        try:
            self._queue.put_nowait(sample)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sample = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.bus.publish(self.channel, sample, metadata=self.metadata)
                self.metadata = None  # bound on the first publish
                self.published += 1
                self.failures = 0
            except Exception as exc:
                # Once per run of failures: a closed session (shutdown) would
                # otherwise log every 20 ms.
                if self.failures == 0:
                    logger.warning("[ZENOH] audio publish failed on %s: %s", self.channel, exc)
                self.failures += 1

    def close(self) -> None:
        self._close_presence()
        self._stop.set()
        self._thread.join(timeout=2.0)


# ── Inputs ───────────────────────────────────────────────────────────────────


class _Input:
    """One open source. ``open`` raises :class:`MicrophoneHardwareError` (retried)
    or :class:`MicrophoneConfigurationError` (not retried)."""

    def __init__(self, stream: MicrophoneStream) -> None:
        self.stream = stream

    def open(self) -> None: ...

    def close(self) -> None: ...

    def healthy(self) -> bool:
        return True


def resolve_input_device(selector: int | str | None) -> int | str | None:
    """Map an ALSA ``hw:CARD=<name>[,DEV=n]`` selector to a PortAudio input index.

    PortAudio names inputs like ``"ReSpeaker 4 Mic Array (UAC1.0): USB Audio (hw:2,0)"``;
    a card name matches the first input whose name contains it. Other values
    pass through (indices, and names PortAudio matches itself).
    """
    if not isinstance(selector, str):
        return selector
    card = selector
    if card.lower().startswith("hw:card="):
        card = card[len("hw:card=") :].split(",", 1)[0]
    elif card.lower().startswith(("hw:", "plughw:")):
        return selector
    try:
        import sounddevice as sd  # type: ignore[import-not-found,import-untyped,unused-ignore]

        devices = sd.query_devices()
    except Exception:
        return card
    for index, device in enumerate(devices):
        if card.lower() in str(device.get("name", "")).lower() and device.get("max_input_channels", 0) > 0:
            return index
    raise MicrophoneHardwareError(f"no input device matches {selector!r}")


class _DeviceInput(_Input):
    """ALSA/PortAudio capture. The PortAudio callback only queues the chunk;
    resampling, encoding and taps run on this input's reader thread."""

    def __init__(self, stream: MicrophoneStream) -> None:
        super().__init__(stream)
        self.capture: Any = None
        self._reader: threading.Thread | None = None
        self._stop = threading.Event()

    def open(self) -> None:
        from ...sensor.microphone import HostMicrophoneCapture

        config = self.stream.config
        device = resolve_input_device(config.input_device)
        capture = HostMicrophoneCapture(
            sample_rate=config.rate_hz,
            channels=config.channels,
            device_index=device,  # type: ignore[arg-type]  # PortAudio also takes a name
        )
        try:
            capture.start()
        except Exception as exc:
            raise MicrophoneHardwareError(
                f"could not open audio input {config.input_device if config.input_device is not None else 'default'!r}: {exc}"
            ) from exc
        self.capture = capture
        self._stop.clear()
        self._reader = threading.Thread(target=self._read, args=(capture,), name=f"mic-{self.stream.name}", daemon=True)
        self._reader.start()

    def _read(self, capture: Any) -> None:
        channels = self.stream.config.channels
        while not self._stop.is_set():
            chunk = capture.get_audio(timeout=0.1)
            if chunk:
                try:
                    self.stream._on_pcm(_as_frames(chunk, channels))
                except Exception:
                    logger.exception("Microphone '%s': processing a chunk failed", self.stream.name)

    def close(self) -> None:
        self._stop.set()
        reader, self._reader = self._reader, None
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1.0)
        capture, self.capture = self.capture, None
        if capture is not None:
            capture.stop()

    def healthy(self) -> bool:
        stream = getattr(self.capture, "_stream", None)
        reader = self._reader
        return stream is not None and bool(getattr(stream, "active", True)) and reader is not None and reader.is_alive()


class _RtpInput(_Input):
    def __init__(self, stream: MicrophoneStream) -> None:
        super().__init__(stream)
        self.receiver: Any = None

    def open(self) -> None:
        from ...sensor.rtp_audio import UdpAudioRtpReceiver

        config = self.stream.config
        host, port = config.rtp_address
        receiver = UdpAudioRtpReceiver(
            host,
            port,
            codec=config.codec,
            on_payload=self._on_payload,
            on_error=self.stream._on_config_error,
            payload_type=config.payload_type,
            reorder_window=config.reorder_window,
            allowed_source=config.allowed_source,
            interface=config.interface,
        )
        try:
            receiver.start()
        except OSError as exc:
            raise MicrophoneHardwareError(f"could not listen on udp://{host}:{port}: {exc}") from exc
        self.receiver = receiver

    def _on_payload(self, payload: Any) -> None:
        from ...sensor.rtp_audio import decode_pcm, opus_packet_samples

        stream = self.stream
        config = stream.config
        if config.codec == "opus":
            try:
                duration = opus_packet_samples(payload.payload)
            except ValueError:
                stream.invalid_packets += 1
                return
            # RFC 7587: the RTP clock is 48 kHz, so the timestamp is the pts.
            stream._on_opus(payload.payload, payload.timestamp, duration)
        else:
            pcm = decode_pcm(config.codec, payload.payload)
            stream._on_pcm(_as_frames(pcm, config.channels))

    def close(self) -> None:
        receiver, self.receiver = self.receiver, None
        if receiver is not None:
            receiver.stop()

    def stats(self) -> Any:
        receiver = self.receiver
        return receiver.stats() if receiver is not None else None


class _RtspInput(_Input):
    def __init__(self, stream: MicrophoneStream) -> None:
        super().__init__(stream)
        self.source: Any = None

    def open(self) -> None:
        from ...sensor.audio_gstreamer import GstAudioSource
        from ...sensor.gst_sources import audio_source_for_url

        config = self.stream.config
        description, forwarded = audio_source_for_url(
            config.url or "",
            codec=config.codec,
            latency_ms=config.latency_ms,
            rate_hz=config.rate_hz,
            channels=config.channels,
        )
        source = GstAudioSource(
            description,
            forwarded=forwarded,
            on_opus=self.stream._on_opus,
            on_pcm=lambda pcm: self.stream._on_pcm(_as_frames(pcm, config.channels)),
        )
        try:
            source.start()
        except ImportError as exc:
            raise MicrophoneConfigurationError(str(exc)) from exc
        except Exception as exc:
            raise MicrophoneHardwareError(redact_credentials(str(exc))) from exc
        self.source = source

    def close(self) -> None:
        source, self.source = self.source, None
        if source is not None:
            source.stop()


class _ZenohInput(_Input):
    """Another twin's microphone: its Opus channel (forwarded, by default) or its PCM channel."""

    def __init__(self, stream: MicrophoneStream, bus_factory: Callable[[], Any]) -> None:
        super().__init__(stream)
        self._bus_factory = bus_factory
        self.subscription: Any = None

    def open(self) -> None:
        from ...sensor.opus_frames import opus_channel_for, unpack_opus_frame

        config = self.stream.config
        bus = self._bus_factory()
        if bus is None:
            raise MicrophoneConfigurationError(
                "a Zenoh microphone source needs the Zenoh data bus: set "
                "CYBERWAVE_DATA_BACKEND=zenoh and install cyberwave[zenoh]"
            )
        pcm_channel = f"audio/{zenoh_channel_segment(config.sensor or 'audio')}"
        stream = self.stream

        if config.codec == "opus":
            channel = opus_channel_for(pcm_channel)

            def _on_sample(payload: Any) -> None:
                if not isinstance(payload, (bytes, bytearray)):
                    return
                try:
                    frame = unpack_opus_frame(payload)
                except ValueError:
                    stream.invalid_packets += 1
                    return
                stream._on_opus(frame.packet, frame.pts, frame.duration)

        else:
            channel = pcm_channel

            def _on_sample(payload: Any) -> None:
                if isinstance(payload, (bytes, bytearray, np.ndarray)):
                    stream._on_pcm(_as_frames(payload, config.channels))

        try:
            self.subscription = bus.subscribe(channel, _on_sample, policy="fifo", twin_uuid=config.twin_uuid)
        except Exception as exc:
            raise MicrophoneHardwareError(f"could not subscribe to {channel}: {exc}") from exc

    def close(self) -> None:
        subscription, self.subscription = self.subscription, None
        if subscription is not None:
            with contextlib.suppress(Exception):
                subscription.close()


# ── Per-microphone object ────────────────────────────────────────────────────


class MicrophoneStream:
    """One microphone of a driver: its source, uplink, taps and state.

    Read it from :attr:`MicrophoneMixin.microphones`; the mixin owns its lifecycle.
    """

    def __init__(self, name: str, config: MicrophoneSourceConfig, *, zenoh_channel: str) -> None:
        from ...sensor.opus_frames import opus_channel_for

        #: Sensor name: the WebRTC ``sensor``.
        self.name = name
        self.config = config
        #: Zenoh channel of this microphone's PCM16 (for existing consumers).
        self.zenoh_channel = zenoh_channel
        #: Zenoh channel of this microphone's Opus packets (the preferred one).
        self.opus_channel = opus_channel_for(zenoh_channel)
        self.status = DeviceStatus.STOPPED
        #: Muted: the capture or socket is closed.
        self.muted = False
        #: The WebRTC uplink streamer, or ``None``.
        self.streamer: Any = None
        #: ``start_audio`` / ``stop_audio`` override of ``config.webrtc``
        #: (``None``: follow the config). Survives the source reopening.
        self.uplink_wanted: bool | None = None
        #: The last fatal configuration error, if the microphone failed.
        self.error: str | None = None
        #: Counters (read them, or :meth:`stats`).
        self.opus_packets = 0
        self.pcm_chunks = 0
        self.decoded_packets = 0
        self.encoded_packets = 0
        self.invalid_packets = 0
        #: ``time.time()`` of the last audio that arrived.
        self.last_audio_time: float | None = None

        self._input: _Input | None = None
        self._track: Any = None
        self._hub = _TapHub()
        self._decoder: Any = None
        self._decoder_lock = threading.Lock()
        # PCM sources: encoded to Opus once, only while Opus is needed.
        self._encoder: Any = None
        self._encode_resampler: AudioResampler | None = None
        self._encode_lock = threading.Lock()
        self._encode_pts = 0
        self._encode_last: float | None = None
        self._pcm_publisher: _ZenohAudioPublisher | None = None
        self._opus_publisher: _ZenohAudioPublisher | None = None
        self._branch_dirty = False
        self._chunk_hook: Callable[[np.ndarray], None] | None = None
        self._config_error: MicrophoneConfigurationError | None = None
        self._run_task: asyncio.Task[None] | None = None
        self._push_lock = threading.Lock()
        self._push_pts = 0
        self._push_anchor: tuple[float, int] | None = None

    # ── Public ───────────────────────────────────────────────────────────────

    @property
    def forwarded(self) -> bool:
        """The source delivers Opus, which is forwarded as-is (else PCM, encoded once here)."""
        return self.config.forwarded

    @property
    def sample_rate(self) -> int:
        """Rate of the PCM this microphone produces (48000 for Opus sources)."""
        return 48_000 if self.forwarded else self.config.rate_hz

    @property
    def channels(self) -> int:
        return self.config.uplink_channels if self.forwarded else self.config.channels

    @property
    def decoding(self) -> bool:
        """Opus is being decoded for PCM consumers (only ever for Opus sources)."""
        return self._decoder is not None

    @property
    def encoding(self) -> bool:
        """PCM is being encoded to Opus for the uplink or the Opus channel (only ever for PCM sources)."""
        return self._encoder is not None

    def subscribe(self, callback: TapCallback, *, rate_hz: int = 16_000, channels: int = 1) -> Subscription:
        """Receive this microphone's audio as s16 PCM ``(samples, channels)`` at *rate_hz*.

        Each distinct format is resampled once and shared by every tap that
        asked for it. The array is read-only; copy it to keep it. The callback
        runs on the capture or socket thread and must not block. For a
        forwarded source the first tap starts decoding and the last
        :meth:`Subscription.close` stops it.
        """
        if rate_hz <= 0 or channels not in (1, 2):
            raise ValueError("taps take rate_hz > 0 and channels 1 or 2")
        tap_id = self._hub.add(callback, int(rate_hz), int(channels))
        self._update_branch()

        def _close() -> None:
            self._hub.remove(tap_id)
            self._update_branch()

        return Subscription(_close)

    def stats(self) -> dict[str, Any]:
        """Counters for logs and health: packets, chunks, decoding state, RTP stats."""
        out: dict[str, Any] = {
            "status": self.status.value,
            "muted": self.muted,
            "forwarded": self.forwarded,
            "decoding": self.decoding,
            "encoding": self.encoding,
            "opus_packets": self.opus_packets,
            "pcm_chunks": self.pcm_chunks,
            "decoded_packets": self.decoded_packets,
            "encoded_packets": self.encoded_packets,
            "invalid_packets": self.invalid_packets,
            "tap_formats": self._hub.formats,
            "zenoh_pcm_subscribed": self._pcm_publisher is not None and self._pcm_publisher.active,
            "zenoh_opus_subscribed": self._opus_publisher is not None and self._opus_publisher.active,
        }
        track = self._track
        if track is not None:
            out["uplink_forwarded"] = getattr(track, "forwarded", None)
            out["uplink_dropped"] = getattr(track, "dropped", None)
        if isinstance(self._input, _RtpInput):
            rtp = self._input.stats()
            if rtp is not None:
                out["rtp"] = dict(rtp.__dict__)
        return out

    def __repr__(self) -> str:
        return f"MicrophoneStream({self.name!r}, {self.config.describe()}, {self.status.value})"

    # ── Data path (any thread) ───────────────────────────────────────────────

    def _pcm_needed(self) -> bool:
        publisher = self._pcm_publisher
        zenoh = publisher is not None and publisher.active
        return self._hub.active or zenoh or self._chunk_hook is not None

    def _opus_needed(self) -> bool:
        track, publisher = self._track, self._opus_publisher
        uplink = track is not None and not track.closed  # a closed track takes nothing
        return uplink or (publisher is not None and publisher.active)

    def _on_consumers_changed(self) -> None:
        """A Zenoh subscriber came or went (transport thread): re-check on the next packet."""
        self._branch_dirty = True

    def _update_branch(self) -> None:
        """Start or stop decoding source Opus to follow the PCM consumers."""
        if not self.forwarded:
            return
        with self._decoder_lock:
            active = self._pcm_needed()
            if active and self._decoder is None:
                try:
                    from ...sensor.audio_passthrough import OpusPacketDecoder

                    self._decoder = OpusPacketDecoder(channels=self.channels)
                    logger.info("Microphone '%s': decoding Opus for PCM consumers", self.name)
                except Exception:
                    logger.exception("Microphone '%s': no Opus decoder for taps", self.name)
            elif not active and self._decoder is not None:
                self._decoder = None
                logger.info("Microphone '%s': no PCM consumer left; stopped decoding", self.name)

    def _emit_opus(self, packet: bytes, pts: int, duration: int) -> None:
        """One Opus packet to everyone who takes Opus: the WebRTC uplink and ``audio_opus/<sensor>``."""
        track = self._track
        if track is not None:
            track.feed(packet, pts, duration)
        publisher = self._opus_publisher
        if publisher is not None and publisher.active:
            from ...sensor.opus_frames import pack_opus_frame

            publisher.put(pack_opus_frame(packet, pts, duration))

    def _on_opus(self, payload: bytes, pts: int, duration: int) -> None:
        """One source Opus packet (*pts*, *duration*: 48 kHz samples): forwarded, decoded only for PCM consumers."""
        if self.muted:
            return
        if self._branch_dirty:
            self._branch_dirty = False
            self._update_branch()
        self.opus_packets += 1
        self.last_audio_time = time.time()
        self._emit_opus(payload, pts, duration)
        decoder = self._decoder
        if decoder is None:
            return
        try:
            pcm = decoder.decode(payload, pts)
        except Exception:
            self.invalid_packets += 1
            logger.debug("Opus decode failed on microphone '%s'", self.name, exc_info=True)
            return
        self.decoded_packets += 1
        if pcm.size:
            self._fanout(pcm, 48_000, self.channels)

    def _on_pcm(self, pcm: np.ndarray) -> None:
        """One chunk of source PCM: encoded to Opus once (only while Opus is needed), fanned out as PCM."""
        if self.muted or pcm.size == 0:
            return
        config = self.config
        pcm = _as_frames(pcm, config.channels)
        self.pcm_chunks += 1
        self.last_audio_time = time.time()
        self._encode(pcm)
        self._fanout(pcm, config.rate_hz, config.channels)

    def _encode(self, pcm: np.ndarray) -> None:
        if not self._opus_needed():
            if self._encoder is not None:
                with self._encode_lock:
                    self._encoder = self._encode_resampler = None
                logger.info("Microphone '%s': no Opus consumer left; stopped encoding", self.name)
            return
        config = self.config
        with self._encode_lock:
            if self._encoder is None:
                from ...sensor.audio_passthrough import OpusChunkEncoder

                self._encoder = OpusChunkEncoder(channels=config.uplink_channels)
                self._encode_resampler = AudioResampler(
                    input_sample_rate=config.rate_hz,
                    input_channels=config.channels,
                    output_sample_rate=UPLINK_RATE_HZ,
                    output_channels=config.uplink_channels,
                )
                logger.info("Microphone '%s': encoding to Opus", self.name)
            now = time.monotonic()
            if self._encode_last is not None and now - self._encode_last > 0.2:
                # The source paused (or encoding restarted): keep the timestamps on the clock.
                self._encode_pts += round((now - self._encode_last) * UPLINK_RATE_HZ)
            self._encode_last = now
            assert self._encode_resampler is not None
            packets = self._encoder.encode(self._encode_resampler.resample(pcm))
            emitted = []
            for packet in packets:
                emitted.append((packet, self._encode_pts))
                self._encode_pts += 960
        self.encoded_packets += len(emitted)
        for packet, pts in emitted:
            self._emit_opus(packet, pts, 960)

    def _fanout(self, pcm: np.ndarray, rate_hz: int, channels: int) -> None:
        publisher = self._pcm_publisher
        if publisher is not None:
            publisher.put(pcm)
        hook = self._chunk_hook
        if hook is not None:
            try:
                hook(pcm)
            except Exception:
                logger.exception("on_microphone_chunk failed")
        self._hub.deliver(pcm, rate_hz, channels)

    def _on_config_error(self, exc: Exception) -> None:
        self._config_error = MicrophoneConfigurationError(str(exc))

    def _push_opus(self, packet: bytes, capture_time: float | None) -> bool:
        from ...sensor.rtp_audio import opus_packet_samples

        try:
            duration = opus_packet_samples(packet)
        except ValueError:
            self.invalid_packets += 1
            return False
        with self._push_lock:
            pts = self._push_pts
            if capture_time is not None:
                anchor = self._push_anchor
                if anchor is None:
                    self._push_anchor = (capture_time, pts)
                else:
                    # A pause in the source (DTX, a muted robot) shows as a gap
                    # in the timestamps, which the receiver conceals.
                    by_clock = anchor[1] + round((capture_time - anchor[0]) * 48_000)
                    if by_clock > pts + 2 * duration:
                        pts = by_clock
            self._push_pts = pts + duration
        self._on_opus(bytes(packet), pts, duration)
        return True

    # ── Uplink ───────────────────────────────────────────────────────────────

    def _make_track(self, streamer: Any = None) -> Any:
        """The uplink track: always Opus packets (the source's own, or encoded once here).

        It is fed only while *streamer* is still this microphone's uplink: a
        negotiation that was under way when the uplink stopped builds a track
        nobody feeds.
        """
        from ...sensor.audio_passthrough import OpusPassthroughTrack

        track = OpusPassthroughTrack(channels=self.config.uplink_channels)
        if streamer is None or streamer is self.streamer:
            self._track = track
        return track


def _uplink_streamer_class() -> type:
    from ...sensor.microphone import BaseAudioStreamer

    class _UplinkStreamer(BaseAudioStreamer):  # type: ignore[misc,valid-type]
        """WebRTC uplink whose track comes from the microphone stream."""

        def __init__(self, client: Any, stream: MicrophoneStream, **kwargs: Any) -> None:
            super().__init__(client, **kwargs)
            self._mic_stream = stream

        def initialize_track(self) -> Any:
            return self._mic_stream._make_track(self)

    return _UplinkStreamer


# ── Mixin ────────────────────────────────────────────────────────────────────


class MicrophoneMixin(AudioStreamMixin, ZenohPublisherMixin):
    """Open a driver's microphones, stream each over WebRTC, recover them, publish and tap their audio.

    Compose it with any :class:`~cyberwave.driver.BaseDriver` and it runs
    itself: once the driver is ACTIVE, :meth:`on_start_monitoring` configures
    the microphones, subscribes the commands, opens every source and keeps
    each one up until shutdown, alongside the base class's own monitoring::

        class DoorStation(MicrophoneMixin, BaseDriver):
            # Opus over RTP, forwarded to the platform without decoding.
            MICROPHONE_SOURCE = MicrophoneSourceConfig.from_url(
                "rtp://0.0.0.0:5004", mic_name="intercom"
            )

    Several microphones go in :attr:`MICROPHONES`, each with a distinct
    ``mic_name``; without either attribute the one microphone comes from twin
    metadata. :class:`BaseMicrophoneDriver` calls the same steps from the
    lifecycle hooks, so a missing microphone fails the driver before ACTIVE:
    :meth:`configure_microphones`, :meth:`start_microphones_async`,
    :meth:`stop_microphones_async`. All are idempotent.
    """

    #: Every microphone of the driver, each with a distinct ``mic_name``.
    MICROPHONES: Sequence[MicrophoneSourceConfig] = ()
    #: The driver's single microphone; ``None`` resolves it from twin metadata.
    MICROPHONE_SOURCE: MicrophoneSourceConfig | None = None
    #: First retry delay when a microphone does not start (doubles, max 60 s).
    MICROPHONE_START_RETRY_S: float = 5.0
    #: How often a running microphone is checked (device gone, config error).
    MICROPHONE_HEALTH_CHECK_S: float = 1.0
    #: Stopping the audio must not mark a robot driver inactive.
    AUDIO_COMMANDS_DRIVE_LIFECYCLE = False

    _microphone_streams: dict[str, MicrophoneStream] | None = None
    _microphone_state_ready: bool = False
    _microphone_commands_registered: bool = False
    _microphone_bus: Any = None
    _microphones_running: bool = False

    # ── Hooks ────────────────────────────────────────────────────────────────

    def microphone_sources(self) -> list[MicrophoneSourceConfig]:
        """Every microphone to open: :attr:`MICROPHONES`, else :meth:`microphone_source_config`."""
        if self.MICROPHONES:
            return list(self.MICROPHONES)
        return [self.microphone_source_config()]

    def microphone_source_config(self) -> MicrophoneSourceConfig:
        """The single microphone: :attr:`MICROPHONE_SOURCE`, else twin metadata."""
        declared = self.MICROPHONE_SOURCE
        if declared is not None:
            return declared
        return MicrophoneSourceConfig.from_env()

    def on_microphone_chunk(self, pcm: np.ndarray, mic: str) -> None:
        """Every chunk of *mic*'s PCM, ``(samples, channels)`` s16 at its rate. Default: unused.

        Overriding it keeps the decoded branch on for forwarded sources (a tap
        that never closes). Runs on the capture thread; do not block.
        """

    def on_microphone_status(self, mic: str, status: DeviceStatus, reason: str | None) -> None:
        """Called whenever *mic* changes state; *reason* explains ``retrying`` / ``failed``."""

    # ── Accessors ────────────────────────────────────────────────────────────

    @property
    def microphones(self) -> Mapping[str, MicrophoneStream]:
        """The driver's microphones by sensor name, in declaration order (empty before configuring)."""
        return MappingProxyType(self._microphone_streams or {})

    def push_opus(self, packet: bytes, *, mic: str | None = None, capture_time: float | None = None) -> bool:
        """Forward one Opus packet of a push microphone (``codec="opus"``). Any thread, never blocks.

        The packet reaches WebRTC unchanged. *capture_time* (``time.time()``)
        turns a pause in the source into a timestamp gap. Returns ``False``
        while the microphone is muted, or for a malformed packet.
        """
        stream = self._push_target(mic, "opus")
        if stream is None or stream.muted:
            return False
        return stream._push_opus(packet, capture_time)

    def push_audio(self, pcm: bytes | np.ndarray, *, mic: str | None = None) -> bool:
        """Feed s16 PCM to a push microphone (``codec="pcm"``) at its ``rate_hz``. Any thread.

        It is resampled and encoded to Opus once. Returns ``False`` while muted.
        """
        stream = self._push_target(mic, "pcm")
        if stream is None or stream.muted:
            return False
        stream._on_pcm(_as_frames(pcm, stream.config.channels))
        return True

    def set_microphone_muted(self, muted: bool, *, mic: str | None = None) -> None:
        """Mute (close the capture or socket) or unmute one microphone, or all of them."""
        streams = self._microphone_streams or {}
        if mic is not None and mic not in streams:
            raise ValueError(f"no microphone named {mic!r}; microphones: {', '.join(streams)}")
        targets = [streams[mic]] if mic is not None else list(streams.values())
        for stream in targets:
            if stream.muted == muted:
                continue
            stream.muted = muted
            if muted:
                self._close_input(stream)
                logger.info("Microphone '%s' muted: source closed", stream.name)
            else:
                logger.info("Microphone '%s' unmuted", stream.name)
                # The monitor loop reopens it (with retry).

    # ── Lifecycle helpers ────────────────────────────────────────────────────

    def configure_microphones(self) -> list[MicrophoneSourceConfig]:
        """Resolve every microphone source. Call from ``on_configure``."""
        self._init_microphone_state()
        if self._microphone_streams:
            return [stream.config for stream in self._microphone_streams.values()]
        try:
            configs = self.microphone_sources()
        except MicrophoneConfigurationError as exc:
            raise self._microphone_config_error("microphone_source", str(exc)) from exc
        if not configs:
            raise self._microphone_config_error("microphones", "the driver declares no microphone")
        names = self._microphone_names(configs)
        streams: dict[str, MicrophoneStream] = {}
        for name, config in zip(names, configs):
            channel = config.zenoh_channel or build_audio_channel(config.sensor_id or name)
            stream = MicrophoneStream(name, config.with_name(name), zenoh_channel=channel)
            if type(self).on_microphone_chunk is not MicrophoneMixin.on_microphone_chunk:
                stream._chunk_hook = lambda pcm, _name=name: self.on_microphone_chunk(pcm, _name)
            streams[name] = stream
            logger.info("Microphone '%s': %s (Zenoh %s)", name, stream.config.describe(), channel)
        self._microphone_streams = streams
        return [stream.config for stream in streams.values()]

    async def start_microphones_async(self) -> None:
        """Open the data bus and every microphone. Call from ``on_activate``.

        Microphones that fail are left to the retry in :meth:`on_start_monitoring`;
        when none starts, the first failure is raised.
        """
        self._init_microphone_state()
        if not self._microphone_streams:
            self.configure_microphones()
        self._open_microphone_bus()
        failures: list[tuple[MicrophoneStream, Exception]] = []
        streams = self._microphone_list()
        for stream in streams:
            if stream._input is not None or stream.status is DeviceStatus.FAILED:
                continue
            try:
                await self._start_microphone(stream)
            except (MicrophoneHardwareError, MicrophoneConfigurationError) as exc:
                failures.append((stream, exc))
        none_started = len(failures) == len(streams)
        for stream, error in failures:
            if isinstance(error, MicrophoneConfigurationError):
                self._fail_microphone(stream, error)
            else:
                status = DeviceStatus.FAILED if none_started else DeviceStatus.RETRYING
                self._set_microphone_status(stream, status, redact_credentials(str(error)))
        if failures and none_started:
            raise failures[0][1]

    async def on_start_monitoring(self) -> None:
        """Run the microphones for the driver's ACTIVE phase, next to the base monitoring."""
        await self._run_microphones(super().on_start_monitoring)  # type: ignore[misc]

    async def _run_microphones(self, alongside: Callable[[], Awaitable[None]]) -> None:
        self._init_microphone_state()
        if not self._microphone_streams:
            self.configure_microphones()
        await self.register_audio_commands_async()
        await self.register_microphone_commands_async()
        try:
            self._open_microphone_bus()
            self._microphones_running = True
            await asyncio.gather(
                *(self._run_microphone(stream) for stream in self._microphone_list()),
                alongside(),
            )
        finally:
            self._microphones_running = False
            await self.stop_microphones_async()

    async def _run_microphone(self, stream: MicrophoneStream) -> None:
        """Keep *stream* open (retrying with backoff) until shutdown. Never raises."""
        shutdown: asyncio.Event = self._shutdown  # type: ignore[attr-defined]
        delay = self.MICROPHONE_START_RETRY_S
        try:
            while not shutdown.is_set():
                if stream.status is DeviceStatus.FAILED and stream.error is not None:
                    return
                if stream._config_error is not None:
                    self._fail_microphone(stream, stream._config_error)
                    return
                if stream.muted:
                    await self._wait(shutdown, self.MICROPHONE_HEALTH_CHECK_S)
                    continue
                if stream._input is None:
                    try:
                        await self._start_microphone(stream)
                        delay = self.MICROPHONE_START_RETRY_S
                    except MicrophoneConfigurationError as exc:
                        self._fail_microphone(stream, exc)
                        return
                    except Exception as exc:
                        reason = redact_credentials(str(exc))
                        logger.warning(
                            "Microphone '%s' did not start (%s); retrying in %.0fs",
                            stream.name,
                            reason,
                            delay,
                        )
                        self._set_microphone_status(stream, DeviceStatus.RETRYING, reason)
                        await self._wait(shutdown, delay)
                        delay = min(delay * 2, MAX_RETRY_DELAY_S)
                    continue
                if not stream._input.healthy():
                    reason = "the audio input stopped (device unplugged or reset)"
                    logger.warning("Microphone '%s': %s; reopening", stream.name, reason)
                    self._raise_microphone_alert(stream, reason)
                    self._set_microphone_status(stream, DeviceStatus.RETRYING, reason)
                    self._close_input(stream)
                    continue
                await self._wait(shutdown, self.MICROPHONE_HEALTH_CHECK_S)
        except Exception as exc:
            logger.exception("Microphone '%s' stopped unexpectedly", stream.name)
            self._set_microphone_status(stream, DeviceStatus.FAILED, str(exc))

    @staticmethod
    async def _wait(event: asyncio.Event, timeout: float) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(event.wait(), timeout=timeout)

    async def stop_microphones_async(self) -> None:
        """Stop every source, uplink and publisher. Idempotent."""
        self._init_microphone_state()
        for stream in self._microphone_list():
            self._close_input(stream)
            await self._stop_uplink(stream)
            for attr in ("_pcm_publisher", "_opus_publisher"):
                publisher = getattr(stream, attr)
                setattr(stream, attr, None)
                if publisher is not None:
                    publisher.close()
            stream._update_branch()
            if stream.status is not DeviceStatus.FAILED:
                self._set_microphone_status(stream, DeviceStatus.STOPPED, None)
        self._close_microphone_bus()
        self._audio_streaming_active = False

    # ── Commands ─────────────────────────────────────────────────────────────

    async def register_microphone_commands_async(self) -> None:
        """Subscribe ``mute`` / ``unmute`` / ``start_recording`` / ``stop_recording``. Idempotent.

        In their own MQTT subscriber slot, so the driver's dispatch and the
        ``start_audio`` / ``stop_audio`` slot stay in place.
        """
        if self._microphone_commands_registered:
            return
        cw: Any = self._cw  # type: ignore[attr-defined]
        loop = asyncio.get_running_loop()
        topic = f"{self._mqtt_prefix}cyberwave/twin/{self.twin_uuid}/command"  # type: ignore[attr-defined]

        def _on_command(data: Any) -> None:
            try:
                payload = data if isinstance(data, dict) else json.loads(data)
            except Exception:
                return
            if not isinstance(payload, dict) or payload.get("command") not in _MIC_COMMANDS:
                return
            allowed = type(self).AUDIO_COMMAND_SOURCE_TYPES
            if allowed is not None and payload.get("source_type", "tele") not in allowed:
                return
            asyncio.run_coroutine_threadsafe(self._handle_microphone_command_async(payload), loop)

        cw.mqtt.subscribe(topic, _on_command, subscriber_key=_MIC_COMMANDS_KEY)
        self._microphone_commands_registered = True

    async def _handle_microphone_command_async(self, payload: dict[str, Any]) -> None:
        command = str(payload.get("command"))
        sensor = _command_sensor(payload)
        streams = self._microphone_streams or {}
        try:
            if sensor is not None and sensor not in streams:
                if len(streams) != 1 or self._names_other_device(sensor):
                    raise ValueError(f"no microphone named {sensor!r}")
                sensor = None  # a driver's only microphone answers to a name no device has
            if command in ("mute", "unmute"):
                self.set_microphone_muted(command == "mute", mic=sensor)
            else:
                targets = [streams[sensor]] if sensor else list(streams.values())
                for stream in targets:
                    self._forward_recording_command(stream, command)
            self._publish_microphone_status(command, "ok")
        except Exception as exc:
            logger.warning("Microphone command %s failed: %s", command, exc)
            self._publish_microphone_status(command, "error", str(exc))

    def _forward_recording_command(self, stream: MicrophoneStream, command: str) -> None:
        if not stream.config.recording_commands:
            logger.warning(
                "Recording disabled for microphone '%s' (enable_recording=false); dropping %s",
                stream.name,
                command,
            )
            return
        streamer = stream.streamer
        if streamer is None or getattr(streamer, "pc", None) is None:
            raise RuntimeError(f"microphone '{stream.name}' is not streaming")
        streamer._publish_webrtc_recording_command(command)

    def _publish_microphone_status(self, command: str, status: str, message: str | None = None) -> None:
        cw: Any = self._cw  # type: ignore[attr-defined]
        payload: dict[str, Any] = {
            "type": command,
            "status": status,
            "source_type": "edge",
            "timestamp": time.time(),
        }
        if message:
            payload["message"] = message
        cw.mqtt.publish(
            f"{self._mqtt_prefix}cyberwave/twin/{self.twin_uuid}/{command}/status",  # type: ignore[attr-defined]
            payload,
        )

    # ── AudioStreamMixin hooks ───────────────────────────────────────────────

    def _audio_command_needed(self, command: str) -> bool:
        return True  # the hooks are idempotent, per device

    def _audio_command_targets(self) -> list[MicrophoneStream]:
        sensor = _command_sensor(self._audio_command_payload)
        streams = self._microphone_streams or {}
        if sensor is not None and sensor in streams:
            return [streams[sensor]]
        if sensor is not None and (len(streams) > 1 or self._names_other_device(sensor)):
            return []  # names another device (a camera, a speaker)
        # No sensor, or (v1 twins) a driver's only microphone under another name.
        return list(streams.values())

    def _names_other_device(self, name: str) -> bool:
        """*name* is one of the driver's cameras or speakers, so never a microphone's."""
        for attr in ("cameras", "speakers"):
            devices = getattr(self, attr, None)
            if isinstance(devices, Mapping) and name in devices:
                return True
        return False

    async def _on_start_audio_async(self) -> None:
        for stream in self._audio_command_targets():
            stream.uplink_wanted = True
            if stream._input is not None:
                await self._start_uplink(stream)
        await super()._on_start_audio_async()

    async def _on_stop_audio_async(self) -> None:
        for stream in self._audio_command_targets():
            stream.uplink_wanted = False
            await self._stop_uplink(stream)
        await super()._on_stop_audio_async()

    # ── Internals ────────────────────────────────────────────────────────────

    def _init_microphone_state(self) -> None:
        if self._microphone_state_ready:
            return
        self._microphone_state_ready = True
        self._microphone_streams = {}

    def _microphone_list(self) -> list[MicrophoneStream]:
        return list((self._microphone_streams or {}).values())

    def _microphone_names(self, configs: Sequence[MicrophoneSourceConfig]) -> list[str]:
        if len(configs) == 1:
            return [configs[0].mic_name or "audio"]
        names = [config.mic_name for config in configs]
        if not all(names):
            raise self._microphone_config_error(
                "microphones", "with several microphones, each needs a mic_name (its sensor id)"
            )
        duplicates = sorted({name for name in names if name and names.count(name) > 1})
        if duplicates:
            raise self._microphone_config_error(
                "microphones", f"microphone names must be distinct; repeated: {', '.join(duplicates)}"
            )
        return [str(name) for name in names]

    def _push_target(self, mic: str | None, codec: str) -> MicrophoneStream | None:
        streams = self._microphone_streams or {}
        if not streams:
            return None
        if mic is not None:
            target = streams.get(mic)
            if target is None:
                raise ValueError(f"no microphone named {mic!r}; microphones: {', '.join(streams)}")
        else:
            pushers = [s for s in streams.values() if s.config.kind == KIND_PUSH and s.config.codec == codec]
            if len(pushers) > 1:
                raise ValueError(
                    f"several {codec} push microphones: name one with mic=...: "
                    + ", ".join(s.name for s in pushers)
                )
            if not pushers:
                raise ValueError(f"no push microphone with codec={codec!r}")
            target = pushers[0]
        if target.config.kind != KIND_PUSH or target.config.codec != codec:
            fn = "push_opus" if codec == "opus" else "push_audio"
            raise ValueError(
                f"microphone {target.name!r} is not a {codec} push source; "
                f"{fn}() needs MicrophoneSourceConfig.push(codec={codec!r})"
            )
        return target

    def _set_microphone_status(self, stream: MicrophoneStream, status: DeviceStatus, reason: str | None) -> None:
        if status is stream.status and status is not DeviceStatus.RETRYING:
            return
        stream.status = status
        try:
            self.on_microphone_status(stream.name, status, reason)
        except Exception:
            logger.exception("on_microphone_status failed")

    def _make_input(self, stream: MicrophoneStream) -> _Input:
        kind = stream.config.kind
        if kind == KIND_DEVICE:
            return _DeviceInput(stream)
        if kind == KIND_RTP:
            return _RtpInput(stream)
        if kind == KIND_RTSP:
            return _RtspInput(stream)
        if kind == KIND_ZENOH:
            return _ZenohInput(stream, self._microphone_data_bus)
        return _Input(stream)  # push: nothing to open

    async def _start_microphone(self, stream: MicrophoneStream) -> None:
        """Open *stream*'s source, then its uplink. Raises on failure (the source stays closed)."""
        self._set_microphone_status(stream, DeviceStatus.STARTING, None)
        self._attach_publisher(stream)
        stream._update_branch()
        source = self._make_input(stream)
        try:
            await asyncio.to_thread(source.open)
        except MicrophoneConfigurationError:
            raise
        except Exception as exc:
            reason = redact_credentials(str(exc))
            self._raise_microphone_alert(stream, reason)
            raise MicrophoneHardwareError(reason) from exc
        stream._input = source
        if stream.muted:  # muted while opening
            self._close_input(stream)
            return
        await self._start_uplink(stream)
        self._resolve_microphone_alert(stream)
        self._set_microphone_status(stream, DeviceStatus.STREAMING, None)

    def _close_input(self, stream: MicrophoneStream) -> None:
        source, stream._input = stream._input, None
        if source is not None:
            try:
                source.close()
            except Exception:
                logger.debug("Closing microphone '%s' failed", stream.name, exc_info=True)

    def _build_uplink(self, stream: MicrophoneStream) -> Any:
        """The WebRTC uplink streamer for *stream* (override in tests)."""
        cls = _uplink_streamer_class()
        return cls(
            self._cw.mqtt,  # type: ignore[attr-defined]
            stream,
            twin_uuid=self.twin_uuid,  # type: ignore[attr-defined]
            mic_name=stream.name,
            recording=stream.config.recording,
        )

    async def _start_uplink(self, stream: MicrophoneStream) -> None:
        wanted = stream.config.webrtc if stream.uplink_wanted is None else stream.uplink_wanted
        if stream.streamer is not None or not wanted:
            return
        streamer = self._build_uplink(stream)
        stop_event = asyncio.Event()
        task = asyncio.create_task(
            streamer.run_with_auto_reconnect(stop_event=stop_event, subscribe_to_commands=False)
        )
        # BaseAudioStreamer.stop() tears these down.
        streamer._run_stop_event = stop_event
        streamer._run_task = task
        stream.streamer = streamer
        self._audio_streaming_active = True

    async def _stop_uplink(self, stream: MicrophoneStream) -> None:
        streamer, stream.streamer = stream.streamer, None
        track, stream._track = stream._track, None
        if track is not None:
            with contextlib.suppress(Exception):
                track.close()
        if streamer is not None:
            try:
                await streamer.stop()
            except Exception:
                logger.warning("Failed while stopping microphone '%s' uplink", stream.name, exc_info=True)

    def _fail_microphone(self, stream: MicrophoneStream, exc: Exception) -> None:
        reason = redact_credentials(str(exc))
        logger.error("Microphone '%s' cannot stream: %s", stream.name, reason)
        stream.error = reason
        self._close_input(stream)
        try:
            self.raise_alert(  # type: ignore[attr-defined]
                create_config_error_alert(
                    component=self._microphone_component(stream),
                    resource_type="Microphone source",
                    resource_id=stream.name,
                    details={"reason": reason},
                )
            )
        except Exception:
            logger.debug("Could not raise microphone config alert", exc_info=True)
        self._set_microphone_status(stream, DeviceStatus.FAILED, reason)

    def _microphone_component(self, stream: MicrophoneStream | None) -> str:
        return device_alert_component(
            "microphone", stream.name if stream else None, len(self._microphone_streams or {})
        )

    def _raise_microphone_alert(self, stream: MicrophoneStream, reason: str) -> None:
        try:
            self.raise_alert(  # type: ignore[attr-defined]
                create_sensor_failure_alert(
                    component=self._microphone_component(stream),
                    sensor_name=stream.name,
                    failure_description=reason,
                )
            )
        except Exception:
            logger.debug("Could not raise microphone alert", exc_info=True)

    def _resolve_microphone_alert(self, stream: MicrophoneStream) -> None:
        try:
            self.resolve_alert(self._microphone_component(stream), AlertCode.SENSOR_FAILURE)  # type: ignore[attr-defined]
        except Exception:
            logger.debug("Could not resolve microphone alert", exc_info=True)

    def _microphone_config_error(self, field: str, reason: str) -> MicrophoneConfigurationError:
        try:
            self.raise_alert(  # type: ignore[attr-defined]
                create_config_error_alert(
                    component="microphone",
                    resource_type="Microphone metadata",
                    resource_id=field,
                    details={"reason": reason},
                )
            )
        except Exception:
            logger.debug("Could not raise microphone config alert", exc_info=True)
        return MicrophoneConfigurationError(f"{field}: {reason}")

    # ── Zenoh ────────────────────────────────────────────────────────────────

    def _open_microphone_bus(self) -> None:
        """Use the driver's shared data bus (:func:`~cyberwave.driver.sensors.device.shared_data_bus`)."""
        self._microphone_bus = shared_data_bus(self)

    def _microphone_data_bus(self) -> Any:
        self._open_microphone_bus()
        return self._microphone_bus

    def _attach_publisher(self, stream: MicrophoneStream) -> None:
        """``audio_opus/<sensor>`` (Opus, preferred) and ``audio/<sensor>`` (PCM16), each only while subscribed."""
        from ...sensor.opus_frames import opus_channel_metadata

        bus = self._microphone_bus
        if bus is None or stream._pcm_publisher is not None:
            return
        stream._opus_publisher = _ZenohAudioPublisher(
            bus,
            stream.opus_channel,
            metadata=opus_channel_metadata(stream.config.uplink_channels),
            on_change=stream._on_consumers_changed,
        )
        stream._pcm_publisher = _ZenohAudioPublisher(
            bus,
            stream.zenoh_channel,
            metadata={
                "sample_rate_hz": stream.sample_rate,
                "channels": stream.channels,
                "encoding": "pcm_s16le",
                "layout": "stereo" if stream.channels == 2 else "mono",
            },
            on_change=stream._on_consumers_changed,
        )

    def _close_microphone_bus(self) -> None:
        # The bus is shared with the driver's other devices: never closed here.
        self._microphone_bus = None


class BaseMicrophoneDriver(MicrophoneMixin, BaseDriver):
    """A complete microphone driver: subclass it, optionally override a hook, call :meth:`main`.

    :attr:`REGISTRY_ID` may stay empty: it then comes from the twin JSON, or
    ``asset_key`` metadata, like the ``generic-microphone`` driver. The driver
    registers no driver schema on the twin, so it can replace that driver on
    an existing twin.
    """

    auto_register_interface = False
    #: The WebRTC streamer publishes ``edge_health`` for the stream.
    EDGE_HEALTH_ENABLED = False
    #: The audio is the device: start/stop audio moves the lifecycle.
    AUDIO_COMMANDS_DRIVE_LIFECYCLE = True

    @property
    def registry_id(self) -> str:
        key = type(self)._class_registry_id()
        if key:
            return key
        asset = load_twin_json().get("asset") or {}
        return str(asset.get("registry_id") or asset_key_from_env())

    @classmethod
    def create(cls) -> BaseMicrophoneDriver:
        return cls()

    async def on_configure(self) -> None:
        self.configure_microphones()

    async def on_connect_to_device(self) -> None:
        """The microphones open in :meth:`on_activate`."""

    async def on_register_callbacks(self) -> None:
        await self.register_audio_commands_async()
        await self.register_microphone_commands_async()

    async def on_activate(self) -> None:
        await self.start_microphones_async()

    async def on_shutdown(self) -> None:
        await self.stop_microphones_async()

    @classmethod
    def main(cls) -> None:
        """Process entrypoint: exits 66 when no microphone can open, ``1`` on any other failure."""
        _run_main(cls, (MicrophoneHardwareError,), "microphone")


def _run_main(cls: Any, hardware_errors: tuple[type[BaseException], ...], what: str) -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S UTC",
    )
    logging.Formatter.converter = time.gmtime
    try:
        asyncio.run(cls.create_and_run_async())
    except hardware_errors as exc:
        logger.error("Exiting: %s hardware unavailable: %s", what, exc)
        sys.exit(HARDWARE_CONNECTION_EXIT_CODE)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        logger.exception("%s driver failed", what.capitalize())
        sys.exit(1)


__all__ = [
    "BaseMicrophoneDriver",
    "MicrophoneMixin",
    "MicrophoneStream",
    "TapCallback",
    "resolve_input_device",
]
