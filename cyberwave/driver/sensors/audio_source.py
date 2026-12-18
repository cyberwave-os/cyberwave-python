"""Which microphone a driver opens: :class:`MicrophoneSourceConfig` and its twin-metadata contract.

One :class:`MicrophoneSourceConfig` describes one microphone and how its audio
reaches the platform. Every microphone becomes Opus exactly once, and those
Opus packets go to the WebRTC uplink (the media service takes Opus only) and to
the Zenoh ``audio_opus/<sensor>`` channel. A source that already delivers Opus
is *forwarded* (no decode, no re-encode); everything else is decoded and
encoded to Opus once:

==============================================  =========================  ==========
Factory                                         Path to the platform       Extra
==============================================  =========================  ==========
``.device("hw:CARD=ReSpeaker")``                ALSA capture, encoded      microphone
``.from_url("rtp://0.0.0.0:5004")``             Opus over RTP, forwarded   microphone
``.from_url("rtp://…", codec="pcmu")``          G.711/L16, decoded+encoded microphone
``.from_url("rtsp://…")``                       decoded+encoded            gstreamer
``.from_url("rtsp://…", codec="opus")``         Opus, forwarded            gstreamer
``.push(codec="opus")`` + ``push_opus()``       forwarded                  microphone
``.push(codec="pcm")`` + ``push_audio()``       resampled, encoded         microphone
``.zenoh(twin_uuid, sensor)``                   Opus of a docked twin,     zenoh
                                                forwarded
``.zenoh(twin_uuid, sensor, codec="pcm")``      PCM of a docked twin       zenoh
==============================================  =========================  ==========

:meth:`MicrophoneSourceConfig.from_env` reads the same twin metadata
(``CYBERWAVE_METADATA_*``) as the ``generic-microphone`` edge driver, so a twin
configured for that driver configures the mixin identically:

============================  ====================================================
``audio_device``              Input device: index, name, or ``default``/empty for
                              the system default. Falls back to the twin JSON's
                              ``metadata.audio_device``, then to the single audio
                              sensor's ``parameters.audio_device``. An ``rtp://``
                              or ``rtsp://`` URL selects that network source.
``enable_audio``              ``false`` disables the WebRTC uplink (default true).
``auto_recording_audio``      Ask the backend to record from the first offer.
``enable_recording``          Forward ``start/stop_recording``; unset, it follows
                              ``auto_recording_audio``.
``audio_channel``             Explicit Zenoh channel for the PCM.
``audio_sensor_id``           Sensor id that names ``audio/<sensor_id>``.
``audio_mic_name``            WebRTC sensor name (default ``audio``).
``audio_sample_rate``         Capture rate (default 48000).
``audio_channels``            Captured channels (also read as ``channels``).
``asset_key``                 Registry id of :class:`~cyberwave.driver.BaseMicrophoneDriver`.
============================  ====================================================
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from ...sensor.gst_sources import RTSP_AUDIO_CODECS, redact_credentials
from .camera_source import load_twin_json

logger = logging.getLogger(__name__)

KIND_DEVICE = "device"
KIND_RTP = "rtp"
KIND_RTSP = "rtsp"
KIND_PUSH = "push"
KIND_ZENOH = "zenoh"

DEFAULT_MIC_NAME = "audio"
DEFAULT_AUDIO_CHANNEL = "audio/default"
DEFAULT_ASSET_KEY = "cyberwave/standard-microphone"
DEFAULT_SAMPLE_RATE = 48_000
DEFAULT_REORDER_WINDOW = 3
#: Opus carries one or two channels on the platform.
MAX_UPLINK_CHANNELS = 2
MAX_CAPTURE_CHANNELS = 16

#: RTP codecs and their RTP clock rate (``None``: given with ``rate_hz=``).
_RTP_CODEC_RATES: dict[str, int | None] = {"opus": 48_000, "pcmu": 8_000, "pcma": 8_000, "l16": None}
_PUSH_CODECS = ("opus", "pcm")

#: Twin sensor ``type`` values that are a microphone (as the generic driver reads them).
AUDIO_SENSOR_TYPES = frozenset({"audio", "audio_mono", "audio_stereo", "mic", "microphone", "audio_in"})

_TRUE = {"1", "true", "yes", "on"}
_CHANNEL_UNSAFE_RE = re.compile(r"[^a-z0-9_]+")


class MicrophoneConfigurationError(RuntimeError):
    """The microphone configuration cannot be honoured (e.g. a codec mismatch)."""


class MicrophoneHardwareError(RuntimeError):
    """The configured microphone cannot be opened."""


def parse_bool(value: str | None, *, default: bool = False) -> bool:
    """A metadata boolean, as the generic drivers parse it (unset: *default*)."""
    if value is None:
        return default
    return value.strip().lower() in _TRUE


def resolve_enable_recording(raw: str | None, *, auto_recording_audio: bool) -> bool:
    """``enable_recording``; unset, it follows ``auto_recording_audio``."""
    if raw is None or not raw.strip():
        return auto_recording_audio
    return parse_bool(raw)


def zenoh_channel_segment(sensor_id: str) -> str:
    """Legal Zenoh segment (``[a-z][a-z0-9_]*``) for a sensor id, as the generic driver builds it."""
    slug = _CHANNEL_UNSAFE_RE.sub("_", sensor_id.strip().lower()).strip("_")
    if not slug:
        return "sensor"
    if not slug[0].isalpha():
        return f"s_{slug}"
    return slug


def build_audio_channel(sensor_id: str | None) -> str:
    """``audio/<segment>`` for *sensor_id*, or ``audio/default``."""
    if sensor_id is not None and sensor_id.strip():
        return f"audio/{zenoh_channel_segment(sensor_id)}"
    return DEFAULT_AUDIO_CHANNEL


def parse_device_selector(value: str | None) -> int | str | None:
    """``None``/empty/``default`` -> system default; digits -> index; else a device name."""
    if value is None:
        return None
    raw = value.strip()
    if not raw or raw.lower() == "default":
        return None
    try:
        return int(raw)
    except ValueError:
        return raw


def _metadata(name: str) -> str | None:
    return os.getenv(f"CYBERWAVE_METADATA_{name}")


def _audio_sensors(twin_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Audio sensors from ``capabilities.sensors``, else the legacy ``metadata.sensors``."""
    for container in (twin_json.get("capabilities"), twin_json.get("metadata")):
        sensors = container.get("sensors") if isinstance(container, dict) else None
        if not isinstance(sensors, list):
            continue
        audio = [
            sensor
            for sensor in sensors
            if isinstance(sensor, dict)
            and str(sensor.get("type", "")).strip().lower() in AUDIO_SENSOR_TYPES
        ]
        if audio:
            return audio
    return []


def metadata_audio_device(twin_json: dict[str, Any]) -> str | None:
    """``audio_device`` from the environment, the twin metadata, or the single audio sensor."""
    explicit = _metadata("AUDIO_DEVICE")
    if explicit is not None and explicit.strip():
        return explicit
    metadata = twin_json.get("metadata")
    if isinstance(metadata, dict):
        pinned = metadata.get("audio_device")
        if isinstance(pinned, str) and pinned.strip():
            return pinned.strip()
    sensors = _audio_sensors(twin_json)
    if len(sensors) != 1:
        return None
    parameters = sensors[0].get("parameters")
    if not isinstance(parameters, dict) or parameters.get("audio_device") is None:
        return None
    return str(parameters["audio_device"]).strip() or None


def _positive_int(raw: str | None, name: str, default: int, *, maximum: int | None = None) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise MicrophoneConfigurationError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0 or (maximum is not None and value > maximum):
        bound = f"between 1 and {maximum}" if maximum else "> 0"
        raise MicrophoneConfigurationError(f"{name} must be {bound}, got {value}")
    return value


@dataclass(frozen=True)
class MicrophoneSourceConfig:
    """Everything needed to open one microphone and name its streams.

    Build one with a factory (:meth:`device`, :meth:`from_url`, :meth:`push`,
    :meth:`zenoh`, :meth:`from_env`) rather than the constructor.
    """

    #: ``device``, ``rtp``, ``rtsp``, ``push`` or ``zenoh``.
    kind: str = KIND_DEVICE
    #: Sensor name: the WebRTC ``sensor`` and the ``audio/<name>`` Zenoh channel.
    mic_name: str | None = None
    #: ALSA/PortAudio input: index, name, or ``None`` for the system default.
    input_device: int | str | None = None
    url: str | None = None
    #: ``pcm`` for captured/pushed PCM; ``opus``/``pcmu``/``pcma``/``l16`` over
    #: RTP; ``auto``/``opus``/``aac``/``pcmu``/``pcma`` over RTSP.
    codec: str = "pcm"
    #: Sample rate of the PCM this source produces (or the L16 RTP clock).
    rate_hz: int = DEFAULT_SAMPLE_RATE
    channels: int = 1
    #: Only accept this RTP payload type (default: the codec's own).
    payload_type: int | None = None
    #: RTP packets held back to put a reordered stream in order.
    reorder_window: int = DEFAULT_REORDER_WINDOW
    #: Only accept RTP from this IP.
    allowed_source: str | None = None
    #: Interface address used to join a multicast group.
    interface: str | None = None
    #: RTSP jitter buffer, in milliseconds.
    latency_ms: int = 50
    #: Zenoh source: the docked microphone twin and its sensor.
    twin_uuid: str | None = None
    sensor: str | None = None
    #: Zenoh channel for this microphone's PCM (default ``audio/<sensor id>``).
    zenoh_channel: str | None = None
    #: Sensor id that names the Zenoh channel (default: :attr:`mic_name`).
    sensor_id: str | None = None
    #: Stream to the platform over WebRTC (``enable_audio``).
    webrtc: bool = True
    #: Ask the backend to record from the first offer (``auto_recording_audio``).
    recording: bool = False
    #: Forward ``start_recording`` / ``stop_recording`` (``enable_recording``).
    recording_commands: bool = True

    # ── Derived ──────────────────────────────────────────────────────────────

    @property
    def forwarded(self) -> bool:
        """The audio reaches WebRTC as the source's own Opus packets (no decode, no encode)."""
        return self.codec == "opus" and self.kind in (KIND_RTP, KIND_RTSP, KIND_PUSH, KIND_ZENOH)

    @property
    def uplink_channels(self) -> int:
        """Channels sent to the platform: Opus carries mono or stereo."""
        return min(self.channels, MAX_UPLINK_CHANNELS)

    @property
    def rtp_address(self) -> tuple[str, int]:
        """``(host, port)`` an ``rtp://`` source listens on."""
        parts = urlsplit(self.url or "")
        if parts.port is None:
            raise MicrophoneConfigurationError(
                "rtp:// microphone sources need a port, e.g. rtp://0.0.0.0:5004"
            )
        return parts.hostname or "0.0.0.0", parts.port  # noqa: S104 - listening is the point

    def describe(self) -> str:
        """One line for logs; URL credentials are masked."""
        if self.kind == KIND_DEVICE:
            device = "default input" if self.input_device is None else repr(self.input_device)
            return f"audio device {device} ({self.rate_hz} Hz, {self.channels} ch)"
        if self.kind in (KIND_RTP, KIND_RTSP):
            path = "forwarded" if self.forwarded else "decoded, encoded to Opus"
            return f"{redact_credentials(self.url or '')} ({self.codec}, {path})"
        if self.kind == KIND_PUSH:
            path = "forwarded" if self.forwarded else f"{self.rate_hz} Hz PCM, encoded to Opus"
            return f"pushed {self.codec} ({path})"
        base = "audio_opus" if self.codec == "opus" else "audio"
        return f"Zenoh {base}/{zenoh_channel_segment(self.sensor or DEFAULT_MIC_NAME)} of twin {self.twin_uuid}"

    def with_name(self, mic_name: str) -> MicrophoneSourceConfig:
        return replace(self, mic_name=mic_name)

    # ── Factories ────────────────────────────────────────────────────────────

    @classmethod
    def device(
        cls,
        name_or_index: int | str | None = None,
        *,
        mic_name: str | None = None,
        rate_hz: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
    ) -> MicrophoneSourceConfig:
        """A host input (ALSA, PortAudio) captured with ``HostMicrophoneCapture``, encoded to Opus once.

        *name_or_index* is a device index, a device name (``"hw:CARD=ReSpeaker"``,
        ``"ReSpeaker"``), or ``None`` for the system default input.
        """
        if isinstance(name_or_index, str):
            name_or_index = parse_device_selector(name_or_index)
        _check_channels(channels)
        return cls(
            kind=KIND_DEVICE,
            mic_name=mic_name,
            input_device=name_or_index,
            rate_hz=_check_rate(rate_hz),
            channels=channels,
        )

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        mic_name: str | None = None,
        codec: str | None = None,
        rate_hz: int | None = None,
        channels: int = 1,
        payload_type: int | None = None,
        reorder_window: int = DEFAULT_REORDER_WINDOW,
        allowed_source: str | None = None,
        interface: str | None = None,
        latency_ms: int = 50,
    ) -> MicrophoneSourceConfig:
        """Audio from a network source.

        ``rtp://host:port`` listens on the port (and joins *host* when it is a
        multicast group). ``codec="opus"`` (the default) **forwards** each Opus
        packet to WebRTC; ``"pcmu"``, ``"pcma"`` and ``"l16"`` (with
        ``rate_hz=``) are decoded and encoded to Opus once. A payload type
        that does not match *codec* stops the microphone with a configuration
        error naming ``codec=``.

        ``rtsp://`` / ``rtsps://`` go through GStreamer (``gstreamer`` extra):
        ``codec="opus"`` forwards (``rtpopusdepay``); the default ``"auto"``
        (or ``"aac"``, ``"pcmu"``, ``"pcma"``) decodes with ``decodebin``.
        """
        url = url.strip()
        scheme = urlsplit(url).scheme.lower()
        if scheme == "rtp":
            codec = (codec or "opus").strip().lower()
            if codec not in _RTP_CODEC_RATES:
                raise MicrophoneConfigurationError(
                    f"codec={codec!r} is not supported over RTP; use one of "
                    f"{', '.join(_RTP_CODEC_RATES)} (the platform takes Opus; others are encoded to it)"
                )
            clock = _RTP_CODEC_RATES[codec]
            if clock is not None and rate_hz is not None and rate_hz != clock:
                raise MicrophoneConfigurationError(
                    f"codec={codec!r} runs a {clock} Hz RTP clock; rate_hz={rate_hz} does not apply"
                )
            if codec == "l16" and rate_hz is None:
                if payload_type in (10, 11):
                    rate_hz = 44_100
                    channels = 2 if payload_type == 10 else 1
                else:
                    raise MicrophoneConfigurationError(
                        "codec='l16' needs rate_hz= (the RTP clock the sender uses)"
                    )
            config = cls(
                kind=KIND_RTP,
                mic_name=mic_name,
                url=url,
                codec=codec,
                rate_hz=_check_rate(rate_hz or clock or DEFAULT_SAMPLE_RATE),
                channels=_check_channels(channels),
                payload_type=payload_type,
                reorder_window=max(0, int(reorder_window)),
                allowed_source=allowed_source,
                interface=interface,
            )
            config.rtp_address  # noqa: B018 - validates the port now
            return config
        if scheme in ("rtsp", "rtsps"):
            codec = (codec or "auto").strip().lower()
            if codec not in RTSP_AUDIO_CODECS:
                raise MicrophoneConfigurationError(
                    f"codec={codec!r} is not supported over RTSP; use one of {', '.join(RTSP_AUDIO_CODECS)}"
                )
            return cls(
                kind=KIND_RTSP,
                mic_name=mic_name,
                url=url,
                codec=codec,
                rate_hz=_check_rate(rate_hz or DEFAULT_SAMPLE_RATE),
                channels=_check_channels(channels),
                latency_ms=latency_ms,
            )
        raise MicrophoneConfigurationError(
            f"unsupported microphone URL {redact_credentials(url)!r}: use rtp:// or rtsp://"
        )

    @classmethod
    def push(
        cls,
        *,
        mic_name: str | None = None,
        codec: str = "opus",
        rate_hz: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
    ) -> MicrophoneSourceConfig:
        """Audio the driver pushes in-process.

        ``codec="opus"``: :meth:`~cyberwave.driver.MicrophoneMixin.push_opus`
        packets are **forwarded**. ``codec="pcm"``:
        :meth:`~cyberwave.driver.MicrophoneMixin.push_audio` s16 PCM at
        *rate_hz* is resampled and encoded once.
        """
        codec = codec.strip().lower()
        if codec not in _PUSH_CODECS:
            raise MicrophoneConfigurationError(f"push codec must be 'opus' or 'pcm', got {codec!r}")
        return cls(
            kind=KIND_PUSH,
            mic_name=mic_name,
            codec=codec,
            rate_hz=48_000 if codec == "opus" else _check_rate(rate_hz),
            channels=_check_channels(channels),
        )

    @classmethod
    def zenoh(
        cls,
        twin_uuid: str,
        sensor: str = DEFAULT_MIC_NAME,
        *,
        mic_name: str | None = None,
        codec: str = "opus",
        rate_hz: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
        webrtc: bool = True,
    ) -> MicrophoneSourceConfig:
        """The microphone of a docked twin, read from the Zenoh data bus.

        ``codec="opus"`` (the default) reads its ``audio_opus/<sensor>``
        channel, which an SDK microphone mixin publishes: the packets are
        **forwarded** to this twin's uplink and decoded only for taps.
        ``codec="pcm"`` reads the PCM16 ``audio/<sensor>`` channel, which is
        what a twin run by the ``generic-microphone`` driver publishes;
        *rate_hz* and *channels* then describe that PCM. ``webrtc=False``
        keeps it to taps.
        """
        if not twin_uuid:
            raise MicrophoneConfigurationError("a Zenoh microphone source needs the twin's UUID")
        codec = codec.strip().lower()
        if codec not in ("opus", "pcm"):
            raise MicrophoneConfigurationError(f"Zenoh microphone codec must be 'opus' or 'pcm', got {codec!r}")
        return cls(
            kind=KIND_ZENOH,
            mic_name=mic_name,
            twin_uuid=twin_uuid,
            sensor=sensor,
            codec=codec,
            rate_hz=48_000 if codec == "opus" else _check_rate(rate_hz),
            channels=_check_channels(channels),
            webrtc=webrtc,
        )

    @classmethod
    def from_env(cls, twin_json: dict[str, Any] | None = None) -> MicrophoneSourceConfig:
        """One microphone from twin metadata, read as the ``generic-microphone`` driver reads it."""
        data = load_twin_json() if twin_json is None else twin_json
        mic_name = (_metadata("AUDIO_MIC_NAME") or DEFAULT_MIC_NAME).strip() or DEFAULT_MIC_NAME
        channel_raw = _metadata("AUDIO_CHANNEL")
        sensor_id = (_metadata("AUDIO_SENSOR_ID") or "").strip() or mic_name
        zenoh_channel = (
            channel_raw.strip() if channel_raw is not None and channel_raw.strip() else build_audio_channel(sensor_id)
        )
        webrtc = parse_bool(_metadata("ENABLE_AUDIO"), default=True)
        auto_recording = parse_bool(_metadata("AUTO_RECORDING_AUDIO"), default=False)
        recording_commands = resolve_enable_recording(
            _metadata("ENABLE_RECORDING"), auto_recording_audio=auto_recording
        )
        if auto_recording and not recording_commands:
            logger.warning(
                "auto_recording_audio is true but enable_recording is false: not recording at start"
            )
        rate_hz = _positive_int(_metadata("AUDIO_SAMPLE_RATE"), "audio_sample_rate", DEFAULT_SAMPLE_RATE)
        channels_raw = _metadata("AUDIO_CHANNELS")
        if channels_raw is None:
            channels_raw = _metadata("CHANNELS")
        channels = _positive_int(channels_raw, "audio_channels", 1, maximum=MAX_CAPTURE_CHANNELS)

        raw_device = metadata_audio_device(data)
        if raw_device is not None and urlsplit(raw_device.strip()).scheme.lower() in ("rtp", "rtsp", "rtsps"):
            base = cls.from_url(raw_device.strip(), mic_name=mic_name, channels=min(channels, 2))
        elif raw_device is not None and urlsplit(raw_device.strip()).scheme.lower() in ("http", "https"):
            raise MicrophoneConfigurationError(
                "audio_device is an HTTP audio bridge URL (macOS host capture), which the "
                "SDK microphone mixin does not read; run the generic-microphone driver for it"
            )
        else:
            base = cls.device(raw_device, mic_name=mic_name, rate_hz=rate_hz, channels=channels)
        return replace(
            base,
            zenoh_channel=zenoh_channel,
            sensor_id=sensor_id,
            webrtc=webrtc,
            recording=webrtc and recording_commands and auto_recording,
            recording_commands=recording_commands,
        )


def _check_rate(rate_hz: int) -> int:
    if int(rate_hz) <= 0:
        raise MicrophoneConfigurationError(f"rate_hz must be positive, got {rate_hz}")
    return int(rate_hz)


def _check_channels(channels: int) -> int:
    if not 1 <= int(channels) <= MAX_CAPTURE_CHANNELS:
        raise MicrophoneConfigurationError(
            f"channels must be between 1 and {MAX_CAPTURE_CHANNELS}, got {channels}"
        )
    return int(channels)


def asset_key_from_env() -> str:
    """``CYBERWAVE_METADATA_ASSET_KEY``, or the standard microphone asset."""
    return (_metadata("ASSET_KEY") or "").strip() or DEFAULT_ASSET_KEY


__all__ = [
    "AUDIO_SENSOR_TYPES",
    "DEFAULT_AUDIO_CHANNEL",
    "DEFAULT_MIC_NAME",
    "MicrophoneConfigurationError",
    "MicrophoneHardwareError",
    "MicrophoneSourceConfig",
    "build_audio_channel",
    "parse_bool",
    "parse_device_selector",
    "resolve_enable_recording",
    "zenoh_channel_segment",
]
