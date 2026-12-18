"""Where a speaker's audio goes: :class:`SpeakerSinkConfig` and its twin-metadata contract.

=========================================  ===============================================
Factory                                    Path
=========================================  ===============================================
``.device("hw:CARD=ReSpeaker")``           ``HostSpeakerCapture`` plays the mix (ALSA)
``.to_url("rtp://10.0.0.7:5004")``         The mix is encoded once (Opus, or ``codec="pcmu"``
                                           / ``"pcma"``) and sent as RTP
``.push(callback, codec="pcm")``           The driver's callback gets each mixed chunk
                                           (``codec="opus"``: each 20 ms Opus packet)
=========================================  ===============================================

Speakers never forward: the mixer combines several inputs, so it needs PCM.

:meth:`SpeakerSinkConfig.from_env` reads the ``generic-speaker`` driver's
metadata (``CYBERWAVE_METADATA_*``): ``audio_device``, ``speaker_name`` /
``audio_speaker_name``, ``audio_sample_rate``, ``audio_channels`` (default 2),
``audio_bit_depth``, ``audio_volume`` (default 0.8, clamped to [0, 1]),
and ``asset_key``. Not read: ``enable_speaker`` / ``enable_audio`` and
``auto_play_on_boot`` drive the generic speaker's WebRTC playback, and
``audio_channel`` names its own Zenoh publisher; the mixin does neither (it
publishes ``playback/<speaker>``).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from ...sensor.gst_sources import redact_credentials
from .audio_source import parse_device_selector
from .camera_source import load_twin_json

logger = logging.getLogger(__name__)

KIND_DEVICE = "device"
KIND_RTP = "rtp"
KIND_PUSH = "push"

DEFAULT_SPEAKER_NAME = "audio"
DEFAULT_SPEAKER_ASSET_KEY = "cyberwave/standard-speaker"
DEFAULT_SPEAKER_RATE = 48_000
DEFAULT_SPEAKER_VOLUME = 0.8
_RTP_SINK_CODECS = {"opus": (48_000, 111), "pcmu": (8_000, 0), "pcma": (8_000, 8)}
_PUSH_SINK_CODECS = ("pcm", "opus")
SPEAKER_AUDIO_SENSOR_TYPES = frozenset({"audio", "audio_mono", "audio_stereo", "speaker", "audio_out"})


class SpeakerConfigurationError(RuntimeError):
    """The speaker configuration cannot be honoured."""


class SpeakerHardwareError(RuntimeError):
    """The configured speaker cannot be opened."""


def _metadata(name: str) -> str | None:
    return os.getenv(f"CYBERWAVE_METADATA_{name}")


def _int(raw: str | None, name: str, default: int, allowed: tuple[int, int] | None = None) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise SpeakerConfigurationError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0 or (allowed is not None and not allowed[0] <= value <= allowed[1]):
        raise SpeakerConfigurationError(f"{name} is out of range: {value}")
    return value


def speaker_audio_device(twin_json: dict[str, Any]) -> str | None:
    """``audio_device`` from the environment, else the twin's single speaker sensor."""
    explicit = _metadata("AUDIO_DEVICE")
    if explicit is not None and explicit.strip():
        return explicit
    for container in (twin_json.get("capabilities"), twin_json.get("metadata")):
        sensors = container.get("sensors") if isinstance(container, dict) else None
        if not isinstance(sensors, list):
            continue
        audio = [
            s
            for s in sensors
            if isinstance(s, dict) and str(s.get("type", "")).strip().lower() in SPEAKER_AUDIO_SENSOR_TYPES
        ]
        if len(audio) == 1 and isinstance(audio[0].get("parameters"), dict):
            device = audio[0]["parameters"].get("audio_device")
            if device is not None and str(device).strip():
                return str(device).strip()
        if audio:
            return None
    return None


@dataclass(frozen=True)
class SpeakerSinkConfig:
    """Everything needed to open one speaker. Build it with a factory."""

    kind: str = KIND_DEVICE
    #: Sensor name: the WebRTC ``sensor`` and the ``playback/<name>`` channel.
    speaker_name: str | None = None
    #: Output device: index, name, or ``None`` for the system default.
    output_device: int | str | None = None
    url: str | None = None
    #: ``pcm`` (device, push), ``opus`` (rtp, push), ``pcmu`` / ``pcma`` (rtp).
    codec: str = "pcm"
    #: Rate the mix runs at (the device's, or the codec's).
    rate_hz: int = DEFAULT_SPEAKER_RATE
    channels: int = 1
    bit_depth: int = 16
    #: Initial volume, 0..1.
    volume: float = 1.0
    payload_type: int | None = None
    #: Push sink: called with each mixed chunk (``pcm``) or Opus packet (``opus``).
    callback: Callable[[Any], None] | None = None

    @property
    def rtp_address(self) -> tuple[str, int]:
        parts = urlsplit(self.url or "")
        if not parts.hostname or parts.port is None:
            raise SpeakerConfigurationError("rtp:// speaker sinks need host and port, e.g. rtp://10.0.0.7:5004")
        return parts.hostname, parts.port

    @property
    def rtp_payload_type(self) -> int:
        return self.payload_type if self.payload_type is not None else _RTP_SINK_CODECS[self.codec][1]

    def describe(self) -> str:
        if self.kind == KIND_DEVICE:
            device = "default output" if self.output_device is None else repr(self.output_device)
            return f"audio device {device} ({self.rate_hz} Hz, {self.channels} ch)"
        if self.kind == KIND_RTP:
            return f"{redact_credentials(self.url or '')} ({self.codec}, encoded once from the mix)"
        return f"driver callback ({self.codec})"

    # ── Factories ────────────────────────────────────────────────────────────

    @classmethod
    def device(
        cls,
        name_or_index: int | str | None = None,
        *,
        speaker_name: str | None = None,
        rate_hz: int = DEFAULT_SPEAKER_RATE,
        channels: int = 1,
        bit_depth: int = 16,
        volume: float = 1.0,
    ) -> SpeakerSinkConfig:
        """A host output (ALSA, PortAudio) played by ``HostSpeakerCapture``."""
        if isinstance(name_or_index, str):
            name_or_index = parse_device_selector(name_or_index)
        if bit_depth not in (16, 24, 32):
            raise SpeakerConfigurationError("bit_depth must be 16, 24 or 32")
        return cls(
            kind=KIND_DEVICE,
            speaker_name=speaker_name,
            output_device=name_or_index,
            rate_hz=_check_positive(rate_hz, "rate_hz"),
            channels=_check_channels(channels),
            bit_depth=bit_depth,
            volume=_clamp_volume(volume),
        )

    @classmethod
    def to_url(
        cls,
        url: str,
        *,
        speaker_name: str | None = None,
        codec: str = "opus",
        channels: int = 1,
        payload_type: int | None = None,
        volume: float = 1.0,
    ) -> SpeakerSinkConfig:
        """Send the mix as RTP to a network speaker or intercom, encoded once (Opus or G.711)."""
        if urlsplit(url).scheme.lower() != "rtp":
            raise SpeakerConfigurationError(
                f"unsupported speaker URL {redact_credentials(url)!r}: use rtp://host:port"
            )
        codec = codec.strip().lower()
        if codec not in _RTP_SINK_CODECS:
            raise SpeakerConfigurationError(
                f"codec={codec!r} is not supported for an RTP speaker; use one of {', '.join(_RTP_SINK_CODECS)}"
            )
        if codec != "opus" and channels != 1:
            raise SpeakerConfigurationError("G.711 is mono: pass channels=1")
        config = cls(
            kind=KIND_RTP,
            speaker_name=speaker_name,
            url=url.strip(),
            codec=codec,
            rate_hz=_RTP_SINK_CODECS[codec][0],
            channels=_check_channels(channels),
            payload_type=payload_type,
            volume=_clamp_volume(volume),
        )
        config.rtp_address  # noqa: B018 - validates the address now
        return config

    @classmethod
    def push(
        cls,
        callback: Callable[[Any], None],
        *,
        speaker_name: str | None = None,
        codec: str = "pcm",
        rate_hz: int = DEFAULT_SPEAKER_RATE,
        channels: int = 1,
        volume: float = 1.0,
    ) -> SpeakerSinkConfig:
        """Hand the mix to the driver, for a robot SDK that plays audio itself.

        ``codec="pcm"``: *callback* gets each 20 ms chunk, s16 ``(samples,
        channels)`` at *rate_hz*. ``codec="opus"``: it gets each 20 ms Opus
        packet (48 kHz). Called from the mixer's thread; must not block.
        """
        codec = codec.strip().lower()
        if codec not in _PUSH_SINK_CODECS:
            raise SpeakerConfigurationError(f"push codec must be 'pcm' or 'opus', got {codec!r}")
        if not callable(callback):
            raise SpeakerConfigurationError("SpeakerSinkConfig.push needs a callback")
        return cls(
            kind=KIND_PUSH,
            speaker_name=speaker_name,
            codec=codec,
            rate_hz=48_000 if codec == "opus" else _check_positive(rate_hz, "rate_hz"),
            channels=_check_channels(channels),
            callback=callback,
            volume=_clamp_volume(volume),
        )

    @classmethod
    def from_env(cls, twin_json: dict[str, Any] | None = None) -> SpeakerSinkConfig:
        """One speaker from twin metadata, read as the ``generic-speaker`` driver reads it."""
        data = load_twin_json() if twin_json is None else twin_json
        name = (
            (_metadata("SPEAKER_NAME") or _metadata("AUDIO_SPEAKER_NAME") or DEFAULT_SPEAKER_NAME).strip()
            or DEFAULT_SPEAKER_NAME
        )
        try:
            raw_volume = float(_metadata("AUDIO_VOLUME") or DEFAULT_SPEAKER_VOLUME)
        except ValueError:
            raw_volume = DEFAULT_SPEAKER_VOLUME
        volume = _clamp_volume(raw_volume)
        if volume != raw_volume:
            logger.warning("audio_volume=%.4f is outside [0, 1]; clamped to %.4f", raw_volume, volume)
        raw_device = speaker_audio_device(data)
        if raw_device is not None and urlsplit(raw_device.strip()).scheme.lower() in ("http", "https"):
            raise SpeakerConfigurationError(
                "audio_device is an HTTP audio bridge URL (macOS host playback), which the "
                "SDK speaker mixin does not drive; run the generic-speaker driver for it"
            )
        base = cls.device(
            raw_device,
            speaker_name=name,
            rate_hz=_int(_metadata("AUDIO_SAMPLE_RATE"), "audio_sample_rate", DEFAULT_SPEAKER_RATE),
            channels=_int(_metadata("AUDIO_CHANNELS"), "audio_channels", 2, (1, 8)),
            bit_depth=_int(_metadata("AUDIO_BIT_DEPTH"), "audio_bit_depth", 16, (16, 32)),
            volume=volume,
        )
        return base


def _clamp_volume(volume: float) -> float:
    return max(0.0, min(1.0, float(volume)))


def _check_positive(value: int, name: str) -> int:
    if int(value) <= 0:
        raise SpeakerConfigurationError(f"{name} must be positive, got {value}")
    return int(value)


def _check_channels(channels: int) -> int:
    if not 1 <= int(channels) <= 8:
        raise SpeakerConfigurationError(f"channels must be between 1 and 8, got {channels}")
    return int(channels)


def speaker_asset_key_from_env() -> str:
    return (_metadata("ASSET_KEY") or "").strip() or DEFAULT_SPEAKER_ASSET_KEY


__all__ = [
    "SpeakerConfigurationError",
    "SpeakerHardwareError",
    "SpeakerSinkConfig",
]
