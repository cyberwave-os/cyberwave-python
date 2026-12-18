"""WebRTC audio track for already-encoded Opus, and Opus decode/encode helpers.

:class:`~cyberwave.sensor.microphone.MicrophoneAudioTrack` hands aiortc raw
``av.AudioFrame``s, which aiortc's ``OpusEncoder.encode()`` encodes. This
module instead hands aiortc already-encoded ``av.Packet``s.
``RTCRtpSender._next_encoded_frame`` routes anything that isn't an
``av.Frame`` through ``Encoder.pack()``, and ``OpusEncoder.pack()`` only
converts the packet's ``pts`` to the 48 kHz RTP clock and returns
``[bytes(packet)]``: the Opus bytes reach the RTP payload unchanged, with no
decode and no encode. :mod:`cyberwave.sensor.camera_h264` does the same for
H.264.

Timing: a forwarded packet's ``pts`` is its source RTP timestamp (counted from
the first packet, 48 kHz), so aiortc keeps the sender's timing and a gap in the
source shows as a gap in the outgoing timestamps, which the receiver's Opus
decoder conceals. Packets are forwarded as they arrive; there is no jitter
buffer here.

The media service registers Opus only, so this is the only codec forwarded;
:class:`OpusPacketDecoder` and :class:`OpusChunkEncoder` cover the paths that
need PCM (taps) or produce Opus from PCM (an RTP speaker sink).
"""

from __future__ import annotations

import asyncio
import collections
import fractions
import logging
import threading
from typing import Any, cast

import numpy as np
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, CodecContext, Packet

from .microphone import BaseAudioTrack
from .rtp_audio import OPUS_CLOCK_RATE

logger = logging.getLogger(__name__)

OPUS_TIME_BASE = fractions.Fraction(1, OPUS_CLOCK_RATE)
#: 20 ms at 48 kHz: the default Opus frame, used when a duration is unknown.
OPUS_FRAME_SAMPLES = 960


class OpusPassthroughTrack(BaseAudioTrack):
    """Audio track whose frames are Opus packets forwarded without re-encoding.

    Feed it from any thread with :meth:`feed`; :meth:`recv` returns one
    ``av.Packet`` per Opus packet, in order. The queue is bounded
    (*max_queued* packets, 1 s by default): when the WebRTC sender falls
    behind, the oldest packets are dropped and counted in :attr:`dropped`.
    """

    def __init__(self, *, max_queued: int = 50, channels: int = 1) -> None:
        super().__init__()
        self.channels = channels
        self.dropped = 0
        self.forwarded = 0
        self._queue: collections.deque[tuple[bytes, int, int]] = collections.deque()
        self._max_queued = max(1, max_queued)
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready: asyncio.Event | None = None
        # Outgoing pts: monotonic even when the source restarts its clock.
        self._offset = 0
        self._last_pts: int | None = None
        self._last_duration = OPUS_FRAME_SAMPLES

    def get_stream_attributes(self) -> dict[str, Any]:
        return {
            "audio_type": "microphone",
            "sample_rate": OPUS_CLOCK_RATE,
            "layout": "stereo" if self.channels == 2 else "mono",
            "codec": "opus",
            "passthrough": True,
        }

    def get_stream_config(self) -> dict[str, Any] | None:
        return {
            "kind": "audio",
            "sample_rate_hz": OPUS_CLOCK_RATE,
            "channels": self.channels,
            "codec": "opus",
        }

    def feed(self, payload: bytes, pts: int, duration: int = OPUS_FRAME_SAMPLES) -> None:
        """Queue one Opus packet; *pts* and *duration* are 48 kHz samples. Any thread."""
        if self._closed or not payload:
            return
        with self._lock:
            if len(self._queue) >= self._max_queued:
                self._queue.popleft()
                self.dropped += 1
            self._queue.append((bytes(payload), int(pts), int(duration)))
            loop, ready = self._loop, self._ready
        if loop is not None and ready is not None:
            try:
                loop.call_soon_threadsafe(ready.set)
            except RuntimeError:  # loop closed
                pass

    def _pop(self) -> tuple[bytes, int, int] | None:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    async def recv(self) -> Packet:  # type: ignore[override]
        if self._closed:
            raise MediaStreamError("Track is closed")
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
            self._ready = asyncio.Event()
        assert self._ready is not None
        while True:
            item = self._pop()
            if item is not None:
                break
            self._ready.clear()
            item = self._pop()  # fed between the check and the clear
            if item is not None:
                break
            await self._ready.wait()
            if self._closed:
                raise MediaStreamError("Track is closed")
        payload, pts, duration = item
        out_pts = pts + self._offset
        if self._last_pts is not None and out_pts <= self._last_pts:
            # The source restarted its clock (new SSRC, sender restart): keep
            # the outgoing timestamps moving forward.
            self._offset += self._last_pts + self._last_duration - out_pts
            out_pts = pts + self._offset
        self._last_pts, self._last_duration = out_pts, duration
        packet = Packet(payload)
        packet.pts = out_pts
        packet.time_base = OPUS_TIME_BASE
        self.frame_count += 1
        self.forwarded += 1
        return packet

    def close(self) -> None:
        super().close()
        loop, ready = self._loop, self._ready
        if loop is not None and ready is not None:
            try:
                loop.call_soon_threadsafe(ready.set)
            except RuntimeError:
                pass


def _layout(channels: int) -> str:
    return "stereo" if channels == 2 else "mono"


def _frame_to_int16(frame: Any, channels: int) -> np.ndarray:
    array = np.asarray(frame.to_ndarray())
    if array.dtype != np.int16:
        array = array.astype(np.int16)
    # Packed s16 is (1, samples * channels); planar is (channels, samples).
    if array.ndim == 2 and array.shape[0] == channels and channels > 1 and frame.format.is_planar:
        return np.ascontiguousarray(array.T)
    return array.reshape(-1, channels)


class OpusPacketDecoder:
    """Decode Opus packets to 48 kHz s16 PCM of shape ``(samples, channels)``.

    Used only by the microphone's decoded branch, which runs while a tap or
    the Zenoh PCM channel needs PCM. Loss concealment is the decoder's own.
    """

    def __init__(self, *, channels: int = 1) -> None:
        self.channels = channels
        self._codec = _create_codec(("libopus", "opus"), "r")
        self._codec.format = "s16"
        self._codec.layout = _layout(channels)
        self._codec.sample_rate = OPUS_CLOCK_RATE

    def decode(self, payload: bytes, pts: int | None = None) -> np.ndarray:
        packet = Packet(payload)
        if pts is not None:
            packet.pts = pts
            packet.time_base = OPUS_TIME_BASE
        frames = self._codec.decode(packet)
        if not frames:
            return np.empty((0, self.channels), dtype=np.int16)
        out = [_frame_to_int16(frame, self.channels) for frame in frames]
        return np.concatenate(out, axis=0) if len(out) > 1 else out[0]


class OpusChunkEncoder:
    """Encode 48 kHz s16 PCM to 20 ms Opus packets (for an RTP speaker sink)."""

    def __init__(self, *, channels: int = 1, bit_rate: int = 64000) -> None:
        self.channels = channels
        self._codec = _create_codec(("libopus",), "w")
        self._codec.bit_rate = bit_rate
        self._codec.format = "s16"
        self._codec.layout = _layout(channels)
        self._codec.sample_rate = OPUS_CLOCK_RATE
        self._codec.time_base = OPUS_TIME_BASE
        self._codec.options = {"application": "voip"}
        self._pending = np.empty((0, channels), dtype=np.int16)
        self._pts = 0

    def encode(self, pcm: np.ndarray) -> list[bytes]:
        """Take any amount of PCM; return the whole 20 ms packets it completes."""
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1, self.channels)
        self._pending = np.concatenate([self._pending, pcm], axis=0)
        packets: list[bytes] = []
        while self._pending.shape[0] >= OPUS_FRAME_SAMPLES:
            chunk = np.ascontiguousarray(self._pending[:OPUS_FRAME_SAMPLES])
            self._pending = self._pending[OPUS_FRAME_SAMPLES:]
            frame = AudioFrame.from_ndarray(
                chunk.reshape(1, -1), format="s16", layout=_layout(self.channels)
            )
            frame.sample_rate = OPUS_CLOCK_RATE
            frame.pts = self._pts
            frame.time_base = OPUS_TIME_BASE
            self._pts += OPUS_FRAME_SAMPLES
            packets += [bytes(packet) for packet in self._codec.encode(frame)]
        return packets


def _create_codec(names: tuple[str, ...], mode: str) -> Any:
    last: Exception | None = None
    for name in names:
        try:
            return CodecContext.create(cast(Any, name), cast(Any, mode))
        except Exception as exc:  # codec not built into this FFmpeg
            last = exc
    raise RuntimeError(f"no Opus {'decoder' if mode == 'r' else 'encoder'} in this PyAV build") from last


__all__ = [
    "OPUS_FRAME_SAMPLES",
    "OPUS_TIME_BASE",
    "OpusChunkEncoder",
    "OpusPacketDecoder",
    "OpusPassthroughTrack",
]
