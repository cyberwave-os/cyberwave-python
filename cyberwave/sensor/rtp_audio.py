"""Audio over RTP/UDP: payload checks, a small reorder window, G.711/L16 codecs, Opus framing.

The microphone mixin forwards **Opus** received over RTP to WebRTC without
decoding it (RFC 7587: one Opus packet per RTP payload, 48 kHz RTP clock), and
decodes everything else once: G.711 (PCMU/PCMA, RFC 3551) and L16. This
module is the part of that path that needs no codec library: it is stdlib
only, like :mod:`cyberwave.sensor.rtp`, so it imports and is tested without
PyAV or aiortc.

* :class:`AudioDepayloader` puts packets back in order inside a window of a few
  packets and hands each payload over exactly once, with an RTP timestamp
  extended to 64 bits and counted from the stream's first packet. It has no
  jitter buffer and no concealment: a gap is counted in
  :class:`AudioRtpStats` and left to the receiver's Opus loss concealment.
* :func:`check_payload_type` refuses a payload type that does not match the
  configured codec with an :class:`AudioRtpConfigError` naming ``codec=``.
  Nothing is ever decoded as a codec it was not configured as.
* :func:`decode_pcm` turns PCMU, PCMA or L16 payloads into s16 little-endian
  PCM; :func:`encode_pcmu` / :func:`encode_pcma` go the other way.
* :func:`opus_packet_samples` reads an Opus packet's duration from its TOC byte
  (RFC 6716 section 3.1), for timestamps of pushed packets.
* :class:`AudioRtpPacketizer` and :class:`UdpAudioRtpReceiver` send and receive.
"""

from __future__ import annotations

import array
import logging
import random
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .rtp import (
    RESYNC_BACKWARD_JUMP,
    RtpPacket,
    RtpParseError,
    UdpDatagramReceiver,
    is_dynamic_payload_type,
    sequence_delta,
    timestamp_delta,
)

logger = logging.getLogger(__name__)

#: Opus always runs a 48 kHz RTP clock (RFC 7587), whatever the audio's rate.
OPUS_CLOCK_RATE = 48_000
#: Payload type the SDK uses when it sends Opus (a dynamic one, as browsers do).
DEFAULT_OPUS_PAYLOAD_TYPE = 111
#: Packets held back to put a reordered stream in order, by default.
DEFAULT_REORDER_WINDOW = 3

#: Static payload types of RFC 3551 that carry audio, by name.
STATIC_AUDIO_PAYLOAD_TYPES: dict[int, str] = {
    0: "PCMU",
    3: "GSM",
    4: "G723",
    5: "DVI4/8000",
    6: "DVI4/16000",
    7: "LPC",
    8: "PCMA",
    9: "G722",
    10: "L16/44100/2",
    11: "L16/44100/1",
    12: "QCELP",
    13: "CN",
    14: "MPA",
    15: "G728",
    18: "G729",
}

#: RTCP packet types (200-204) read as RTP payload types 72-76 when RTCP is
#: muxed on the RTP port: not media, and never a configuration error.
_RTCP_PAYLOAD_TYPES = frozenset(range(72, 77))


class AudioRtpConfigError(ValueError):
    """The RTP stream does not match the configured codec (``codec=``)."""


@dataclass(frozen=True)
class AudioCodec:
    """An RTP audio codec the SDK receives."""

    name: str
    #: RTP clock rate; ``None`` when it comes from the configuration (L16).
    clock_rate: int | None
    #: Static payload types that mean this codec.
    static_payload_types: frozenset[int]
    #: May arrive with a dynamic payload type (96-127).
    dynamic: bool
    #: Forwarded to WebRTC as-is (Opus only: the media service takes Opus only).
    forwarded: bool


AUDIO_CODECS: dict[str, AudioCodec] = {
    "opus": AudioCodec("opus", OPUS_CLOCK_RATE, frozenset(), True, True),
    "pcmu": AudioCodec("pcmu", 8000, frozenset({0}), False, False),
    "pcma": AudioCodec("pcma", 8000, frozenset({8}), False, False),
    "l16": AudioCodec("l16", None, frozenset({10, 11}), True, False),
}

_CODEC_FOR_STATIC_TYPE = {0: "pcmu", 8: "pcma", 10: "l16", 11: "l16"}


def get_codec(name: str) -> AudioCodec:
    codec = AUDIO_CODECS.get(name.strip().lower())
    if codec is None:
        raise AudioRtpConfigError(
            f"unsupported RTP audio codec {name!r}; use codec= one of {', '.join(AUDIO_CODECS)}"
        )
    return codec


def check_payload_type(payload_type: int, codec: AudioCodec, *, expected: int | None = None) -> None:
    """Raise :class:`AudioRtpConfigError` when *payload_type* is not *codec*.

    *expected* pins one payload type (``payload_type=`` in the configuration).
    Otherwise a static payload type must be one of the codec's, and a dynamic
    one is accepted only for codecs that use dynamic types (Opus, L16).
    """
    if expected is not None:
        if payload_type == expected:
            return
        raise AudioRtpConfigError(
            f"RTP payload type {payload_type} arrived, but the source is configured with "
            f"codec={codec.name!r} on payload_type={expected}"
            + _suggestion(payload_type)
        )
    if payload_type in codec.static_payload_types:
        return
    if is_dynamic_payload_type(payload_type):
        if codec.dynamic:
            return
        raise AudioRtpConfigError(
            f"RTP payload type {payload_type} is dynamic, but codec={codec.name!r} uses static "
            f"payload type {sorted(codec.static_payload_types)[0]}; set codec= to what the "
            "sender sends (codec='opus' for Opus), or pass payload_type= when the sender "
            f"uses a dynamic type for {codec.name.upper()}"
        )
    raise AudioRtpConfigError(
        f"RTP payload type {payload_type}"
        + (f" ({STATIC_AUDIO_PAYLOAD_TYPES[payload_type]})" if payload_type in STATIC_AUDIO_PAYLOAD_TYPES else "")
        + f" does not match codec={codec.name!r}"
        + _suggestion(payload_type)
    )


def _suggestion(payload_type: int) -> str:
    name = _CODEC_FOR_STATIC_TYPE.get(payload_type)
    if name is not None:
        return f"; set codec={name!r}"
    if payload_type in STATIC_AUDIO_PAYLOAD_TYPES:
        return (
            f"; {STATIC_AUDIO_PAYLOAD_TYPES[payload_type]} is not supported: send Opus, "
            "PCMU, PCMA or L16"
        )
    return ""


# -- Depayloading ----------------------------------------------------------------


@dataclass(frozen=True)
class AudioPayload:
    """One RTP payload, in order, with its timing."""

    payload: bytes
    #: RTP timestamp counted from the stream's first packet, extended past 32-bit wrap.
    timestamp: int
    #: Extended sequence number (the 16-bit one, unwrapped).
    sequence: int
    rtp_timestamp: int
    ssrc: int
    payload_type: int
    marker: bool = False
    #: ``time.monotonic()`` when the packet arrived.
    arrival: float = 0.0


@dataclass
class AudioRtpStats:
    packets: int = 0
    bytes: int = 0
    #: Datagrams refused: not RTP, wrong source address, or muxed RTCP.
    rejected_packets: int = 0
    payloads: int = 0
    #: Missing sequence numbers given up on, and the number of gaps they formed.
    lost_packets: int = 0
    gaps: int = 0
    #: Arrived out of order but inside the window, so put back in place.
    reordered_packets: int = 0
    #: Arrived after the window had moved past them: dropped.
    late_packets: int = 0
    duplicate_packets: int = 0
    ssrc_changes: int = 0
    resyncs: int = 0
    ssrc: int | None = None
    payload_type: int | None = None
    source: str | None = None
    last_packet_age_s: float | None = None


class AudioDepayloader:
    """Order RTP audio packets inside a small window and hand out each payload once.

    *reorder_window* packets may arrive late and still be put back in place; a
    sequence number still missing when that many later packets are held is
    given up on (counted as lost). ``0`` forwards packets as they arrive.
    Not thread-safe; the receiver owns one per socket thread.
    """

    def __init__(
        self,
        codec: AudioCodec | str = "opus",
        *,
        payload_type: int | None = None,
        reorder_window: int = DEFAULT_REORDER_WINDOW,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if reorder_window < 0:
            raise ValueError("reorder_window must be >= 0")
        self.codec = get_codec(codec) if isinstance(codec, str) else codec
        self.payload_type = payload_type
        self.reorder_window = reorder_window
        self.stats = AudioRtpStats()
        self._clock = clock
        self._reset_stream()

    def _reset_stream(self) -> None:
        self._ssrc: int | None = None
        self._highest: int | None = None  # extended sequence numbers
        self._next: int | None = None
        self._held: dict[int, tuple[RtpPacket, float]] = {}
        self._ts_base: int | None = None
        self._ts_last: int | None = None
        self._ts_ext = 0

    def push(self, packet: RtpPacket) -> list[AudioPayload]:
        """Take one packet; return the payloads now ready, in order.

        Raises:
            AudioRtpConfigError: the payload type is not the configured codec.
        """
        check_payload_type(packet.payload_type, self.codec, expected=self.payload_type)
        now = self._clock()
        out: list[AudioPayload] = []
        self.stats.payload_type = packet.payload_type
        if self._ssrc is not None and packet.ssrc != self._ssrc:
            # A new stream: release what the old one held, then start over.
            self.stats.ssrc_changes += 1
            out += self.flush()
            self._reset_stream()
        if self._highest is None:
            self._ssrc = packet.ssrc
            self.stats.ssrc = packet.ssrc
            self._highest = self._next = packet.sequence
            self._held[packet.sequence] = (packet, now)
            return out + self._release()

        assert self._next is not None
        ext = self._highest + sequence_delta(self._highest & 0xFFFF, packet.sequence)
        if ext <= self._highest - RESYNC_BACKWARD_JUMP:
            # The sender restarted its counter on the same SSRC.
            self.stats.resyncs += 1
            out += self.flush()
            ssrc = packet.ssrc
            self._reset_stream()
            self._ssrc = ssrc
            self._highest = self._next = packet.sequence
            self._held[packet.sequence] = (packet, now)
            return out + self._release()
        if ext < self._next:
            self.stats.late_packets += 1
            return out
        if ext in self._held:
            self.stats.duplicate_packets += 1
            return out
        if ext < self._highest:
            self.stats.reordered_packets += 1
        self._held[ext] = (packet, now)
        self._highest = max(self._highest, ext)
        return out + self._release()

    def flush(self) -> list[AudioPayload]:
        """Release everything held, in order, counting the gaps."""
        out: list[AudioPayload] = []
        while self._held:
            out += self._release(force=True)
        return out

    def _release(self, *, force: bool = False) -> list[AudioPayload]:
        out: list[AudioPayload] = []
        while self._held:
            assert self._next is not None and self._highest is not None
            if self._next in self._held:
                packet, arrival = self._held.pop(self._next)
                out.append(self._emit(packet, self._next, arrival))
                self._next += 1
                continue
            if not force and self._highest - self._next < self.reorder_window:
                break
            # Give up on the missing packets: the receiver conceals them.
            first = min(self._held)
            self.stats.lost_packets += first - self._next
            self.stats.gaps += 1
            self._next = first
        return out

    def _emit(self, packet: RtpPacket, sequence: int, arrival: float) -> AudioPayload:
        if self._ts_base is None:
            self._ts_base = packet.timestamp
            self._ts_last = packet.timestamp
            self._ts_ext = 0
        else:
            assert self._ts_last is not None
            self._ts_ext += timestamp_delta(self._ts_last, packet.timestamp)
            self._ts_last = packet.timestamp
        self.stats.payloads += 1
        return AudioPayload(
            payload=packet.payload,
            timestamp=self._ts_ext,
            sequence=sequence,
            rtp_timestamp=packet.timestamp,
            ssrc=packet.ssrc,
            payload_type=packet.payload_type,
            marker=packet.marker,
            arrival=arrival,
        )


# -- G.711 and L16 ---------------------------------------------------------------

_LITTLE_ENDIAN = sys.byteorder == "little"


def _ulaw_decode(value: int) -> int:
    value = ~value & 0xFF
    sign = value & 0x80
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    sample = (((mantissa << 3) + 0x84) << exponent) - 0x84
    return -sample if sign else sample


def _alaw_decode(value: int) -> int:
    value ^= 0x55
    sign = value & 0x80
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    if exponent == 0:
        sample = (mantissa << 4) + 8
    else:
        sample = ((mantissa << 4) + 0x108) << (exponent - 1)
    return sample if sign else -sample


def _ulaw_encode(sample: int) -> int:
    sign = 0x80 if sample < 0 else 0
    magnitude = min(-sample if sign else sample, 32635) + 0x84
    exponent = min(max((magnitude >> 7).bit_length() - 1, 0), 7)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return ~(sign | (exponent << 4) | mantissa) & 0xFF


def _alaw_encode(sample: int) -> int:
    sign = 0x80 if sample >= 0 else 0
    magnitude = min(sample if sign else -sample - 1, 32767) >> 3
    if magnitude < 32:
        code = magnitude >> 1
    else:
        exponent = min(magnitude.bit_length() - 5, 7)
        code = (exponent << 4) | ((magnitude >> exponent) & 0x0F)
    return (sign | code) ^ 0x55


_ULAW_TABLE = array.array("h", (_ulaw_decode(v) for v in range(256)))
_ALAW_TABLE = array.array("h", (_alaw_decode(v) for v in range(256)))
_ENCODE_TABLES: dict[str, bytes] = {}
_encode_lock = threading.Lock()


def _encode_table(name: str) -> bytes:
    """65536-entry lookup from an s16 sample (as unsigned) to its G.711 byte."""
    table = _ENCODE_TABLES.get(name)
    if table is None:
        with _encode_lock:
            table = _ENCODE_TABLES.get(name)
            if table is None:
                encode = _ulaw_encode if name == "pcmu" else _alaw_encode
                table = bytes(encode(v - 65536 if v >= 32768 else v) for v in range(65536))
                _ENCODE_TABLES[name] = table
    return table


def _to_le_bytes(samples: array.array) -> bytes:
    if not _LITTLE_ENDIAN:
        samples.byteswap()
    return samples.tobytes()


def decode_pcm(codec: AudioCodec | str, payload: bytes) -> bytes:
    """Decode a PCMU, PCMA or L16 payload to s16 little-endian PCM (channels interleaved)."""
    name = codec if isinstance(codec, str) else codec.name
    if name == "pcmu":
        return _to_le_bytes(array.array("h", (_ULAW_TABLE[b] for b in payload)))
    if name == "pcma":
        return _to_le_bytes(array.array("h", (_ALAW_TABLE[b] for b in payload)))
    if name == "l16":
        samples = array.array("h")
        samples.frombytes(payload[: len(payload) & ~1])
        if _LITTLE_ENDIAN:  # L16 is network byte order
            samples.byteswap()
        return samples.tobytes()
    raise AudioRtpConfigError(f"{name} payloads are not PCM; they are decoded by a codec library")


def _encode_g711(name: str, pcm: bytes) -> bytes:
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) & ~1])
    if not _LITTLE_ENDIAN:
        samples.byteswap()
    table = _encode_table(name)
    return bytes(table[s & 0xFFFF] for s in samples)


def encode_pcmu(pcm: bytes) -> bytes:
    """s16 little-endian PCM to G.711 µ-law."""
    return _encode_g711("pcmu", pcm)


def encode_pcma(pcm: bytes) -> bytes:
    """s16 little-endian PCM to G.711 A-law."""
    return _encode_g711("pcma", pcm)


def encode_l16(pcm: bytes) -> bytes:
    """s16 little-endian PCM to L16 (network byte order)."""
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) & ~1])
    if _LITTLE_ENDIAN:
        samples.byteswap()
    return samples.tobytes()


# -- Opus framing ----------------------------------------------------------------

# Frame duration in 48 kHz samples by TOC configuration (RFC 6716 table 2).
_OPUS_FRAME_SAMPLES = (
    [480, 960, 1920, 2880] * 3  # SILK-only: 10, 20, 40, 60 ms
    + [480, 960] * 2  # hybrid: 10, 20 ms
    + [120, 240, 480, 960] * 4  # CELT-only: 2.5, 5, 10, 20 ms
)


def opus_packet_samples(packet: bytes) -> int:
    """Duration of one Opus packet in 48 kHz samples, from its TOC byte.

    Raises:
        ValueError: the packet is empty or its frame count is invalid.
    """
    if not packet:
        raise ValueError("empty Opus packet")
    toc = packet[0]
    per_frame = _OPUS_FRAME_SAMPLES[toc >> 3]
    code = toc & 0x03
    if code == 0:
        frames = 1
    elif code in (1, 2):
        frames = 2
    else:
        if len(packet) < 2:
            raise ValueError("Opus code-3 packet without a frame count byte")
        frames = packet[1] & 0x3F
        if frames == 0:
            raise ValueError("Opus code-3 packet with zero frames")
    samples = frames * per_frame
    if samples > 5760:  # 120 ms, the most one packet may hold
        raise ValueError(f"Opus packet of {samples} samples exceeds 120 ms")
    return samples


# -- Sending ---------------------------------------------------------------------


class AudioRtpPacketizer:
    """Wrap one encoded audio payload per RTP packet (RFC 7587 / RFC 3551)."""

    def __init__(
        self,
        payload_type: int,
        *,
        ssrc: int | None = None,
        initial_sequence: int | None = None,
        initial_timestamp: int | None = None,
    ) -> None:
        self.payload_type = payload_type
        self.ssrc = random.getrandbits(32) if ssrc is None else ssrc
        self.sequence = random.getrandbits(16) if initial_sequence is None else initial_sequence
        self.timestamp = random.getrandbits(32) if initial_timestamp is None else initial_timestamp
        self._first = True

    def packetize(self, payload: bytes, samples: int) -> bytes:
        """One RTP packet for *payload*, then advance the clock by *samples* (RTP clock units)."""
        packet = RtpPacket(
            payload_type=self.payload_type,
            sequence=self.sequence,
            timestamp=self.timestamp,
            ssrc=self.ssrc,
            payload=payload,
            marker=self._first,  # first packet of a talkspurt
        ).serialize()
        self._first = False
        self.sequence = (self.sequence + 1) & 0xFFFF
        self.timestamp = (self.timestamp + samples) & 0xFFFFFFFF
        return packet

    def skip(self, samples: int) -> None:
        """Advance the clock over *samples* of silence sent as nothing; the next packet starts a talkspurt."""
        self.timestamp = (self.timestamp + samples) & 0xFFFFFFFF
        self._first = True


# -- Receiving -------------------------------------------------------------------


class UdpAudioRtpReceiver(UdpDatagramReceiver):
    """Receive one RTP audio stream on a socket thread.

    Each in-order payload goes to *on_payload* on the socket thread; it must
    not block. A payload type that contradicts *codec* stops the receiver and
    calls *on_error* once with the :class:`AudioRtpConfigError` (also kept in
    :attr:`error`): it is a configuration error, never decoded as something else.
    """

    THREAD_NAME = "rtp-audio-rx"
    DESCRIPTION = "audio/RTP"

    def __init__(
        self,
        host: str = "0.0.0.0",  # noqa: S104 - the sender pushes to this host
        port: int = 5004,
        *,
        codec: AudioCodec | str = "opus",
        on_payload: Callable[[AudioPayload], None] | None = None,
        on_error: Callable[[AudioRtpConfigError], None] | None = None,
        payload_type: int | None = None,
        reorder_window: int = DEFAULT_REORDER_WINDOW,
        allowed_source: str | None = None,
        interface: str | None = None,
        receive_buffer_bytes: int = 1024 * 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(host, port, receive_buffer_bytes=receive_buffer_bytes, interface=interface)
        self.depayloader = AudioDepayloader(
            codec, payload_type=payload_type, reorder_window=reorder_window, clock=clock
        )
        self.on_payload = on_payload
        self.on_error = on_error
        self.allowed_source = allowed_source
        self.error: AudioRtpConfigError | None = None
        self._clock = clock
        self._lock = threading.Lock()
        self._rejected = 0
        self._bytes = 0
        self._packets = 0
        self._source: str | None = None
        self._last_packet_at: float | None = None

    @property
    def codec(self) -> AudioCodec:
        return self.depayloader.codec

    def handle_datagram(self, data: bytes, source_ip: str) -> list[AudioPayload]:
        """Process one datagram (the socket thread's body; callable from tests)."""
        if self.error is not None:
            return []
        if self.allowed_source is not None and source_ip != self.allowed_source:
            with self._lock:
                self._rejected += 1
            return []
        try:
            packet = RtpPacket.parse(data)
        except RtpParseError:
            with self._lock:
                self._rejected += 1
            return []
        if packet.payload_type in _RTCP_PAYLOAD_TYPES:
            with self._lock:
                self._rejected += 1
            return []
        try:
            with self._lock:
                payloads = self.depayloader.push(packet)
                self._packets += 1
                self._bytes += len(data)
                self._source = source_ip
                self._last_packet_at = self._clock()
        except AudioRtpConfigError as exc:
            if self._packets:
                # The stream already carried the configured codec: this is a
                # stray comfort-noise or telephone-event packet, not a wrong codec.
                with self._lock:
                    self._rejected += 1
                logger.debug("Skipping RTP payload type %d from %s: %s", packet.payload_type, source_ip, exc)
                return []
            self.error = exc
            logger.error("Refusing RTP audio from %s: %s", source_ip, exc)
            # Stop reading: this socket carries something it was not configured for.
            self._stop.set()
            if self.on_error is not None:
                self.on_error(exc)
            return []
        if self.on_payload is not None:
            for payload in payloads:
                self.on_payload(payload)
        return payloads

    def stats(self) -> AudioRtpStats:
        with self._lock:
            snapshot = AudioRtpStats(**{**self.depayloader.stats.__dict__})
            snapshot.packets = self._packets
            snapshot.bytes = self._bytes
            snapshot.rejected_packets = self._rejected
            snapshot.source = self._source
            if self._last_packet_at is not None:
                snapshot.last_packet_age_s = self._clock() - self._last_packet_at
        return snapshot


__all__ = [
    "AUDIO_CODECS",
    "DEFAULT_OPUS_PAYLOAD_TYPE",
    "DEFAULT_REORDER_WINDOW",
    "OPUS_CLOCK_RATE",
    "STATIC_AUDIO_PAYLOAD_TYPES",
    "AudioCodec",
    "AudioDepayloader",
    "AudioPayload",
    "AudioRtpConfigError",
    "AudioRtpPacketizer",
    "AudioRtpStats",
    "UdpAudioRtpReceiver",
    "check_payload_type",
    "decode_pcm",
    "encode_l16",
    "encode_pcma",
    "encode_pcmu",
    "get_codec",
    "opus_packet_samples",
]
