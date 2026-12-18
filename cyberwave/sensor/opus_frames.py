"""Opus packets on the Zenoh data bus: channel names and per-sample framing (stdlib only).

A microphone publishes its Opus packets, the same bytes it sends to WebRTC, on
``audio_opus/<sensor>``, next to the PCM16 ``audio/<sensor>`` channel that
existing consumers read. Opus is the preferred way to move audio between
containers: nothing is decoded on the producer, and a 20 ms packet is about
40-160 bytes instead of 1,920 for 48 kHz mono PCM. The ``audio_opus`` base is
deliberately not under ``audio/``: worker hooks subscribe ``audio/**`` and
expect PCM.

Each bus sample carries one Opus packet (RFC 7587 framing, one packet per
sample) behind a 12-byte header:

=======  =======  =========================================================
Offset   Type     Field
=======  =======  =========================================================
0        u64 LE   ``pts``: 48 kHz samples since the stream started. A jump
                  larger than the previous packet's duration is a gap the
                  decoder should conceal.
8        u32 LE   ``duration``: 48 kHz samples in this packet (from its TOC).
12       bytes    The Opus packet, unchanged.
=======  =======  =========================================================

The channel's bus metadata says ``{"encoding": "opus", "framing":
"cw_opus_v1", "sample_rate_hz": 48000, "channels": n}``.
"""

from __future__ import annotations

import struct
from typing import NamedTuple

#: Channel base for Opus, next to ``audio`` (PCM16).
OPUS_CHANNEL_BASE = "audio_opus"
#: Value of the ``framing`` metadata key.
OPUS_FRAMING = "cw_opus_v1"
_HEADER = struct.Struct("<QI")
HEADER_SIZE = _HEADER.size


class OpusFrame(NamedTuple):
    pts: int
    duration: int
    packet: bytes


def opus_channel_for(pcm_channel: str) -> str:
    """The Opus channel next to a PCM channel: ``audio/<x>`` -> ``audio_opus/<x>``.

    Any other channel name (an explicit ``audio_channel`` in twin metadata)
    gets an ``_opus`` suffix on its last segment.
    """
    base, sep, rest = pcm_channel.partition("/")
    if base == "audio" and sep:
        return f"{OPUS_CHANNEL_BASE}/{rest}"
    return f"{pcm_channel}_opus"


def opus_channel_metadata(channels: int) -> dict[str, object]:
    return {
        "encoding": "opus",
        "framing": OPUS_FRAMING,
        "sample_rate_hz": 48_000,
        "channels": channels,
    }


def pack_opus_frame(packet: bytes, pts: int, duration: int) -> bytes:
    """One bus sample for *packet* (see the module docstring)."""
    return _HEADER.pack(pts & 0xFFFFFFFFFFFFFFFF, duration) + bytes(packet)


def unpack_opus_frame(sample: bytes | bytearray | memoryview) -> OpusFrame:
    """Split a bus sample into ``(pts, duration, packet)``.

    Raises:
        ValueError: the sample is shorter than the header or carries no packet.
    """
    data = bytes(sample)
    if len(data) <= HEADER_SIZE:
        raise ValueError(f"Opus bus sample too short ({len(data)} bytes)")
    pts, duration = _HEADER.unpack_from(data)
    return OpusFrame(pts, duration, data[HEADER_SIZE:])


__all__ = [
    "HEADER_SIZE",
    "OPUS_CHANNEL_BASE",
    "OPUS_FRAMING",
    "OpusFrame",
    "opus_channel_for",
    "opus_channel_metadata",
    "pack_opus_frame",
    "unpack_opus_frame",
]
