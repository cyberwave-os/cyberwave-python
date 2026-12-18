"""Audio over RTP, stdlib only: parsing, ordering, payload-type checks, G.711/L16, Opus framing.

Nothing here imports PyAV or aiortc, so it runs on a bare install.
"""

from __future__ import annotations

import array
import math
import socket
import sys
import time

import pytest

from cyberwave.sensor import rtp, rtp_h264
from cyberwave.sensor.gst_sources import audio_source_for_url
from cyberwave.sensor.rtp import RtpPacket, UdpRtpSender, is_multicast_address, timestamp_delta
from cyberwave.sensor.rtp_audio import (
    AudioDepayloader,
    AudioRtpConfigError,
    AudioRtpPacketizer,
    UdpAudioRtpReceiver,
    decode_pcm,
    encode_l16,
    encode_pcma,
    encode_pcmu,
    opus_packet_samples,
)

# A 20 ms CELT-only Opus frame (TOC config 31, code 0) and filler bytes.
OPUS_20MS = bytes([0xF8]) + b"\x01\x02\x03"


def _rtp(seq: int, ts: int, *, pt: int = 111, ssrc: int = 0x1234, payload: bytes = OPUS_20MS) -> RtpPacket:
    return RtpPacket(payload_type=pt, sequence=seq & 0xFFFF, timestamp=ts & 0xFFFFFFFF, ssrc=ssrc, payload=payload)


def _seqs(out: list) -> list[int]:
    return [p.sequence for p in out]


def test_rtp_h264_keeps_exporting_the_shared_rtp_layer() -> None:
    assert rtp_h264.RtpPacket is rtp.RtpPacket
    assert rtp_h264.sequence_delta is rtp.sequence_delta
    assert rtp_h264.parse_bind is rtp.parse_bind
    assert issubclass(rtp_h264.UdpRtpReceiver, rtp.UdpDatagramReceiver)


def test_the_audio_rtp_modules_import_without_pyav() -> None:
    # This test file itself imports only stdlib-backed modules.
    for name in ("cyberwave.sensor.rtp", "cyberwave.sensor.rtp_audio"):
        module = sys.modules[name]
        source = open(module.__file__ or "").read()
        assert "import av" not in source and "aiortc" not in source.split('"""', 2)[-1]


def test_packets_come_out_in_order_with_extended_timestamps() -> None:
    depay = AudioDepayloader("opus", reorder_window=0)
    out = []
    for i in range(3):
        out += depay.push(_rtp(100 + i, 5000 + 960 * i))
    assert _seqs(out) == [100, 101, 102]
    assert [p.timestamp for p in out] == [0, 960, 1920]
    assert out[0].payload == OPUS_20MS


def test_sequence_and_timestamp_wrap() -> None:
    depay = AudioDepayloader("opus", reorder_window=2)
    out = []
    base_ts = 0xFFFFFFFF - 960
    for i, seq in enumerate((65534, 65535, 0, 1)):
        out += depay.push(_rtp(seq, base_ts + 960 * i))
    out += depay.flush()
    assert _seqs(out) == [65534, 65535, 65536, 65537]
    assert [p.timestamp for p in out] == [0, 960, 1920, 2880]
    assert depay.stats.lost_packets == 0
    assert timestamp_delta(0xFFFFFFF0, 0x10) == 0x20


def test_reordering_inside_the_window_is_repaired() -> None:
    depay = AudioDepayloader("opus", reorder_window=3)
    out = []
    for seq in (10, 12, 11, 13):
        out += depay.push(_rtp(seq, 960 * seq))
    assert _seqs(out) == [10, 11, 12, 13]
    assert depay.stats.reordered_packets == 1
    assert depay.stats.lost_packets == 0


def test_a_gap_is_counted_and_left_to_the_receiver() -> None:
    depay = AudioDepayloader("opus", reorder_window=2)
    out = []
    for seq in (1, 2, 5, 6, 7):
        out += depay.push(_rtp(seq, 960 * seq))
    assert _seqs(out) == [1, 2, 5, 6, 7]
    assert depay.stats.lost_packets == 2 and depay.stats.gaps == 1
    # The timestamps keep the gap: the receiver conceals it.
    assert out[2].timestamp - out[1].timestamp == 3 * 960
    # Arriving after the window moved on, it is dropped, never replayed.
    assert depay.push(_rtp(3, 960 * 3)) == []
    assert depay.stats.late_packets == 1


def test_duplicates_and_new_streams() -> None:
    depay = AudioDepayloader("opus", reorder_window=0)
    assert len(depay.push(_rtp(1, 0))) == 1
    assert depay.push(_rtp(1, 0)) == []
    assert depay.stats.late_packets + depay.stats.duplicate_packets == 1
    out = depay.push(_rtp(900, 77, ssrc=0x9999))
    assert _seqs(out) == [900] and out[0].timestamp == 0
    assert depay.stats.ssrc_changes == 1


@pytest.mark.parametrize(
    ("codec", "pt", "hint"),
    [
        ("opus", 0, "codec='pcmu'"),
        ("opus", 8, "codec='pcma'"),
        ("pcmu", 8, "codec='pcma'"),
        ("pcmu", 111, "codec="),
        ("pcma", 9, "G722"),
    ],
)
def test_a_payload_type_that_is_not_the_codec_is_refused(codec: str, pt: int, hint: str) -> None:
    depay = AudioDepayloader(codec)
    with pytest.raises(AudioRtpConfigError, match="codec=") as info:
        depay.push(_rtp(1, 0, pt=pt))
    assert hint in str(info.value)
    assert depay.stats.payloads == 0, "nothing is decoded as something else"


def test_a_pinned_payload_type_must_match() -> None:
    depay = AudioDepayloader("opus", payload_type=96)
    assert depay.push(_rtp(1, 0, pt=96))
    with pytest.raises(AudioRtpConfigError, match="payload_type=96"):
        depay.push(_rtp(2, 960, pt=97))


def test_the_receiver_stops_on_a_config_error_and_ignores_rtcp() -> None:
    errors: list[Exception] = []
    got: list = []
    receiver = UdpAudioRtpReceiver(codec="opus", on_payload=got.append, on_error=errors.append, reorder_window=0)
    rtcp = bytes([0x80, 200]) + b"\x00" * 26  # a sender report muxed on the port
    assert receiver.handle_datagram(rtcp, "10.0.0.1") == []
    receiver.handle_datagram(_rtp(1, 0, pt=0).serialize(), "10.0.0.1")
    receiver.handle_datagram(_rtp(2, 960).serialize(), "10.0.0.1")
    assert got == [] and len(errors) == 1
    assert "codec='pcmu'" in str(receiver.error)
    stats = receiver.stats()
    assert stats.rejected_packets == 1 and stats.packets == 0


@pytest.mark.parametrize("side_pt", [13, 101])  # comfort noise, telephone-event
def test_a_stray_payload_type_mid_stream_is_skipped_not_fatal(side_pt: int) -> None:
    errors: list[Exception] = []
    got: list = []
    receiver = UdpAudioRtpReceiver(codec="pcmu", on_payload=got.append, on_error=errors.append, reorder_window=0)
    good = encode_pcmu(b"\0\0" * 160)
    for seq in range(1, 4):
        receiver.handle_datagram(_rtp(seq, 160 * seq, pt=0, payload=good).serialize(), "10.0.0.1")
    receiver.handle_datagram(_rtp(4, 640, pt=side_pt, payload=b"\x01\x02\x03\x04").serialize(), "10.0.0.1")
    for seq in range(5, 8):
        receiver.handle_datagram(_rtp(seq, 160 * seq, pt=0, payload=good).serialize(), "10.0.0.1")
    assert errors == [] and receiver.error is None
    assert len(got) == 6
    stats = receiver.stats()
    assert stats.rejected_packets == 1 and stats.packets == 6


def test_g711_round_trip_stays_within_quantisation() -> None:
    samples = array.array("h", (int(12000 * math.sin(i / 7)) for i in range(800)))
    pcm = samples.tobytes()
    for encode, codec in ((encode_pcmu, "pcmu"), (encode_pcma, "pcma")):
        encoded = encode(pcm)
        assert len(encoded) == len(samples)
        decoded = array.array("h")
        decoded.frombytes(decode_pcm(codec, encoded))
        worst = max(abs(a - b) for a, b in zip(samples, decoded))
        assert worst <= 12000 // 16 + 64, (codec, worst)


def test_l16_is_network_byte_order() -> None:
    pcm = array.array("h", [1, -2, 0x1234]).tobytes()
    wire = encode_l16(pcm)
    assert wire == b"\x00\x01\xff\xfe\x12\x34"
    assert decode_pcm("l16", wire) == pcm


@pytest.mark.parametrize(
    ("packet", "samples"),
    [
        (bytes([0xF8]), 960),  # CELT 20 ms
        (bytes([0x08]), 960),  # SILK NB 20 ms
        (bytes([0x18]), 2880),  # SILK NB 60 ms
        (bytes([0x71]), 960),  # hybrid 10 ms (config 14), code 1: two frames
        (bytes([0xF3, 0x04]), 4 * 480),  # CELT 10 ms (config 30), code 3, four frames
    ],
)
def test_opus_packet_duration_from_the_toc(packet: bytes, samples: int) -> None:
    assert opus_packet_samples(packet) == samples


def test_opus_packets_that_cannot_be_timed_are_refused() -> None:
    with pytest.raises(ValueError):
        opus_packet_samples(b"")
    with pytest.raises(ValueError):
        opus_packet_samples(bytes([0xFB, 0x00]))


def test_the_packetizer_emits_rtp_that_parses() -> None:
    packetizer = AudioRtpPacketizer(111, ssrc=7, initial_sequence=65535, initial_timestamp=0)
    first = RtpPacket.parse(packetizer.packetize(OPUS_20MS, 960))
    second = RtpPacket.parse(packetizer.packetize(OPUS_20MS, 960))
    assert (first.payload_type, first.sequence, first.timestamp, first.marker) == (111, 65535, 0, True)
    assert (second.sequence, second.timestamp, second.marker) == (0, 960, False)
    assert second.payload == OPUS_20MS


def test_loopback_socket_receives_in_order() -> None:
    got: list = []
    receiver = UdpAudioRtpReceiver("127.0.0.1", 0, codec="pcmu", on_payload=got.append, reorder_window=1)
    receiver.start()
    try:
        host, port = receiver.address
        sender = UdpRtpSender(host, port)
        packetizer = AudioRtpPacketizer(0)
        for _ in range(5):
            sender.send(packetizer.packetize(encode_pcmu(b"\x00\x00" * 160), 160))
        deadline = time.monotonic() + 2
        while len(got) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        sender.close()
    finally:
        receiver.stop()
    assert len(got) >= 4
    assert [p.timestamp for p in got[:4]] == [0, 160, 320, 480]
    assert receiver._sock is None, "stop closes the socket"


def test_multicast_addresses_are_recognised() -> None:
    assert is_multicast_address("239.1.2.3") and is_multicast_address("ff02::1")
    assert not is_multicast_address("0.0.0.0") and not is_multicast_address("intercom.local")


def test_a_busy_port_raises_on_start() -> None:
    holder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    holder.bind(("127.0.0.1", 0))
    try:
        receiver = UdpAudioRtpReceiver("127.0.0.1", holder.getsockname()[1])
        receiver._open_socket = lambda: (_ for _ in ()).throw(OSError("in use"))  # type: ignore[method-assign]
        with pytest.raises(OSError):
            receiver.start()
    finally:
        holder.close()


def test_rtsp_audio_fragments() -> None:
    forward, forwarded = audio_source_for_url("rtsp://u:p@10.0.0.9/audio", codec="opus")
    assert forwarded and "rtpopusdepay" in forward and "decodebin" not in forward
    assert "cw_audio_appsink" in forward
    decoded, forwarded = audio_source_for_url("rtsp://10.0.0.9/audio", rate_hz=16000)
    assert not forwarded and "decodebin" in decoded and "rate=16000" in decoded
    with pytest.raises(ValueError):
        audio_source_for_url("rtp://0.0.0.0:5004")
    with pytest.raises(ValueError):
        audio_source_for_url("rtsp://x/y", codec="mp3")


def test_opus_bus_framing_round_trips() -> None:
    from cyberwave.sensor.opus_frames import opus_channel_for, pack_opus_frame, unpack_opus_frame

    sample = pack_opus_frame(OPUS_20MS, 2**40 + 960, 960)
    assert unpack_opus_frame(sample) == (2**40 + 960, 960, OPUS_20MS)
    assert len(sample) == 12 + len(OPUS_20MS)
    with pytest.raises(ValueError):
        unpack_opus_frame(sample[:12])
    assert opus_channel_for("audio/mic_array") == "audio_opus/mic_array"
    assert opus_channel_for("custom/front") == "custom/front_opus"
