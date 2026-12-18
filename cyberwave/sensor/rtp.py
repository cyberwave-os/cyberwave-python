"""Codec-agnostic RTP over UDP: RFC 3550 parsing and a socket receiver thread.

Shared by the H.264 ingest (:mod:`cyberwave.sensor.rtp_h264`) and the audio
ingest (:mod:`cyberwave.sensor.rtp_audio`). Stdlib only, so it imports and is
tested without PyAV, aiortc or GStreamer.

* :class:`RtpPacket` parses and serialises one RTP packet (padding and header
  extension stripped on parse).
* :func:`sequence_delta` is the signed distance between 16-bit sequence
  numbers, wrap included.
* :class:`UdpDatagramReceiver` owns the socket and its thread: bind (IPv4 or
  IPv6), join a multicast group when the bind address is one, a short receive
  timeout so :meth:`~UdpDatagramReceiver.stop` is prompt, and one
  :meth:`~UdpDatagramReceiver.handle_datagram` call per datagram, which
  subclasses implement.
* :class:`UdpRtpSender` sends RTP packets to one ``host:port``.
"""

from __future__ import annotations

import contextlib
import ipaddress
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass

from typing_extensions import Self

logger = logging.getLogger(__name__)

RTP_VERSION = 2
RTP_HEADER_SIZE = 12
#: RTP clock rate of video (RFC 3551).
VIDEO_CLOCK_HZ = 90_000

# A sequence number this far *behind* the last one is not a late packet but a
# sender restart that kept its SSRC (otherwise every packet would be discarded
# as "reordered" until the counter caught up: up to 32768 packets of freeze).
RESYNC_BACKWARD_JUMP = 100


class RtpParseError(ValueError):
    """A datagram is not a well-formed RTP version 2 packet."""


@dataclass(frozen=True)
class RtpPacket:
    """One RTP packet with padding and header extension already stripped."""

    payload_type: int
    sequence: int
    timestamp: int
    ssrc: int
    payload: bytes
    marker: bool = False
    padding: bool = False
    extension: bool = False
    csrcs: tuple[int, ...] = ()
    extension_profile: int | None = None
    extension_data: bytes = b""

    @classmethod
    def parse(cls, data: bytes) -> RtpPacket:
        if len(data) < RTP_HEADER_SIZE:
            raise RtpParseError(f"datagram too short for RTP ({len(data)} bytes)")
        b0, b1, sequence, timestamp, ssrc = struct.unpack_from("!BBHII", data)
        version = b0 >> 6
        if version != RTP_VERSION:
            raise RtpParseError(f"RTP version {version}, expected 2")
        padding = bool(b0 & 0x20)
        extension = bool(b0 & 0x10)
        csrc_count = b0 & 0x0F
        marker = bool(b1 & 0x80)
        payload_type = b1 & 0x7F

        offset = RTP_HEADER_SIZE
        end = len(data)
        if offset + 4 * csrc_count > end:
            raise RtpParseError("CSRC list runs past the end of the datagram")
        csrcs = struct.unpack_from(f"!{csrc_count}I", data, offset)
        offset += 4 * csrc_count

        extension_profile: int | None = None
        extension_data = b""
        if extension:
            if offset + 4 > end:
                raise RtpParseError("header extension runs past the datagram")
            extension_profile, words = struct.unpack_from("!HH", data, offset)
            offset += 4
            if offset + 4 * words > end:
                raise RtpParseError("header extension runs past the datagram")
            extension_data = bytes(data[offset : offset + 4 * words])
            offset += 4 * words

        if padding:
            pad = data[-1]
            if pad == 0 or offset + pad > end:
                raise RtpParseError(f"invalid RTP padding length {pad}")
            end -= pad

        return cls(
            payload_type=payload_type,
            sequence=sequence,
            timestamp=timestamp,
            ssrc=ssrc,
            payload=bytes(data[offset:end]),
            marker=marker,
            padding=padding,
            extension=extension,
            csrcs=tuple(csrcs),
            extension_profile=extension_profile,
            extension_data=extension_data,
        )

    def serialize(self) -> bytes:
        """Encode without padding (the packetizers never need it)."""
        b0 = (RTP_VERSION << 6) | (0x10 if self.extension else 0) | len(self.csrcs)
        b1 = (0x80 if self.marker else 0) | (self.payload_type & 0x7F)
        header = struct.pack(
            "!BBHII",
            b0,
            b1,
            self.sequence & 0xFFFF,
            self.timestamp & 0xFFFFFFFF,
            self.ssrc & 0xFFFFFFFF,
        )
        header += b"".join(struct.pack("!I", csrc) for csrc in self.csrcs)
        if self.extension:
            ext = self.extension_data
            if len(ext) % 4:
                raise ValueError("RTP header extension must be a multiple of 4 bytes")
            header += struct.pack("!HH", self.extension_profile or 0, len(ext) // 4)
            header += ext
        return header + self.payload


def sequence_delta(previous: int, current: int) -> int:
    """Signed distance between 16-bit RTP sequence numbers (handles wrap)."""
    delta = (current - previous) & 0xFFFF
    return delta - 0x10000 if delta >= 0x8000 else delta


def timestamp_delta(previous: int, current: int) -> int:
    """Signed distance between 32-bit RTP timestamps (handles wrap)."""
    delta = (current - previous) & 0xFFFFFFFF
    return delta - 0x100000000 if delta >= 0x80000000 else delta


def is_dynamic_payload_type(payload_type: int) -> bool:
    return 96 <= payload_type <= 127


def parse_bind(value: str, *, default_port: int = 5600) -> tuple[str, int]:
    """``host:port`` / ``host`` / ``:port`` -> (host, port)."""
    value = value.strip()
    host, sep, port_text = value.rpartition(":")
    if not sep:
        host, port_text = value, ""
    host = host.strip("[]") or "0.0.0.0"  # noqa: S104 - listening for a push is the point
    port = int(port_text) if port_text else default_port
    if not 0 <= port <= 65535:
        raise ValueError(f"port out of range: {port}")
    return host, port


def is_multicast_address(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_multicast
    except ValueError:
        return False


class UdpDatagramReceiver:
    """A bound UDP socket and the thread that reads it.

    Subclasses implement :meth:`handle_datagram`, which runs on the socket
    thread for every datagram (and can be called directly from tests). When
    *host* is a multicast address the socket binds the group's port on every
    interface and joins the group (on *interface*, or the default one).
    """

    #: Name of the socket thread (also used in the "listening" log line).
    THREAD_NAME = "rtp-rx"
    #: What the log line says is being received.
    DESCRIPTION = "RTP"

    def __init__(
        self,
        host: str = "0.0.0.0",  # noqa: S104 - the sender pushes to this host
        port: int = 5600,
        *,
        receive_buffer_bytes: int = 4 * 1024 * 1024,
        interface: str | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.receive_buffer_bytes = receive_buffer_bytes
        self.interface = interface
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def address(self) -> tuple[str, int]:
        """The bound address (useful with port 0)."""
        if self._sock is None:
            return self.host, self.port
        host, port = self._sock.getsockname()[:2]
        return host, port

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def start(self) -> None:
        """Bind and start the socket thread. Idempotent; raises ``OSError`` when the bind fails."""
        if self._thread is not None:
            return
        sock = self._open_socket()
        self._sock = sock
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self.THREAD_NAME, daemon=True)
        self._thread.start()
        effective = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        logger.info(
            "listening for %s on udp://%s:%d (SO_RCVBUF=%d%s)",
            self.DESCRIPTION,
            *self.address,
            effective,
            f", multicast group {self.host}" if is_multicast_address(self.host) else "",
        )

    def _open_socket(self) -> socket.socket:
        multicast = is_multicast_address(self.host)
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.receive_buffer_bytes)
            if multicast:
                # Bind the group's port on every interface, then join the group.
                sock.bind(("::" if family == socket.AF_INET6 else "", self.port))
                if family == socket.AF_INET6:
                    index = socket.if_nametoindex(self.interface) if self.interface else 0
                    mreq6 = socket.inet_pton(socket.AF_INET6, self.host) + struct.pack("@I", index)
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_JOIN_GROUP, mreq6)
                else:
                    iface = socket.inet_aton(self.interface or "0.0.0.0")
                    mreq = socket.inet_aton(self.host) + iface
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            else:
                sock.bind((self.host, self.port))
            sock.settimeout(0.2)  # so stop() is honoured promptly
        except BaseException:
            sock.close()
            raise
        return sock

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the thread and close the socket. Idempotent."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        sock, self._sock = self._sock, None
        if sock is not None:
            sock.close()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _run(self) -> None:
        sock = self._sock
        assert sock is not None
        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(65535)
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                if self._stop.is_set():
                    return
                logger.exception("%s socket error", self.DESCRIPTION)
                time.sleep(0.1)
                continue
            try:
                self.handle_datagram(data, addr[0])
            except Exception:
                logger.exception("failed to process %s datagram", self.DESCRIPTION)

    def handle_datagram(self, data: bytes, source_ip: str) -> object:
        """Process one datagram. Runs on the socket thread."""
        raise NotImplementedError


class UdpRtpSender:
    """Send RTP datagrams to one ``host:port`` (unicast or multicast)."""

    def __init__(self, host: str, port: int, *, ttl: int = 16) -> None:
        self.host = host
        self.port = port
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._sock = socket.socket(family, socket.SOCK_DGRAM)
        if is_multicast_address(host) and family == socket.AF_INET:
            self._sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)
        self.packets = 0
        self.bytes = 0

    def send(self, datagram: bytes) -> None:
        try:
            self._sock.sendto(datagram, (self.host, self.port))
        except OSError as exc:
            # A listener that is not up yet (ICMP port unreachable) must not
            # end the sink: the next packet is tried again.
            logger.debug("RTP send to %s:%d failed: %s", self.host, self.port, exc)
            return
        self.packets += 1
        self.bytes += len(datagram)

    def close(self) -> None:
        self._sock.close()


__all__ = [
    "RESYNC_BACKWARD_JUMP",
    "RTP_HEADER_SIZE",
    "RTP_VERSION",
    "VIDEO_CLOCK_HZ",
    "RtpPacket",
    "RtpParseError",
    "UdpDatagramReceiver",
    "UdpRtpSender",
    "is_dynamic_payload_type",
    "is_multicast_address",
    "parse_bind",
    "sequence_delta",
    "timestamp_delta",
]
