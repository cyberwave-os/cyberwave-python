"""Base classes for WebRTC video streaming to the Cyberwave platform.

Provides :class:`BaseVideoTrack` (abstract video frame source) and
:class:`BaseVideoStreamer` (WebRTC peer-connection lifecycle, MQTT signaling,
automatic reconnection, and health-check reporting).  Concrete implementations
live in sibling modules (``camera_cv2``, ``camera_virtual``, ``camera_rs``,
``camera_sim``).
"""

import abc
import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCRtpSender,
    RTCSessionDescription,
    VideoStreamTrack,
)

from ..utils.source_time import CLOCK_ID_KEY, local_clock_id
from ..utils.time_reference import monotonic_seconds
from ._reconnect import (
    FAST_RECONNECT_ATTEMPTS,
    RECONNECT_BASE_DELAY,
    reconnect_backoff,
    signaling_ready,
)
from .answer_subscription import answer_topics, wait_for_subscriptions
from .hw_encoder import apply_h264_hw_patch
from .ice import DEFAULT_TURN_SERVERS, complete_ice_lite_answer, effective_ice_servers
from .ice_consent import ConsentWatch, apply_ice_consent_patch, watch_consent_expiry
from .loop_lag import EventLoopLagProbe
from .peer_close import close_peer_connection
from .rtp import VIDEO_CLOCK_HZ

if TYPE_CHECKING:
    from ..mqtt_client import CyberwaveMQTTClient
    from ..utils import TimeReference
else:
    EdgeHealthCheck = None

logger = logging.getLogger(__name__)

CONNECTION_LOSS_CONFIRMATION_CHECKS = 3

# How long a dead source may look alive. Matches the frontend's
# ``EDGE_HEALTH_STALE_TIMEOUT_SECONDS``. ``EdgeHealthCheck``'s own default stays
# 60 for drivers with a device-dependent liveness cadence.
SDK_EDGE_HEALTH_STALE_TIMEOUT_SECONDS = 30
SDK_EDGE_HEALTH_INTERVAL_SECONDS = 5

# What a client that cannot report SUBACKs waits for the answer subscriptions
# instead (``answer_subscription.ANSWER_SUBSCRIPTION_TIMEOUT_S`` otherwise).
ANSWER_SUBSCRIPTION_FALLBACK_S = 2.5


# We strip these video codecs so the mediasoup SFU picks H264 in its router
# codec priority order (VP8 > VP9 > H264). The SFU *does* support
# VP8 and VP9, but leaving them in the offer causes mediasoup to negotiate a
# codec Safari <14 cannot decode. If the SFU router order is ever changed to
# prefer H264, this filter can be removed entirely.
_STRIPPED_VIDEO_CODECS = frozenset({"VP8", "VP9"})


def _strip_vp8_video(sdp: str) -> str:
    """Remove VP8/VP9 (and their RTX) payload types from the video m-section.

    Discovers PTs by their ``a=rtpmap`` codec name so the filter stays correct
    across aiortc's default-codec reshuffles. Also drops every ``a=rtpmap``,
    ``a=fmtp`` and ``a=rtcp-fb`` line that would otherwise reference a stripped
    PT — Safari's SDP parser rejects such orphans.

    Bails out (returns the SDP untouched) when stripping would leave *any*
    ``m=video`` section without a surviving payload type. That prevents us
    from shipping a malformed offer with orphan PTs on the m-line, and lets
    the SFU reject the offer with a clear error instead.
    """
    joiner = "\r\n" if "\r\n" in sdp else "\n"
    lines = sdp.split(joiner)

    stripped_pts: set[str] = set()
    for line in lines:
        if not line.startswith("a=rtpmap:"):
            continue
        rest = line[len("a=rtpmap:") :]
        pt, _, codec_clock = rest.partition(" ")
        codec = codec_clock.split("/")[0].strip().upper()
        if codec in _STRIPPED_VIDEO_CODECS:
            stripped_pts.add(pt)

    # RTX payload types reference their apt via ``a=fmtp:<rtx_pt> apt=<pt>``.
    # Iterate until stable so RTX-chains (rare, non-standard) are still caught.
    while True:
        added = False
        for line in lines:
            if not line.startswith("a=fmtp:"):
                continue
            rest = line[len("a=fmtp:") :]
            pt, _, params = rest.partition(" ")
            if not params or pt in stripped_pts:
                continue
            for token in params.replace(";", " ").split():
                key, _, value = token.partition("=")
                if key.strip() == "apt" and value.strip() in stripped_pts:
                    stripped_pts.add(pt)
                    added = True
                    break
        if not added:
            break

    if not stripped_pts:
        return sdp

    # Safety check: if any m=video section would end up with no PTs left,
    # something is wrong upstream (aiortc failed to negotiate H264). Return
    # the SDP untouched rather than emit a malformed offer.
    in_video = False
    for line in lines:
        if line.startswith("m="):
            in_video = line.startswith("m=video")
        if not in_video or not line.startswith("m=video"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        if all(pt in stripped_pts for pt in parts[3:]):
            logger.warning(
                "SDP filter would strip every video PT (%s); leaving SDP "
                "untouched so the SFU fails visibly instead of receiving "
                "an offer with orphan payload types",
                ",".join(parts[3:]),
            )
            return sdp

    def _rewrite_m_video(line: str) -> str:
        parts = line.split()
        if len(parts) < 4:
            return line
        header, pts = parts[:3], parts[3:]
        kept = [pt for pt in pts if pt not in stripped_pts]
        return " ".join(header + kept)

    per_pt_prefixes = tuple(
        prefix.format(pt=pt)
        for pt in stripped_pts
        for prefix in ("a=rtpmap:{pt} ", "a=fmtp:{pt} ", "a=rtcp-fb:{pt} ")
    )

    in_video = False
    result: list[str] = []
    for line in lines:
        if line.startswith("m="):
            in_video = line.startswith("m=video")
        if in_video and line.startswith("m=video"):
            result.append(_rewrite_m_video(line))
            continue
        if in_video and line.startswith(per_pt_prefixes):
            continue
        result.append(line)

    return joiner.join(result)


def read_liveness_counter(track: Any) -> int:
    """Return the counter that proves a track's *source* is still delivering.

    Tracks with a freeze/cached-frame fallback expose ``captured_frame_count``,
    which only advances on a real capture; ``frame_count`` climbs regardless and
    would report an unplugged camera as healthy forever. Opt-in by attribute
    presence. Module-level because ``MultimediaStreamer`` keeps its own copy of
    the monitor loop.
    """
    captured = getattr(track, "captured_frame_count", None)
    if isinstance(captured, int):
        return captured
    return getattr(track, "frame_count", 0)


def mark_keyframe(frame: Any) -> None:
    """Ask the encoder to code *frame* as a keyframe, where PyAV allows it."""
    try:
        from av.video.frame import PictureType

        frame.pict_type = PictureType.I
    except (ImportError, AttributeError):
        pass
    try:
        frame.key_frame = 1
    except AttributeError:
        pass


class RtpClock:
    """RTP time of frames sent as they arrive: 90 kHz from the first, always rising."""

    def __init__(self) -> None:
        self._origin: Optional[float] = None
        self._last = -1

    def pts(self, seconds: float) -> int:
        """*seconds* (monotonic) as RTP time, at least one past the last."""
        if self._origin is None:
            self._origin = seconds
        self._last = max(
            self._last + 1, round((seconds - self._origin) * VIDEO_CLOCK_HZ)
        )
        return self._last


# =============================================================================
# Abstract Base Classes
# =============================================================================


class BaseVideoTrack(VideoStreamTrack, abc.ABC):
    """Abstract base class for video stream tracks.

    Subclasses must implement:
        - __init__: Initialize the video track with camera-specific configuration
        - recv: Receive and encode the next video frame
        - close: Release camera resources
    """

    @abc.abstractmethod
    def __init__(self):
        super().__init__()
        self.frame_count: int = 0
        self.frame_0_timestamp: Optional[float] = None
        self.frame_0_timestamp_monotonic: Optional[float] = None
        self.sync_frame_target: int = 30
        self.sync_frame_pts: Optional[int] = None
        self.sync_frame_timestamp: Optional[float] = None
        self.sync_frame_timestamp_monotonic: Optional[float] = None
        self.sync_frame_time_base_num: Optional[int] = None
        self.sync_frame_time_base_den: Optional[int] = None

        # Sync metadata, populated by extension if present
        self._sync_enabled: bool = False
        self._current_frame_index: int = 0
        self._current_pts: int = 0
        self._current_time_base_num: int = 1
        self._current_time_base_den: int = 30
        self._current_capture_wall_time: Optional[float] = None
        self._current_capture_monotonic: Optional[float] = None
        self._current_frame: Any = None

    def _store_frame_metadata_for_sync(
        self,
        frame_index: int,
        pts: int,
        time_base_num: int,
        time_base_den: int,
        capture_wall_time: Optional[float],
        capture_monotonic: Optional[float],
    ):
        """Store per-frame metadata for sync extension (if installed).

        This metadata is read by the sync extension when active.
        Called by concrete track implementations before returning the frame.

        Args:
            frame_index: Sender frame counter (0-indexed)
            pts: Media presentation timestamp
            time_base_num: Time base numerator
            time_base_den: Time base denominator
            capture_wall_time: Acquisition wall clock, or None for a placeholder
            capture_monotonic: Acquisition monotonic clock, or None for a placeholder
        """
        self._current_frame_index = frame_index
        self._current_pts = pts
        self._current_time_base_num = time_base_num
        self._current_time_base_den = time_base_den
        self._current_capture_wall_time = capture_wall_time
        self._current_capture_monotonic = capture_monotonic

    def _capture_timestamp(
        self, time_reference: Optional["TimeReference"] = None
    ) -> tuple[float, float]:
        """Timestamp at frame production: shared reference if provided, else OS clocks.

        When a ``TimeReference`` is supplied, returns its last ``update()`` snapshot
        (``read()`` is lock-free). Otherwise samples the same pair directly, off the
        same acquisition clock so both paths stamp in one domain.

        Returns:
            Tuple of (wall_clock_timestamp, monotonic_timestamp)
        """
        if time_reference is not None:
            return time_reference.read()
        return time.time(), monotonic_seconds()

    def _capture_sync_frame(
        self,
        timestamp: float,
        timestamp_monotonic: float,
        frame_index: int,
        pts: int,
        time_base_num: int,
        time_base_den: int,
    ):
        """Capture sync frame data at the exact moment of frame capture.

        This is used for the MQTT camera_sync_frame message which provides
        the anchor point for video/robot synchronization.

        Args:
            timestamp: Wall-clock timestamp when frame was captured
            timestamp_monotonic: Monotonic timestamp when frame was captured
            frame_index: Sender frame counter (0-indexed)
            pts: Media presentation timestamp (units depend on time_base)
            time_base_num: Time base numerator (e.g., 1 for 1/fps)
            time_base_den: Time base denominator (e.g., fps for 1/fps)
        """
        if frame_index == self.sync_frame_target and self.sync_frame_pts is None:
            self.sync_frame_pts = pts
            self.sync_frame_timestamp = timestamp
            self.sync_frame_timestamp_monotonic = timestamp_monotonic
            self.sync_frame_time_base_num = time_base_num
            self.sync_frame_time_base_den = time_base_den

    def _record_sent_frame(
        self,
        frame: Any,
        capture_wall_time: Optional[float],
        capture_monotonic: Optional[float],
        *,
        anchor: bool = True,
    ) -> None:
        """Sync bookkeeping for *frame* (its ``pts`` and ``time_base`` set), then count it.

        The first stamped frame from ``sync_frame_target`` on anchors the stream;
        a placeholder (no stamps) or ``anchor=False`` (a repeat) never does.
        """
        index = self.frame_count
        if index == 0:
            self.frame_0_timestamp = capture_wall_time
            self.frame_0_timestamp_monotonic = capture_monotonic
        sync = {
            "frame_index": index,
            "pts": frame.pts,
            "time_base_num": frame.time_base.numerator,
            "time_base_den": frame.time_base.denominator,
        }
        self._store_frame_metadata_for_sync(
            capture_wall_time=capture_wall_time,
            capture_monotonic=capture_monotonic,
            **sync,
        )
        if anchor and capture_wall_time is not None and capture_monotonic is not None:
            if self.sync_frame_pts is None and index > self.sync_frame_target:
                self.sync_frame_target = index
            self._capture_sync_frame(capture_wall_time, capture_monotonic, **sync)
        self.frame_count = index + 1

    def get_stream_attributes(self) -> Dict[str, Any]:
        """Get streaming attributes for the offer payload.

        Subclasses should override this to provide camera-specific attributes.

        Returns:
            Dictionary with stream attributes (width, height, fps, camera_type, etc.)
        """
        return {}

    @abc.abstractmethod
    async def recv(self):
        """Receive and encode the next video frame."""
        raise NotImplementedError("Subclasses must implement this method")

    @abc.abstractmethod
    def close(self):
        """Release camera resources."""
        raise NotImplementedError("Subclasses must implement this method")


#: The twin whose clock a camera stream aligns to: the robot it is docked under.
SYNC_REFERENCE_TWIN_UUID_KEY = "sync_reference_twin_uuid"


def add_stream_clock_id(
    payload: Dict[str, Any], reference_twin_uuid: Optional[str] = None
) -> Dict[str, Any]:
    """Declare the ``clock_id`` of a stream's monotonic stamps on *payload*.

    Video frames are stamped from
    :func:`~cyberwave.utils.time_reference.monotonic_seconds` (the video sync
    data's ``capture_monotonic_ns``, ``timestamp_monotonic``), the clock joint
    updates' ``source_timestamp_ns`` comes from. A matching ``clock_id`` means
    the two share a timebase; it does not by itself make a synced recording.

    *reference_twin_uuid* names the robot the stream aligns to, the camera's
    local master from rig discovery, and is declared as
    ``sync_reference_twin_uuid``. A recording uses the camera's frames on that
    robot's timeline only when both are declared and the ``clock_id`` values
    match. Both are left out when the clock can't be named.
    """
    clock_id = local_clock_id()
    if clock_id is None:
        return payload
    payload[CLOCK_ID_KEY] = clock_id
    if reference_twin_uuid:
        payload[SYNC_REFERENCE_TWIN_UUID_KEY] = str(reference_twin_uuid)
    return payload


class BaseVideoStreamer(abc.ABC):
    """Abstract base class for WebRTC video streaming to Cyberwave platform.

    Manages WebRTC peer connections, signaling, and automatic reconnection.

    Subclasses must implement:
        - initialize_track: Create and return the appropriate video track
    """

    def __init__(
        self,
        client: "CyberwaveMQTTClient",
        turn_servers: Optional[list] = None,
        twin_uuid: Optional[str] = None,
        time_reference: Optional["TimeReference"] = None,
        auto_reconnect: bool = True,
        enable_health_check: bool = True,
        camera_name: Optional[str] = None,
        stream_source: Optional[str] = None,
        stream_instance_id: Optional[str] = None,
        frontend_type: Optional[str] = None,
        record: bool = True,
    ):
        """Initialize the video streamer.

        Args:
            client: Cyberwave MQTT client instance
            turn_servers: Optional list of TURN server configurations
            twin_uuid: Optional UUID of the digital twin
            time_reference: Time reference for synchronization
            auto_reconnect: Whether to automatically reconnect on disconnection
            enable_health_check: Whether to enable automatic health check reporting (default: True)
            record: Initial value of the offer's ``recording`` flag, which is what
                tells the SFU whether to persist this stream. Pass ``False`` for a
                producer that must never be recorded — a stream whose ``twin_uuid``
                is a synthetic routing key rather than a real twin has nothing for
                a recording to belong to. An inbound ``start_video`` command still
                overrides this per run.
            camera_name: Sensor/camera identifier used for WebRTC signaling routing
                (MQTT offer ``sensor`` field). Omit only for non-recording or legacy
                paths; for recording, pass :attr:`cyberwave.twin.CameraTwin.default_camera_name`
                or an explicit per-stream name when a twin has multiple video streams.
            frontend_type: Track type sent in the WebRTC offer (e.g. "rgb", "depth").
                Must match what the browser consumer sends so the SFU can pair them.
                Defaults to None (SFU uses "rgb").
        """
        self.client = client
        self.twin_uuid: Optional[str] = twin_uuid
        #: The robot this stream aligns to, set by the driver from rig discovery.
        #: Declared with the stream's ``clock_id``; see :func:`add_stream_clock_id`.
        self.sync_reference_twin_uuid: Optional[str] = None
        self.camera_name: Optional[str] = camera_name
        self.stream_source: Optional[str] = stream_source
        self.stream_instance_id: Optional[str] = stream_instance_id
        self.frontend_type: Optional[str] = frontend_type
        self._video_encoder_name: Optional[str] = None
        self.auto_reconnect = auto_reconnect
        # Use explicit None check so empty list [] disables TURN servers
        self.turn_servers = (
            turn_servers if turn_servers is not None else DEFAULT_TURN_SERVERS
        )
        self.time_reference = time_reference
        self.enable_health_check = enable_health_check

        # WebRTC state
        self.pc: Optional[RTCPeerConnection] = None
        self.streamer: Optional[BaseVideoTrack] = None
        # The RTCRtpSender returned by pc.addTrack(), for callers that need live
        # send-side stats (e.g. RTCP receiver-report loss feedback for bitrate
        # adaptation) rather than routing everything through this class. Reset on
        # every (re)connect, since a new pc/addTrack pair means a new sender.
        self.sender: Optional[RTCRtpSender] = None

        # Answer handling state
        self._answer_received = False
        self._answer_data: Optional[Dict[str, Any]] = None

        # Reconnection state
        self._should_reconnect = False
        # Set when a monitor reconnect attempt failed and left pc None, so the
        # monitor keeps retrying instead of waiting for a pc that never comes.
        self._reconnect_pending = False
        # Set once the stream has connected (or a start/stop_video command has
        # taken over). Until then the run loop retries the first connect;
        # afterwards every retry belongs to the monitor.
        self._initial_connect_done = False
        self._is_running = False
        self._monitor_task: Optional[asyncio.Task] = None
        self._sync_frame_task: Optional[asyncio.Task] = None
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None

        # Recording state
        self._should_record = record

        # Health check state
        self._health_check: Optional[Any] = None
        self._health_monitor_task: Optional[asyncio.Task] = None
        self._last_frame_count = 0
        # Spontaneous-close diagnostics: ICE consent expiry on the current
        # peer connection, and how late the event loop wakes.
        self._consent_watch: Optional[ConsentWatch] = None
        self._loop_lag_probe: Optional[EventLoopLagProbe] = None
        self._bad_connection_checks = 0

    @abc.abstractmethod
    def initialize_track(self) -> BaseVideoTrack:
        """Initialize and return the video track.

        Subclasses must implement this to create the appropriate track type.
        """
        raise NotImplementedError("Subclasses must implement this method")

    def _reset_state(self):
        """Reset internal state for fresh connection."""
        self._answer_received = False
        self._answer_data = None
        self._bad_connection_checks = 0

    def _publish_camera_sync_frame(
        self,
        frame_index: int,
        pts: int,
        time_base_num: int,
        time_base_den: int,
        timestamp: float,
        timestamp_monotonic: float,
    ):
        """Publish a camera sync frame via MQTT.

        This sync frame is sent after ~1 second of streaming when the connection
        has stabilized. It provides an anchor point for video/robot synchronization.

        Args:
            frame_index: Sender frame counter (0-indexed)
            pts: Media presentation timestamp (units depend on time_base)
            time_base_num: Time base numerator (e.g., 1 for 1/fps)
            time_base_den: Time base denominator (e.g., fps for 1/fps)
            timestamp: Wall-clock time when this frame was captured
            timestamp_monotonic: Monotonic time when this frame was captured

        During recording processing, the video is trimmed to start at this sync frame,
        and the timestamp becomes the video's start time. No interpolation needed.
        """
        prefix = self.client.topic_prefix
        topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/telemetry"

        payload = {
            "type": "camera_sync_frame",
            "sender": "edge",
            "frame_index": frame_index,
            "pts": pts,
            "time_base_num": time_base_num,
            "time_base_den": time_base_den,
            "timestamp": timestamp,
            "timestamp_monotonic": timestamp_monotonic,
            "track_id": self.streamer.id if self.streamer else None,
            "twin_uuid": self.twin_uuid,
            "sensor": self.camera_name,
            "session_id": f"{self.client.client_id}_{self.camera_name}",
        }
        add_stream_clock_id(payload, self.sync_reference_twin_uuid)
        self._publish_message(topic, payload)
        logger.info(
            f"Published camera_sync_frame: frame_index={frame_index}, pts={pts}, "
            f"time_base={time_base_num}/{time_base_den}, timestamp={timestamp:.3f}"
        )

    async def _wait_and_publish_camera_sync_frame(
        self, sync_frame: int | None = None, timeout: float = 10.0
    ):
        """Wait for the sync frame to be captured and publish it via MQTT.

        Args:
            sync_frame: Frame number to use as sync point (default: 30 = ~1sec at 30fps)
            timeout: Maximum time to wait for the sync frame

        The sync frame data (pts + timestamp) is captured at the exact moment
        the frame is produced in the camera track's recv() method. This ensures
        the timestamp precisely matches when the frame was captured, providing
        accurate video/robot synchronization.
        """
        if self.streamer:
            if sync_frame is None:
                stream_fps = getattr(self.streamer, "fps", None)
                if isinstance(stream_fps, (int, float)) and stream_fps > 0:
                    # Use roughly one second of video as the sync point so low-FPS
                    # virtual streams don't always time out waiting for frame 30.
                    sync_frame = max(1, int(round(float(stream_fps))))
                else:
                    sync_frame = 30
            self.streamer.sync_frame_target = sync_frame

        start_time = time.time()

        while self.streamer and self.streamer.sync_frame_pts is None:
            if time.time() - start_time > timeout:
                logger.warning(
                    f"Timeout waiting for sync frame {sync_frame}, "
                    f"current frame: {self.streamer.frame_count if self.streamer else 0}"
                )
                return
            await asyncio.sleep(0.05)

        if self.streamer and self.streamer.sync_frame_pts is not None:
            frame_index = self.streamer.sync_frame_target
            pts = self.streamer.sync_frame_pts
            timestamp = self.streamer.sync_frame_timestamp
            timestamp_monotonic = self.streamer.sync_frame_timestamp_monotonic
            time_base_num = self.streamer.sync_frame_time_base_num
            time_base_den = self.streamer.sync_frame_time_base_den

            if (
                timestamp is not None
                and time_base_num is not None
                and time_base_den is not None
            ):
                self._publish_camera_sync_frame(
                    frame_index,
                    pts,
                    time_base_num,
                    time_base_den,
                    timestamp,
                    timestamp_monotonic or 0.0,
                )

    # -------------------------------------------------------------------------
    # Public API - Start/Stop
    # -------------------------------------------------------------------------

    async def start(self, twin_uuid: Optional[str] = None):
        """Start streaming camera to Cyberwave.

        Args:
            twin_uuid: UUID of the digital twin (uses instance twin_uuid if not provided)
        """
        self._reset_state()

        if twin_uuid is not None:
            self.twin_uuid = twin_uuid
        elif self.twin_uuid is None:
            raise ValueError(
                "twin_uuid must be provided either during initialization or when calling start()"
            )

        logger.info(f"Starting camera stream for twin {self.twin_uuid}")

        try:
            selection = apply_h264_hw_patch()
            self._video_encoder_name = selection.codec_name
        except Exception:
            logger.exception("H264 hardware encoder setup failed; using aiortc default")
            self._video_encoder_name = None
        # One lost STUN consent answer must not close the stream (see ice_consent).
        apply_ice_consent_patch()

        self._subscribe_to_answer()
        await self._wait_for_answer_subscription()
        await self._setup_webrtc()
        try:
            await self._perform_signaling()
        except Exception:
            try:
                if self.pc is not None:
                    await close_peer_connection(
                        self.pc, settle=0.5, error_log_level=logging.DEBUG
                    )
            finally:
                # Also when the close is cancelled, as the other close sites do.
                self.pc = None
                self.sender = None
            if self.streamer is not None:
                try:
                    self.streamer.close()
                except Exception:
                    pass
                self.streamer = None
            raise

        logger.debug("WebRTC connection established")
        self._sync_frame_task = asyncio.create_task(
            self._wait_and_publish_camera_sync_frame()
        )

        if self.enable_health_check:
            self._start_health_check()
        self._start_loop_lag_probe()

    def _stream_label(self) -> str:
        """Names this stream in diagnostics: twin and camera."""
        return f"twin {self.twin_uuid} camera {self.camera_name or 'default'}"

    def _start_loop_lag_probe(self) -> None:
        if self._loop_lag_probe is None:
            self._loop_lag_probe = EventLoopLagProbe(self._stream_label())
        self._loop_lag_probe.start()

    async def _stop_loop_lag_probe(self) -> None:
        if self._loop_lag_probe is not None:
            await self._loop_lag_probe.stop()

    async def stop(self):
        """Stop streaming and cleanup resources.

        IMPORTANT: Close peer connection BEFORE stopping tracks. aiortc can segfault
        if tracks are stopped before pc.close() (see aiortc/aiortc#283).
        """
        # Drain the synchronization waiter before replacing its track or closing
        # the event loop; otherwise it can survive Stop and observe the next run.
        if self._sync_frame_task is not None:
            self._sync_frame_task.cancel()
            try:
                await self._sync_frame_task
            except asyncio.CancelledError:
                pass
            except Exception as error:
                logger.warning("Camera synchronization failed before stop: %s", error)
            finally:
                self._sync_frame_task = None
        self._stop_health_check()
        await self._stop_loop_lag_probe()

        if self.pc:
            try:
                # Bounded: a close stuck on an unreachable relay must not hold
                # the caller's stop hostage (see ``peer_close``).
                await close_peer_connection(self.pc)
            finally:
                self.pc = None
                self.sender = None
        if self.streamer:
            try:
                self.streamer.close()
                await asyncio.sleep(0.5)
            except Exception as e:
                logger.error(f"Error closing streamer: {e}")
            finally:
                self.streamer = None
        self._reset_state()
        logger.info("Camera streaming stopped")

    async def run_with_auto_reconnect(
        self,
        stop_event: Optional[asyncio.Event] = None,
        command_callback: Optional[Callable] = None,
        subscribe_to_commands: bool = True,
    ):
        """Run camera streaming with automatic reconnection and MQTT command handling.

        Auto-starts the stream immediately so the camera is ready when the frontend
        connects. Also responds to start_video/stop_video commands for manual control.

        Args:
            stop_event: Optional asyncio.Event to signal when to stop
            command_callback: Optional callback function(status, message) for command responses
        """
        if not self.twin_uuid:
            raise ValueError("twin_uuid must be set before running")

        self._is_running = True
        self._event_loop = asyncio.get_running_loop()
        stop = stop_event or asyncio.Event()

        if subscribe_to_commands:
            self._subscribe_to_commands(command_callback)

        self._initial_connect_done = False
        if self.pc is None:
            try:
                if command_callback:
                    try:
                        command_callback("connecting", "Starting camera stream")
                    except TypeError:
                        pass
                await self.start()
                self._should_reconnect = self.auto_reconnect
                self._initial_connect_done = True
                if command_callback:
                    command_callback("ok", "Camera streaming started")
            except Exception as e:
                logger.error(f"Auto-start camera stream failed: {e}", exc_info=True)
                if command_callback:
                    try:
                        command_callback("error", str(e))
                    except TypeError:
                        pass
        else:
            self._initial_connect_done = True

        if self.auto_reconnect:
            self._monitor_task = asyncio.create_task(self._monitor_connection(stop))

        # Backoff retry only when the *initial* connect failed. Ongoing drops are
        # handled exclusively by _monitor_connection: its reconnect leaves pc None
        # for a few seconds, and a second start() here would overwrite (and leak)
        # the peer connection it is building. A stop_video command also leaves pc
        # None, and must not be undone. The flag is on the instance because a
        # start_video command can make the first connect too.
        _next_retry_at: float = time.monotonic() + 15.0
        _retry_backoff: float = 30.0

        try:
            while not stop.is_set() and self._is_running:
                if (
                    self.pc is None
                    and self.auto_reconnect
                    and not self._initial_connect_done
                    and not self._reconnect_pending
                ):
                    if time.monotonic() >= _next_retry_at:
                        try:
                            logger.info(
                                "No active camera stream — retrying offer (pc is None)..."
                            )
                            await self.start()
                            self._should_reconnect = self.auto_reconnect
                            logger.info("Camera stream retry succeeded.")
                            self._initial_connect_done = True
                        except Exception as retry_exc:
                            logger.info(
                                "Camera stream retry failed (%s). Will retry in %.0fs.",
                                retry_exc,
                                _retry_backoff,
                            )
                            _next_retry_at = time.monotonic() + _retry_backoff
                            _retry_backoff = min(_retry_backoff * 2, 120.0)
                await asyncio.sleep(0.5)
        finally:
            await self._cleanup_run()

    # -------------------------------------------------------------------------
    # WebRTC Setup
    # -------------------------------------------------------------------------

    async def _setup_webrtc(self):
        """Initialize WebRTC peer connection and video track."""
        # Install sync extension hooks if available
        try:
            import cyberwave_video_sync

            cyberwave_video_sync.install()
            self.streamer = self.initialize_track()
            self.streamer._sync_enabled = True
        except ImportError:
            self.streamer = self.initialize_track()

        ice_servers = [
            RTCIceServer(**server)
            for server in effective_ice_servers(self.turn_servers)
        ]
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice_servers))

        self._setup_pc_handlers()
        self.sender = self.pc.addTrack(self.streamer)
        self._consent_watch = watch_consent_expiry(self.pc, self._stream_label())

    def _setup_pc_handlers(self):
        """Set up peer connection event handlers."""

        @self.pc.on("connectionstatechange")
        def on_connectionstatechange():
            state = self.pc.connectionState
            logger.info(f"WebRTC connection state changed: {state}")

        @self.pc.on("iceconnectionstatechange")
        def on_iceconnectionstatechange():
            state = self.pc.iceConnectionState
            logger.info(f"WebRTC ICE connection state changed: {state}")

    # -------------------------------------------------------------------------
    # WebRTC Signaling
    # -------------------------------------------------------------------------

    async def _perform_signaling(self):
        """Perform WebRTC offer/answer signaling."""
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)

        while self.pc.iceGatheringState != "complete":
            await asyncio.sleep(0.1)

        modified_sdp = self._filter_sdp(self.pc.localDescription.sdp)
        self._send_offer(modified_sdp)

        await self._wait_for_answer()

    def _send_offer(self, sdp: str):
        """Send WebRTC offer via MQTT."""
        prefix = self.client.topic_prefix
        offer_topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/webrtc-offer"

        stream_attributes = {}
        if self.streamer:
            stream_attributes = self.streamer.get_stream_attributes()
        if self._video_encoder_name:
            stream_attributes = {
                **stream_attributes,
                "video_encoder": self._video_encoder_name,
            }

        offer_payload = {
            "target": "backend",
            "sender": "edge",
            "type": self.pc.localDescription.type,
            "sdp": sdp,
            "timestamp": time.time(),
            "recording": self._should_record,
            "stream_attributes": stream_attributes,
            "sensor": self.camera_name,
            "track_id": self.streamer.id if self.streamer else None,
            "session_id": f"{self.client.client_id}_{self.camera_name}",
        }
        # The stream's clock, declared once: the video sync data's
        # capture_monotonic_ns and timestamp_monotonic come from it.
        add_stream_clock_id(offer_payload, self.sync_reference_twin_uuid)
        if self.stream_source:
            offer_payload["stream_source"] = self.stream_source
        if self.stream_instance_id:
            offer_payload["stream_instance_id"] = self.stream_instance_id
        if self.frontend_type:
            offer_payload["frontend_type"] = self.frontend_type

        if self._publish_message(offer_topic, offer_payload) is False:
            raise ConnectionError("MQTT client refused the offer; not sent")
        logger.debug(f"WebRTC offer sent to {offer_topic}")

    async def _wait_for_answer(self, timeout: float = 60.0):
        """Wait for WebRTC answer from backend."""
        start_time = time.time()
        while not self._answer_received:
            if time.time() - start_time > timeout:
                raise TimeoutError("Timeout waiting for WebRTC answer")
            await asyncio.sleep(0.1)

        logger.debug("WebRTC answer received")

        if self._answer_data is None:
            raise RuntimeError("Answer received flag set but answer data is None")

        answer = (
            json.loads(self._answer_data)
            if isinstance(self._answer_data, str)
            else self._answer_data
        )

        # Only apply the remote answer while this peer connection is still waiting
        # for one ("have-local-offer"). If a race or a duplicate answer already
        # advanced the connection to "stable" (or it was closed), applying another
        # answer raises aiortc InvalidStateError ("Cannot handle answer in
        # signaling state stable"), which propagates up and tears down the stream.
        # Skipping here keeps the already-established connection alive.
        signaling_state = getattr(self.pc, "signalingState", None)
        if signaling_state != "have-local-offer":
            logger.warning(
                "Skipping setRemoteDescription: peer connection not awaiting an "
                f"answer (signalingState={signaling_state}). Likely a duplicate or "
                "stale answer; keeping the current connection."
            )
            return

        await self.pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=complete_ice_lite_answer(answer["sdp"]), type=answer["type"]
            )
        )

    def _filter_sdp(self, sdp: str) -> str:
        """Strip VP8 (and its RTX) from the video m-section so the SFU picks H264.

        Historically this filter hard-coded aiortc's default payload types
        (97/98). aiortc's codec table can shift across versions and Safari's
        SDP parser rejects orphan a=fmtp/a=rtcp-fb lines pointing to PTs that
        no longer appear on the m= line, so we discover PTs by codec name and
        strip every attribute referencing them.
        """
        return _strip_vp8_video(sdp)

    # -------------------------------------------------------------------------
    # MQTT Communication
    # -------------------------------------------------------------------------

    def _on_answer_message(self, data):
        """Handle a WebRTC answer/candidate MQTT message.

        Bound method so the MQTT client can deduplicate it correctly:
        multiple streamers sharing the same twin topic each register
        their own ``_on_answer_message`` (distinct bound-method objects),
        while a single streamer re-subscribing on reconnect reuses the
        same bound-method identity.
        """
        try:
            payload = data if isinstance(data, dict) else json.loads(data)
            logger.debug(f"Received message: type={payload.get('type')}")
            logger.debug(f"Full payload: {payload}")

            if payload.get("type") == "offer":
                logger.debug("Skipping offer message")
                return
            elif payload.get("type") == "answer":
                if payload.get("target") == "edge":
                    if "m=video" not in payload.get("sdp", ""):
                        logger.debug(
                            "Ignoring answer with no m=video (likely audio stream)"
                        )
                        return
                    answer_sensor = payload.get("sensor") or payload.get("camera")
                    expected = self.camera_name
                    answer_stream_source = payload.get("stream_source") or "live"
                    expected_stream_source = self.stream_source or "live"
                    answer_stream_instance_id = (
                        payload.get("stream_instance_id") or "default"
                    )
                    expected_stream_instance_id = self.stream_instance_id or "default"
                    if (
                        (answer_sensor is None or answer_sensor == expected)
                        and answer_stream_source == expected_stream_source
                        and answer_stream_instance_id == expected_stream_instance_id
                    ):
                        # Answer idempotency: only the FIRST matching answer per
                        # offer is captured. The SFU (or a reconnecting consumer)
                        # can re-publish an answer on this shared, twin-scoped
                        # topic after we've already applied one; accepting a second
                        # answer would drive setRemoteDescription() while the peer
                        # connection is already "stable", raising aiortc
                        # InvalidStateError ("Cannot handle answer in signaling
                        # state stable") and killing the live tile. _reset_state()
                        # clears this flag for each fresh offer (start/reconnect).
                        if self._answer_received:
                            logger.debug(
                                "Ignoring duplicate WebRTC answer "
                                f"(sensor={answer_sensor}); answer already applied "
                                "for the current offer"
                            )
                            return
                        logger.info(
                            "Processing answer targeted at edge"
                            + (
                                f" (sensor={expected}, answer_sensor={answer_sensor})"
                                if expected != "default"
                                else ""
                            )
                        )
                        self._answer_data = payload
                        self._answer_received = True
                    else:
                        logger.debug(
                            "Ignoring answer with mismatched stream identity: "
                            f"expected_sensor={expected}, got_sensor={answer_sensor}, "
                            f"expected_stream_source={expected_stream_source}, "
                            f"got_stream_source={answer_stream_source}, "
                            f"expected_stream_instance_id={expected_stream_instance_id}, "
                            f"got_stream_instance_id={answer_stream_instance_id}"
                        )
                else:
                    logger.debug("Skipping answer message not targeted at edge")
            elif payload.get("type") == "candidate":
                if payload.get("target") == "edge":
                    self._handle_candidate(payload)
            else:
                logger.debug(f"Ignoring message type: {payload.get('type')}")
        except Exception as e:
            logger.error(f"Error in on_answer: {e}")

    def _subscribe_to_answer(self):
        """Subscribe to WebRTC answer topic."""
        if not self.twin_uuid:
            raise ValueError("twin_uuid must be set before subscribing")

        prefix = self.client.topic_prefix
        answer_topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/webrtc-answer"
        logger.info(f"Subscribing to WebRTC answer topic: {answer_topic}")

        # Key the handler by this stream's identity (media + sensor + source +
        # instance) — the same tuple on_answer uses to claim an answer. A
        # reconnect or a fresh instance for the same sensor re-subscribes under
        # the same key (replace, no storm), while a different sensor/stream on
        # this shared, twin-scoped topic keeps its own handler.
        subscriber_key = (
            f"video:{self.camera_name}:{self.stream_source}:{self.stream_instance_id}"
        )
        self.client.subscribe(
            answer_topic, self._on_answer_message, subscriber_key=subscriber_key
        )
        candidate_topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/webrtc-candidate"
        self.client.subscribe(
            candidate_topic, self._on_answer_message, subscriber_key=subscriber_key
        )

    async def _wait_for_answer_subscription(
        self, timeout: Optional[float] = None
    ) -> None:
        """Hold the offer until the broker has acked the answer subscriptions.

        The SFU answers within milliseconds; an answer published before the
        broker applies this client's SUBSCRIBE goes to nobody, and the stream
        waits out the answer timeout before it retries. A fixed 2.5 s pause
        used to stand in for the SUBACK, delaying every camera start and still
        losing the race on a loaded broker. A client that cannot report SUBACKs
        keeps that pause; a broker that never acks gets the offer after
        *timeout*.
        """
        await wait_for_subscriptions(
            self.client,
            answer_topics(self.client, self.twin_uuid),
            timeout,
            fallback_s=ANSWER_SUBSCRIPTION_FALLBACK_S,
        )

    def _handle_candidate(self, payload: Dict[str, Any]):
        """Handle incoming ICE candidate."""
        if not self.pc or not payload.get("candidate"):
            return

        try:
            from aiortc import RTCIceCandidate

            cand_data = payload["candidate"]
            candidate = RTCIceCandidate(
                candidate=cand_data["candidate"],
                sdpMid=cand_data.get("sdpMid"),
                sdpMLineIndex=cand_data.get("sdpMLineIndex"),
            )
            asyncio.create_task(self.pc.addIceCandidate(candidate))
            logger.info("Added remote ICE candidate")
        except Exception as e:
            logger.warning(f"Failed to add remote ICE candidate: {e}")

    def _subscribe_to_commands(self, command_callback: Optional[Callable] = None):
        """Subscribe to start/stop command messages via MQTT."""
        prefix = self.client.topic_prefix
        command_topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/command"
        logger.info(f"Subscribing to command topic: {command_topic}")

        def on_command(data):
            try:
                payload = data if isinstance(data, dict) else json.loads(data)

                if "status" in payload:
                    return

                command_type = payload.get("command")
                if not command_type:
                    logger.warning("Command message missing command field")
                    return

                _EDGE_CORE_COMMANDS = {"sync_workflows", "remove_workflow_worker"}

                if command_type == "start_video":
                    data_dict = payload.get("data", {})
                    if isinstance(data_dict, dict):
                        recording = data_dict.get("recording", True)
                    else:
                        recording = payload.get("recording", True)
                    self._should_record = recording
                    logger.info(f"Setting recording state to: {recording}")
                    asyncio.run_coroutine_threadsafe(
                        self._handle_start_command(command_callback), self._event_loop
                    )
                elif command_type == "stop_video":
                    asyncio.run_coroutine_threadsafe(
                        self._handle_stop_command(command_callback), self._event_loop
                    )
                elif command_type in _EDGE_CORE_COMMANDS:
                    pass
                else:
                    logger.warning(f"Unknown command type: {command_type}")

            except Exception as e:
                logger.error(f"Error processing command message: {e}", exc_info=True)

        self.client.subscribe(command_topic, on_command)

    def _publish_message(self, topic: str, payload: Dict[str, Any]) -> bool:
        """Publish a message via MQTT; False when the client refused it."""
        if self.client.publish(topic, payload, qos=2) is False:
            logger.warning(f"Not published to {topic}: MQTT client refused it")
            return False
        logger.info(f"Published to {topic}")
        return True

    # -------------------------------------------------------------------------
    # Command Handlers
    # -------------------------------------------------------------------------

    async def _handle_start_command(self, callback: Optional[Callable] = None):
        """Handle start_video command."""
        try:
            if self.pc is not None:
                logger.info("Video stream already running")
                if callback:
                    callback("ok", "Video stream already running")
                return

            logger.info(f"Starting video stream - Recording: {self._should_record}")
            await self.start()
            self._should_reconnect = self.auto_reconnect
            self._reconnect_pending = False
            self._initial_connect_done = True
            logger.info("Camera streaming started successfully!")

            if callback:
                callback("ok", "Camera streaming started")

        except Exception as e:
            logger.error(f"Error starting video stream: {e}", exc_info=True)
            if callback:
                callback("error", str(e))

    async def _handle_stop_command(self, callback: Optional[Callable] = None):
        """Handle stop_video command."""
        try:
            # Before the pc check: between reconnect attempts, and while the
            # first connect is being retried, pc is None but a retry would
            # still start the stream the operator just stopped.
            self._should_reconnect = False
            self._reconnect_pending = False
            self._initial_connect_done = True
            if self.pc is None:
                logger.info("Video stream not running")
                if callback:
                    callback("ok", "Video stream not running")
                return

            logger.info("Stopping video stream")
            await self.stop()
            logger.info("Camera stream stopped successfully")

            if callback:
                callback("ok", "Camera stream stopped")

        except Exception as e:
            logger.error(f"Error stopping video stream: {e}", exc_info=True)
            if callback:
                callback("error", str(e))

    # -------------------------------------------------------------------------
    # Connection Monitoring & Reconnection
    # -------------------------------------------------------------------------

    async def _monitor_connection(self, stop_event: asyncio.Event):
        """Monitor WebRTC connection and automatically reconnect on disconnection.

        The monitor owns every retry after the stream has connected once. A
        failed attempt leaves pc None, so it is tracked in _reconnect_pending:
        otherwise the next pass would see no pc, wait forever, and never reach
        the backoff below. Retries never give up on their own, so a stream
        outlives any uplink outage. A cancelled reconnect parks the monitor
        rather than ending it, so a later start_video is watched again.
        """
        reconnect_delay = RECONNECT_BASE_DELAY
        max_reconnect_attempts = FAST_RECONNECT_ATTEMPTS
        reconnect_attempt = 0

        while not stop_event.is_set() and self._is_running:
            if not self._should_reconnect or (
                self.pc is None and not self._reconnect_pending
            ):
                await asyncio.sleep(1.0)
                continue

            if not signaling_ready(self.client):
                # An offer can't be answered while MQTT is down; wait for the
                # broker rather than spend attempts on offers that go nowhere.
                await asyncio.sleep(1.0)
                continue
            if self._reconnect_pending or self._is_connection_lost():
                reconnect_attempt = await self._attempt_reconnect(
                    stop_event,
                    reconnect_attempt,
                    reconnect_delay,
                    max_reconnect_attempts,
                )
                if reconnect_attempt < 0:
                    # Stopped: _should_reconnect is now False, so the gate
                    # above parks until a start_video re-arms it.
                    reconnect_attempt = 0

            await asyncio.sleep(1.0)

    def _is_connection_lost(self) -> bool:
        """Check if WebRTC connection is lost."""
        connection_state = getattr(self.pc, "connectionState", None)
        ice_connection_state = getattr(self.pc, "iceConnectionState", None)

        is_bad_state = connection_state in (
            "disconnected",
            "failed",
            "closed",
        ) or ice_connection_state in ("disconnected", "failed", "closed")

        if is_bad_state:
            self._bad_connection_checks += 1
            if self._bad_connection_checks < CONNECTION_LOSS_CONFIRMATION_CHECKS:
                logger.debug(
                    "WebRTC in temporary bad state "
                    f"(check {self._bad_connection_checks}/{CONNECTION_LOSS_CONFIRMATION_CHECKS}): "
                    f"connectionState={connection_state}, "
                    f"iceConnectionState={ice_connection_state}"
                )
                return False

            consent = (
                self._consent_watch.describe_close()
                if self._consent_watch is not None
                else "ICE consent expiry not tracked"
            )
            logger.warning(
                f"WebRTC connection lost after {self._bad_connection_checks} consecutive checks "
                f"(connectionState={connection_state}, "
                f"iceConnectionState={ice_connection_state}; {consent})"
            )
            return True

        if self._bad_connection_checks > 0:
            logger.debug(
                "WebRTC connection recovered before reconnect "
                f"(connectionState={connection_state}, iceConnectionState={ice_connection_state})"
            )
            self._bad_connection_checks = 0

        return False

    async def _attempt_reconnect(
        self,
        stop_event: asyncio.Event,
        attempt: int,
        base_delay: float,
        max_attempts: int,
    ) -> int:
        """Attempt to reconnect the WebRTC connection.

        Returns:
            New attempt count, or -1 to signal stopping
        """
        try:
            try:
                await self.stop()
            except Exception as e:
                logger.warning(f"Error stopping old streamer during reconnect: {e}")

            await asyncio.sleep(base_delay)

            if not self._should_reconnect or stop_event.is_set():
                logger.info("Reconnect cancelled (stream was stopped)")
                self._reconnect_pending = False
                return -1

            logger.info(f"Reconnecting camera stream (attempt {attempt + 1})...")
            await self.start()
            self._reconnect_pending = False
            logger.info("Camera stream reconnected successfully!")
            return 0

        except Exception as e:
            attempt += 1
            logger.error(f"Reconnection attempt {attempt} failed: {e}", exc_info=True)

            if attempt == max_attempts:
                logger.error(
                    f"Camera stream still down after {attempt} reconnection "
                    f"attempts; retrying every {reconnect_backoff(attempt):.0f}s "
                    "until it connects or is stopped"
                )

            self._reconnect_pending = True
            await asyncio.sleep(reconnect_backoff(attempt))
            return attempt

    async def _cleanup_run(self):
        """Cleanup after run_with_auto_reconnect exits."""
        self._is_running = False
        self._should_reconnect = False
        self._event_loop = None

        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass

        if self._health_monitor_task:
            self._health_monitor_task.cancel()
            try:
                await self._health_monitor_task
            except asyncio.CancelledError:
                pass
        self._stop_health_check()
        await self._stop_loop_lag_probe()

        if self.pc is not None:
            try:
                await self.stop()
            except Exception as e:
                logger.error(f"Error stopping streamer during cleanup: {e}")

    # -------------------------------------------------------------------------
    # Health Check
    # -------------------------------------------------------------------------

    def _start_health_check(self):
        """Start health check monitoring."""
        if not self.enable_health_check or not self.twin_uuid:
            return

        try:
            global EdgeHealthCheck
            if EdgeHealthCheck is None:
                from ..edge.health import EdgeHealthCheck
            from ..edge.health import client_source_type

            self._health_check = EdgeHealthCheck(
                mqtt_client=self.client,
                twin_uuids=[self.twin_uuid],
                edge_id=self.twin_uuid,
                stale_timeout=SDK_EDGE_HEALTH_STALE_TIMEOUT_SECONDS,
                interval=SDK_EDGE_HEALTH_INTERVAL_SECONDS,
                # Wire the per-stream static config through the dynamic
                # provider rather than ``register_stream_config`` so the
                # block is re-read on every heartbeat.  This is what lets
                # ``CV2CameraStreamer`` publish ``actual_fps`` once the
                # V4L2 stack has negotiated — registered-once snapshots
                # would have shipped the requested fps for the lifetime
                # of the streamer instead of the runtime-negotiated value.
                stream_config_provider=self._collect_stream_configs,
                # The heartbeat follows the client, like every other message
                # this process publishes: ``sim`` in simulation mode.
                source_type=client_source_type(self.client),
            )
            self._health_check.start()
            self._last_frame_count = 0

            self._health_monitor_task = asyncio.create_task(self._monitor_frame_count())
            logger.debug("Health check started")
        except Exception as e:
            logger.warning(f"Failed to start health check: {e}")

    def _collect_stream_configs(self) -> Dict[str, Dict[str, Any]]:
        """Adapter from the per-streamer hook to the multi-stream provider shape.

        ``EdgeHealthCheck.stream_config_provider`` returns
        ``{stream_id: config}`` so it can advertise multi-stream
        publishers.  ``BaseVideoStreamer`` is single-stream by design
        (one peer connection, one track), so the dict has at most one
        key — the canonical ``"stream"`` id, matching the single
        ``streams[…]`` entry the publisher emits when no driver has
        registered something more meaningful.

        Returns an empty dict when the subclass hasn't overridden
        :meth:`_build_stream_config` (legacy publishers stay on the
        no-stream_config wire shape) or when the override raises (the
        heartbeat keeps flowing — a broken hook must not silently mark
        the edge offline).
        """
        try:
            cfg = self._build_stream_config()
        except Exception as exc:
            logger.debug("_build_stream_config raised: %s", exc)
            return {}
        if cfg is None:
            return {}
        return {"stream": cfg}

    def _build_stream_config(self) -> Optional[Dict[str, Any]]:
        """Return a typed ``stream_config`` block for this streamer, or ``None``.

        Invoked on every heartbeat via the ``stream_config_provider``
        wiring in :meth:`_start_health_check`, so subclasses can return
        runtime-negotiated values (post-V4L2 ``actual_fps``, the codec
        the SDP handshake settled on, etc.).  The publisher re-reads on
        every cycle; there is no need for subclasses to track when
        these values become available.

        Default implementation returns ``None`` (no config block on the
        wire), which keeps the legacy heartbeat shape for streamers
        without static config to advertise — virtual / test tracks, or
        early bootstrap publishers that don't know their parameters
        yet.

        Concrete subclasses (``CV2CameraStreamer``, ``RealsenseCameraStreamer``,
        ...) override this to return a dict carrying ``kind`` plus
        kind-specific fields.  See :meth:`EdgeHealthCheck.register_stream_config`
        for the schema contract.  Credentials in ``source`` must
        already be masked by the override; the publisher does not
        redact.
        """
        return None

    def _stop_health_check(self):
        """Stop health check monitoring."""
        if self._health_monitor_task:
            self._health_monitor_task.cancel()
            self._health_monitor_task = None

        if self._health_check:
            try:
                self._health_check.stop()
            except Exception as e:
                logger.warning(f"Error stopping health check: {e}")
            self._health_check = None

        self._last_frame_count = 0

    async def _monitor_frame_count(self):
        """Monitor streamer capture liveness and update health check."""
        while self._is_running or self.pc is not None:
            try:
                if self.streamer and self._health_check:
                    current_frame_count = read_liveness_counter(self.streamer)
                    if current_frame_count < self._last_frame_count:
                        self._last_frame_count = current_frame_count
                    if current_frame_count > self._last_frame_count:
                        frames_delta = current_frame_count - self._last_frame_count
                        for _ in range(frames_delta):
                            self._health_check.update_frame_count()
                        self._last_frame_count = current_frame_count
            except Exception as e:
                logger.debug(f"Health check monitoring error: {e}")
            await asyncio.sleep(0.1)
