"""Virtual camera streaming using callback-based frame providers.

Use VirtualCameraStreamer for streaming from custom sources like simulations,
robot feeds, or processing pipelines. Pass a get_frame() callback that returns
RGB numpy arrays (HxWx3 uint8) or None for placeholder frames. Asynchronous
sources may return CapturedVideoFrame to keep acquisition clocks and pixels
together while the sender repeats the latest image at its own cadence.

Example:
    >>> def my_frame_source():
    ...     return np.zeros((480, 640, 3), dtype=np.uint8)  # RGB frame
    >>>
    >>> streamer = VirtualCameraStreamer(
    ...     client.mqtt, get_frame=my_frame_source,
    ...     width=640, height=480, fps=30, twin_uuid="camera_id"
    ... )
    >>> await streamer.start()
"""

from __future__ import annotations

import asyncio
import fractions
import logging
import time
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
from av import VideoFrame

from . import BaseVideoTrack, BaseVideoStreamer
from .base_video import mark_keyframe
from .frame import CapturedVideoFrame

if TYPE_CHECKING:
    from ..mqtt_client import CyberwaveMQTTClient
    from ..utils import TimeReference

logger = logging.getLogger(__name__)


class _Conversion:
    """A sample's output frame, kept so a repeat of the sample skips converting."""

    def __init__(self, sample: CapturedVideoFrame, frame: VideoFrame) -> None:
        self.sample = sample
        # Read out into an array on the first repeat only.
        self._pixels: VideoFrame | np.ndarray = frame

    def new_frame(self, output_format: str) -> VideoFrame:
        if not isinstance(self._pixels, np.ndarray):
            self._pixels = self._pixels.to_ndarray()
        return VideoFrame.from_ndarray(self._pixels, format=output_format)


class VirtualVideoTrack(BaseVideoTrack):
    """Video track that calls get_frame() to fetch frames at the specified fps.

    Returns placeholder (blue frame or custom image) when get_frame() returns None.

    Args:
        get_frame: Callable returning RGB ndarray, CapturedVideoFrame, or None
        width: Frame width in pixels (default: 640)
        height: Frame height in pixels (default: 480)
        fps: Target frames per second (default: 15)
        output_format: AV pixel format returned by recv() (default: yuv420p)
        time_reference: Optional TimeReference for clock sync
        placeholder_image: Optional RGB placeholder image when get_frame returns None
    """

    # Default for tracks built without ``__init__``; ``+=`` rebinds per instance.
    captured_frame_count: int = 0

    def __init__(
        self,
        get_frame: Callable[[], Optional[np.ndarray | CapturedVideoFrame]],
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        output_format: str = "yuv420p",
        keyframe_interval: Optional[int] = None,
        time_reference: Optional["TimeReference"] = None,
        placeholder_image: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.get_frame = get_frame
        self.width = width
        self.height = height
        self.fps = fps
        self.output_format = output_format
        self.keyframe_interval = keyframe_interval
        self._frames_since_keyframe = 0
        self._last_time = None
        self.time_reference = time_reference

        # Only advances on a real frame, unlike ``frame_count``.
        self.captured_frame_count: int = 0
        self._last_acquisition_id: int | None = None

        self._conversion: _Conversion | None = None

        if placeholder_image is not None:
            self._placeholder = np.ascontiguousarray(placeholder_image, dtype=np.uint8)
            logger.info(
                "VirtualVideoTrack initialized with custom placeholder image (%dx%d @ %dfps)",
                width,
                height,
                fps,
            )
        else:
            # No cached placeholder by default. A solid-color frame will be created on demand.
            self._placeholder = None
            logger.info(
                "VirtualVideoTrack initialized with fallback placeholder (%dx%d @ %dfps)",
                width,
                height,
                fps,
            )

    def get_stream_attributes(self) -> dict:
        """Get streaming attributes for the offer payload."""
        return {
            "camera_type": "virtual",
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }

    async def recv(self):
        """Receive and encode the next video frame."""
        # Maintain target frame rate
        now = time.time()
        if self._last_time is not None:
            elapsed = now - self._last_time
            wait = max(0.0, (1.0 / float(self.fps)) - elapsed)
            if wait > 0:
                await asyncio.sleep(wait)
        self._last_time = time.time()

        # Fetch frame from callback
        frame = None
        sample: CapturedVideoFrame | None = None
        timestamp = timestamp_monotonic = None
        try:
            supplied = self.get_frame()
            if isinstance(supplied, CapturedVideoFrame):
                if (
                    self._last_acquisition_id is not None
                    and supplied.acquisition_id < self._last_acquisition_id
                ):
                    raise ValueError("Camera acquisition id moved backwards")
                sample = supplied
                frame = supplied.image
                timestamp = supplied.capture_wall_time
                timestamp_monotonic = supplied.capture_monotonic
                if supplied.acquisition_id != self._last_acquisition_id:
                    self.captured_frame_count += 1
                    self._last_acquisition_id = supplied.acquisition_id
            elif supplied is not None:
                frame = supplied
                timestamp, timestamp_monotonic = self._capture_timestamp(
                    self.time_reference
                )
                self.captured_frame_count += 1
        except Exception as e:
            logger.warning("Virtual frame provider error: %s", e)

        # Use placeholder if no frame available. Placeholder ticks do not count
        # as captures or sync anchors. The existing SEI extension skips missing
        # timestamps instead of inventing a camera acquisition for display art.
        if frame is None:
            if self._placeholder is not None:
                # Modulate placeholder brightness with 2-second period
                t = time.time()
                modulation = 0.5 + 0.5 * np.sin(2 * np.pi * t / 2.0)
                frame = (self._placeholder * modulation).astype(np.uint8)
            else:
                # Solid blue fallback (RGB)
                frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                frame[...] = (0, 0, 255)

        # Log timestamps periodically
        if self.frame_count % 60 == 0 and self.frame_count > 0:
            logger.debug(
                "%d: ts=%s, ts_monotonic=%s",
                self.frame_count,
                timestamp,
                timestamp_monotonic,
            )

        video_frame = self._output_frame(frame, sample)

        # Force periodic keyframes so consumers that attach later can decode quickly.
        force_keyframe = False
        if self.keyframe_interval:
            if (
                self._frames_since_keyframe >= self.keyframe_interval
                or self.frame_count == 0
            ):
                force_keyframe = True
                self._frames_since_keyframe = 0
            else:
                self._frames_since_keyframe += 1

        if force_keyframe:
            mark_keyframe(video_frame)

        # Set media timestamps
        # Current policy: pts = frame_index, time_base = 1/fps
        video_frame.pts = self.frame_count
        video_frame.time_base = fractions.Fraction(1, self.fps)

        self._record_sent_frame(video_frame, timestamp, timestamp_monotonic)
        return video_frame

    def _output_frame(
        self, frame: np.ndarray, sample: CapturedVideoFrame | None
    ) -> VideoFrame:
        """A new frame in ``output_format``, converted once per sample.

        A sample's pixels are immutable, so a repeat reuses its conversion;
        arrays may be refilled in place and are converted every tick.
        """
        conversion = self._conversion
        if conversion is not None and conversion.sample is sample:
            try:
                return conversion.new_frame(self.output_format)
            except Exception:  # a format with no ndarray round trip
                pass
        try:
            self._current_frame = np.ascontiguousarray(frame).copy()
        except Exception:
            self._current_frame = frame
        video_frame = VideoFrame.from_ndarray(
            np.ascontiguousarray(frame), format="rgb24"
        ).reformat(format=self.output_format)
        self._conversion = (
            _Conversion(sample, video_frame) if sample is not None else None
        )
        return video_frame

    def close(self):
        """Release resources (no-op for virtual track)."""
        pass


class VirtualCameraStreamer(BaseVideoStreamer):
    """Stream video from custom sources via callback function.

    Your get_frame() callback should return RGB numpy arrays (HxWx3 uint8),
    CapturedVideoFrame for asynchronous sources, or None to show a placeholder.
    Cache a captured sample until a new acquisition is available; repeated
    sends retain its timestamp, do not count as fresh captures, and skip
    converting its pixels again.
    Keep callbacks fast (<10ms) for smooth streaming.

    Example:
        >>> def my_frames():
        ...     return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        >>>
        >>> streamer = VirtualCameraStreamer(
        ...     client.mqtt,
        ...     get_frame=my_frames,
        ...     width=640,
        ...     height=480,
        ...     fps=30,
        ...     twin_uuid="camera_twin",
        ...     time_reference=time_reference
        ... )
        >>> await streamer.start()
    """

    def __init__(
        self,
        client: "CyberwaveMQTTClient",
        get_frame: Callable[[], Optional[np.ndarray | CapturedVideoFrame]],
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        output_format: str = "yuv420p",
        keyframe_interval: Optional[int] = None,
        time_reference: Optional["TimeReference"] = None,
        twin_uuid: Optional[str] = None,
        auto_reconnect: bool = True,
        placeholder_image: Optional[np.ndarray] = None,
        camera_name: Optional[str] = None,
        enable_health_check: bool = True,
        stream_source: Optional[str] = None,
        stream_instance_id: Optional[str] = None,
        frontend_type: Optional[str] = None,
        turn_servers: Optional[list] = None,
        record: bool = True,
    ) -> None:
        """Initialize virtual camera streamer.

        Args:
            client: MQTT client (client.mqtt)
            get_frame: Callback returning RGB ndarray, CapturedVideoFrame, or None
            width: Frame width in pixels (default: 640)
            height: Frame height in pixels (default: 480)
            fps: Target frames per second (default: 15)
            output_format: AV pixel format returned by recv() (default: yuv420p)
            keyframe_interval: Force a keyframe every N frames
            time_reference: Time reference for synchronization
            twin_uuid: UUID of the digital twin
            auto_reconnect: Whether to automatically reconnect on disconnection
            placeholder_image: Optional placeholder image when get_frame returns None
            camera_name: Optional sensor identifier for multi-stream twins
            enable_health_check: Whether to enable automatic health check reporting
            frontend_type: Track type sent in the WebRTC offer (e.g. "rgb", "depth").
                Must match the consumer's expected track type so the SFU can pair them.
            turn_servers: Optional list of TURN server configurations. Pass an empty
                list to disable TURN (local/ICE-only mode); None uses platform defaults.
            record: Whether the SFU should record this stream. Pass ``False`` for a
                view-only producer (e.g. a simulator's free viewport camera, whose
                ``twin_uuid`` is a routing key rather than a real twin).
        """
        super().__init__(
            client=client,
            twin_uuid=twin_uuid,
            time_reference=time_reference,
            auto_reconnect=auto_reconnect,
            camera_name=camera_name,
            enable_health_check=enable_health_check,
            stream_source=stream_source,
            stream_instance_id=stream_instance_id,
            frontend_type=frontend_type,
            turn_servers=turn_servers,
            record=record,
        )

        # Store virtual camera-specific parameters
        self.get_frame = get_frame
        self.width = width
        self.height = height
        self.fps = fps
        self.output_format = output_format
        self.keyframe_interval = keyframe_interval
        self.placeholder_image = placeholder_image

        logger.info(
            f"✅ VirtualCameraStreamer initialized for twin {twin_uuid} "
            f"({width}x{height} @ {fps}fps)"
        )

    def initialize_track(self) -> BaseVideoTrack:
        """Create the video track (called internally by BaseVideoStreamer)."""
        return VirtualVideoTrack(
            self.get_frame,
            width=self.width,
            height=self.height,
            fps=self.fps,
            output_format=self.output_format,
            keyframe_interval=self.keyframe_interval,
            time_reference=self.time_reference,
            placeholder_image=self.placeholder_image,
        )
