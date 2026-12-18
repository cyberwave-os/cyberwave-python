"""Multimedia streaming (video + audio) over a single WebRTC connection.

MultimediaStreamer sends both video and audio tracks through one
RTCPeerConnection, providing A/V synchronisation, lower overhead,
and a single TURN allocation compared to separate streamers.

When video and audio target different twin UUIDs, use separate
VirtualCameraStreamer / MicrophoneAudioStreamer instead.

Example:
    >>> from cyberwave.sensor.camera_virtual import VirtualVideoTrack
    >>> from cyberwave.sensor.microphone import MicrophoneAudioTrack
    >>>
    >>> streamer = MultimediaStreamer(
    ...     client=cw.mqtt,
    ...     create_video_track=lambda: VirtualVideoTrack(get_frame, width=640, height=480, fps=30),
    ...     create_audio_track=lambda: MicrophoneAudioTrack(get_audio),
    ...     twin_uuid="twin-id",
    ...     camera_name="rgb",
    ...     mic_name="audio",
    ... )
    >>> await streamer.start()
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)

from . import (
    BaseVideoTrack,
    CONNECTION_LOSS_CONFIRMATION_CHECKS,
    DEFAULT_TURN_SERVERS,
    SDK_EDGE_HEALTH_INTERVAL_SECONDS,
    SDK_EDGE_HEALTH_STALE_TIMEOUT_SECONDS,
)
from ._reconnect import (
    FAST_RECONNECT_ATTEMPTS,
    RECONNECT_BASE_DELAY,
    reconnect_backoff,
    signaling_ready,
)
from .answer_subscription import answer_topics, wait_for_subscriptions
from .base_video import (
    _strip_vp8_video,
    add_stream_clock_id,
    read_liveness_counter,
)
from .ice import complete_ice_lite_answer, effective_ice_servers
from .ice_consent import ConsentWatch, apply_ice_consent_patch, watch_consent_expiry
from .microphone import BaseAudioTrack, _strip_non_opus_audio
from . import peer_close
from .peer_close import close_peer_connection

if TYPE_CHECKING:
    from ..mqtt_client import CyberwaveMQTTClient

logger = logging.getLogger(__name__)


def _filter_multimedia_sdp(sdp: str) -> str:
    """Strip VP8/VP9 video codecs and non-Opus audio codecs from a WebRTC SDP.

    aiortc's default codec table includes VP8 (video) and PCMU/PCMA (audio),
    both of which the mediasoup SFU rejects. We discover payload types by
    codec name so the filter tracks aiortc's PT-shuffles across versions.
    """
    return _strip_non_opus_audio(_strip_vp8_video(sdp))


class MultimediaStreamer:
    """Stream video **and** audio over a single WebRTC peer connection.

    Both tracks share one ICE/DTLS session, giving natural A/V
    synchronisation and halving the network setup cost.

    Args:
        client: Cyberwave MQTT client instance.
        create_video_track: Zero-arg factory that returns a fresh
            :class:`BaseVideoTrack`.  Called on every (re)connect.
        create_audio_track: Zero-arg factory that returns a fresh
            :class:`BaseAudioTrack`.  Called on every (re)connect.
        twin_uuid: UUID of the digital twin.
        camera_name: Sensor identifier echoed in the offer for the video
            track (used by the SFU to route answers and recordings).
        mic_name: Sensor identifier for the audio track.
        turn_servers: TURN/STUN server list (default: Cyberwave servers).
        auto_reconnect: Re-establish the connection on drops.
        recording: Whether the SFU should record the video track.
    """


    #: The robot this stream aligns to, set by the driver from rig discovery;
    #: see :func:`~cyberwave.sensor.base_video.add_stream_clock_id`.
    sync_reference_twin_uuid: Optional[str] = None

    def __init__(
        self,
        client: "CyberwaveMQTTClient",
        *,
        create_video_track: Callable[[], BaseVideoTrack],
        create_audio_track: Callable[[], BaseAudioTrack],
        twin_uuid: str,
        camera_name: Optional[str] = None,
        mic_name: Optional[str] = None,
        turn_servers: Optional[list] = None,
        auto_reconnect: bool = True,
        recording: bool = False,
        enable_health_check: bool = True,
    ) -> None:
        self.client = client
        self._create_video_track = create_video_track
        self._create_audio_track = create_audio_track
        self.twin_uuid = twin_uuid
        self.camera_name = camera_name
        self.mic_name = mic_name
        self.auto_reconnect = auto_reconnect
        self._should_record = recording
        self.enable_health_check = enable_health_check
        self.turn_servers = (
            turn_servers if turn_servers is not None else DEFAULT_TURN_SERVERS
        )

        # WebRTC state
        self.pc: Optional[RTCPeerConnection] = None
        self.video_track: Optional[BaseVideoTrack] = None
        self.audio_track: Optional[BaseAudioTrack] = None

        # Answer handling
        self._answer_received = False
        self._answer_data: Optional[dict[str, Any]] = None

        # Reconnect state
        self._should_reconnect = False
        # Set when a monitor reconnect attempt failed and left pc None, so the
        # monitor keeps retrying instead of waiting for a pc that never comes.
        self._reconnect_pending = False
        # Set once the stream has connected (or a start/stop command has taken
        # over). Until then the run loop retries the first connect; afterwards
        # every retry belongs to the monitor.
        self._initial_connect_done = False
        self._is_running = False
        self._monitor_task: Optional[asyncio.Task] = None
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._bad_connection_checks = 0
        self._consent_watch: Optional[ConsentWatch] = None

        # Session tracking
        self._session_id: int = 0
        self._current_offer_session: int = 0
        self._subscribed_to_answer: bool = False

        # Background task (owned by start/stop)
        self._run_task: Optional[asyncio.Task] = None
        self._run_stop_event: Optional[asyncio.Event] = None

        # Health check state
        self._health_check: Optional[Any] = None
        self._health_monitor_task: Optional[asyncio.Task] = None
        self._last_frame_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start streaming with auto-reconnect in a background task.

        Call :meth:`stop` to tear everything down.
        """
        self._run_stop_event = asyncio.Event()
        self._run_task = asyncio.create_task(
            self._run_with_auto_reconnect(stop_event=self._run_stop_event)
        )

    async def stop(self) -> None:
        """Stop streaming and release all resources."""
        if self._run_stop_event is not None:
            self._run_stop_event.set()
        if self._run_task is not None:
            # The run task's own cleanup (its finally block) notices the stop
            # within 0.5 s, then does one bounded close plus its settle and
            # a 0.5 s pause per track. Outlast it, or this wait cancels it partway.
            budget = peer_close.close_budget_s(extra=1.5)
            try:
                await asyncio.wait_for(self._run_task, timeout=budget)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                if not self._run_task.done():
                    self._run_task.cancel()
                    try:
                        await self._run_task
                    except asyncio.CancelledError:
                        pass
            self._run_task = None
            self._run_stop_event = None

        await self._close_peer_connection()
        logger.info("Multimedia streaming stopped")

    # ------------------------------------------------------------------
    # Internal lifecycle
    # ------------------------------------------------------------------

    def _reset_state(self) -> None:
        self._answer_received = False
        self._answer_data = None
        self._bad_connection_checks = 0
        self._session_id += 1

    async def _start_webrtc(self) -> None:
        self._reset_state()
        self._current_offer_session = self._session_id

        logger.info("Starting multimedia WebRTC stream for twin %s", self.twin_uuid)
        await asyncio.sleep(0.1)
        await self._setup_webrtc()
        try:
            await self._perform_signaling()
        except Exception:
            await self._teardown_tracks_and_pc()
            raise
        logger.debug("Multimedia WebRTC connection established")
        asyncio.create_task(self._wait_and_publish_camera_sync_frame())
        if self.enable_health_check:
            self._start_health_check()

    async def _run_with_auto_reconnect(
        self,
        stop_event: Optional[asyncio.Event] = None,
    ) -> None:
        self._is_running = True
        self._event_loop = asyncio.get_running_loop()
        stop = stop_event or asyncio.Event()

        self._subscribe_to_commands()
        if not self._subscribed_to_answer:
            self._subscribe_to_answer()
            self._subscribed_to_answer = True

        self._initial_connect_done = self.pc is not None
        if self.pc is None:
            try:
                await self._start_webrtc()
                self._should_reconnect = self.auto_reconnect
                self._initial_connect_done = True
            except Exception as e:
                logger.error(
                    "Auto-start multimedia stream failed: %s", e, exc_info=True
                )

        if self.auto_reconnect:
            self._monitor_task = asyncio.create_task(self._monitor_connection(stop))

        # Backoff retry only when the *initial* connect failed. Ongoing drops are
        # handled exclusively by _monitor_connection: its reconnect leaves pc None
        # for a few seconds, and a second offer here would overwrite (and leak)
        # the peer connection it is building. A stop command also leaves pc
        # None, and must not be undone.
        _next_retry_at = time.monotonic() + 15.0
        _retry_backoff = 30.0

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
                                "No active multimedia stream — retrying offer..."
                            )
                            await self._start_webrtc()
                            self._should_reconnect = self.auto_reconnect
                            self._initial_connect_done = True
                        except Exception as exc:
                            logger.info(
                                "Multimedia stream retry failed (%s). Will retry in %.0fs.",
                                exc,
                                _retry_backoff,
                            )
                            _next_retry_at = time.monotonic() + _retry_backoff
                            _retry_backoff = min(_retry_backoff * 2, 120.0)
                await asyncio.sleep(0.5)
        finally:
            await self._cleanup_run()

    # ------------------------------------------------------------------
    # WebRTC setup
    # ------------------------------------------------------------------

    async def _setup_webrtc(self) -> None:
        self.video_track = self._create_video_track()
        self.audio_track = self._create_audio_track()

        ice_servers = [
            RTCIceServer(**s) for s in effective_ice_servers(self.turn_servers)
        ]
        # One lost STUN consent answer must not close the stream (see ice_consent).
        apply_ice_consent_patch()
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice_servers))
        self._setup_pc_handlers()
        self.pc.addTrack(self.video_track)
        self.pc.addTrack(self.audio_track)
        self._consent_watch = watch_consent_expiry(
            self.pc, f"twin {self.twin_uuid} camera {self.camera_name} mic {self.mic_name}"
        )

    def _setup_pc_handlers(self) -> None:
        @self.pc.on("connectionstatechange")
        def _on_connectionstatechange() -> None:
            logger.info("WebRTC connection state: %s", self.pc.connectionState)

        @self.pc.on("iceconnectionstatechange")
        def _on_iceconnectionstatechange() -> None:
            logger.info("WebRTC ICE connection state: %s", self.pc.iceConnectionState)

    # ------------------------------------------------------------------
    # Signaling
    # ------------------------------------------------------------------

    async def _perform_signaling(self) -> None:
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)

        deadline = time.monotonic() + 30.0
        while self.pc.iceGatheringState != "complete":
            if time.monotonic() > deadline:
                raise TimeoutError("ICE gathering timed out after 30s")
            await asyncio.sleep(0.1)

        sdp = _filter_multimedia_sdp(self.pc.localDescription.sdp)
        await wait_for_subscriptions(
            self.client, answer_topics(self.client, self.twin_uuid)
        )
        self._send_offer(sdp)
        await self._wait_for_answer()

    def _send_offer(self, sdp: str) -> None:
        prefix = self.client.topic_prefix
        topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/webrtc-offer"

        video_attrs = (
            self.video_track.get_stream_attributes() if self.video_track else {}
        )
        audio_attrs = (
            self.audio_track.get_stream_attributes() if self.audio_track else {}
        )

        offer_payload: dict[str, Any] = {
            "target": "backend",
            "sender": "edge",
            "type": self.pc.localDescription.type,
            "sdp": sdp,
            "timestamp": time.time(),
            "recording": self._should_record,
            "frontend_type": "multimedia",
            "stream_attributes": {
                "video": video_attrs,
                "audio": audio_attrs,
            },
            "sensor": self.camera_name,
            "track_id": self.video_track.id if self.video_track else None,
            "audio_track_id": self.audio_track.id if self.audio_track else None,
            "session_id": f"{self.client.client_id}_multimedia",
        }
        add_stream_clock_id(offer_payload, self.sync_reference_twin_uuid)
        if self.client.publish(topic, offer_payload, qos=2) is False:
            raise ConnectionError("MQTT client refused the offer; not sent")
        logger.info("Published multimedia offer to %s", topic)

    async def _wait_for_answer(self, timeout: float = 60.0) -> None:
        start = time.monotonic()
        while not self._answer_received:
            if time.monotonic() - start > timeout:
                raise TimeoutError("Timeout waiting for WebRTC answer")
            await asyncio.sleep(0.1)

        if self._answer_data is None:
            raise RuntimeError("Answer received but data is None")

        answer = (
            json.loads(self._answer_data)
            if isinstance(self._answer_data, str)
            else self._answer_data
        )
        await self.pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=complete_ice_lite_answer(answer["sdp"]), type=answer["type"]
            )
        )

    def _subscribe_to_answer(self) -> None:
        prefix = self.client.topic_prefix
        answer_topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/webrtc-answer"
        logger.info("Subscribing to WebRTC answer topic: %s", answer_topic)

        def on_answer(data: Any) -> None:
            try:
                if self._session_id != self._current_offer_session:
                    return
                payload = data if isinstance(data, dict) else json.loads(data)
                if payload.get("type") == "offer":
                    return
                if payload.get("type") == "answer" and payload.get("target") == "edge":
                    sdp = payload.get("sdp", "")
                    # A multimedia answer must contain both media sections.
                    # Single-track answers (video-only or audio-only) are left
                    # for the standalone streamer that sent the original offer.
                    if "m=video" not in sdp or "m=audio" not in sdp:
                        logger.debug("Ignoring answer without both m=video and m=audio")
                        return
                    self._answer_data = payload
                    self._answer_received = True
                elif (
                    payload.get("type") == "candidate"
                    and payload.get("target") == "edge"
                ):
                    self._handle_candidate(payload)
            except Exception as e:
                logger.error("Error in multimedia on_answer: %s", e)

        # Key the handler by this stream's identity. The multimedia streamer
        # claims answers by media (both m=video and m=audio) rather than by
        # sensor, so the camera+mic pair identifies it. A reconnect re-subscribes
        # under the same key (replace, no storm), while video-only / audio-only
        # streamers on this shared, twin-scoped topic keep their own handlers.
        subscriber_key = f"av:{self.camera_name}:{self.mic_name}"
        self.client.subscribe(answer_topic, on_answer, subscriber_key=subscriber_key)
        candidate_topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/webrtc-candidate"
        self.client.subscribe(candidate_topic, on_answer, subscriber_key=subscriber_key)

    def _handle_candidate(self, payload: dict[str, Any]) -> None:
        if not self.pc or not payload.get("candidate") or not self._event_loop:
            return
        try:
            from aiortc import RTCIceCandidate

            c = payload["candidate"]
            candidate = RTCIceCandidate(
                candidate=c["candidate"],
                sdpMid=c.get("sdpMid"),
                sdpMLineIndex=c.get("sdpMLineIndex"),
            )
            asyncio.run_coroutine_threadsafe(
                self.pc.addIceCandidate(candidate), self._event_loop
            )
        except Exception as e:
            logger.warning("Failed to add ICE candidate: %s", e)

    def _subscribe_to_commands(self) -> None:
        prefix = self.client.topic_prefix
        command_topic = f"{prefix}cyberwave/twin/{self.twin_uuid}/command"

        def on_command(data: Any) -> None:
            try:
                payload = data if isinstance(data, dict) else json.loads(data)
                if "status" in payload:
                    return
                cmd = payload.get("command")
                if cmd in ("start_video", "start_audio"):
                    asyncio.run_coroutine_threadsafe(
                        self._handle_start_command(), self._event_loop
                    )
                elif cmd in ("stop_video", "stop_audio"):
                    asyncio.run_coroutine_threadsafe(
                        self._handle_stop_command(), self._event_loop
                    )
            except Exception as e:
                logger.error(
                    "Error processing multimedia command: %s", e, exc_info=True
                )

        self.client.subscribe(command_topic, on_command)

    async def _handle_start_command(self) -> None:
        if self.pc is not None:
            return
        try:
            await self._start_webrtc()
            self._should_reconnect = self.auto_reconnect
            self._reconnect_pending = False
            self._initial_connect_done = True
        except Exception as e:
            logger.error("Error starting multimedia stream: %s", e, exc_info=True)

    async def _handle_stop_command(self) -> None:
        # Before the pc check: between reconnect attempts, and while the first
        # connect is being retried, pc is None but a retry would still start
        # the stream the operator just stopped.
        self._should_reconnect = False
        self._reconnect_pending = False
        self._initial_connect_done = True
        if self.pc is None:
            return
        try:
            # Only close the PC; don't call stop() which tears down _run_task
            await self._close_peer_connection()
        except Exception as e:
            logger.error("Error stopping multimedia stream: %s", e, exc_info=True)

    # ------------------------------------------------------------------
    # Connection monitoring
    # ------------------------------------------------------------------

    async def _monitor_connection(self, stop_event: asyncio.Event) -> None:
        """Reconnect a dropped stream; owns every retry after the first connect.

        A failed attempt leaves pc None, so it is tracked in _reconnect_pending:
        otherwise the next pass would wait forever for a pc and never reach the
        backoff. Retries never give up on their own, so a stream outlives any
        uplink outage. A cancelled reconnect parks the monitor rather than
        ending it, so a later start command is watched.
        """
        reconnect_delay = RECONNECT_BASE_DELAY
        max_attempts = FAST_RECONNECT_ATTEMPTS
        attempt = 0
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
                attempt = await self._attempt_reconnect(
                    stop_event, attempt, reconnect_delay, max_attempts
                )
                if attempt < 0:
                    attempt = 0
            await asyncio.sleep(1.0)

    def _is_connection_lost(self) -> bool:
        state = getattr(self.pc, "connectionState", None)
        ice = getattr(self.pc, "iceConnectionState", None)
        bad = state in ("disconnected", "failed", "closed") or ice in (
            "disconnected",
            "failed",
            "closed",
        )
        if bad:
            self._bad_connection_checks += 1
            if self._bad_connection_checks < CONNECTION_LOSS_CONFIRMATION_CHECKS:
                return False
            logger.warning(
                "Multimedia WebRTC connection lost (%s)",
                self._consent_watch.describe_close()
                if self._consent_watch is not None
                else "ICE consent expiry not tracked",
            )
            return True
        if self._bad_connection_checks > 0:
            self._bad_connection_checks = 0
        return False

    async def _attempt_reconnect(
        self,
        stop_event: asyncio.Event,
        attempt: int,
        base_delay: float,
        max_attempts: int,
    ) -> int:
        try:
            await self._close_peer_connection()
            await asyncio.sleep(base_delay)
            if not self._should_reconnect or stop_event.is_set():
                self._reconnect_pending = False
                return -1
            logger.info("Reconnecting multimedia stream (attempt %s)...", attempt + 1)
            await self._start_webrtc()
            self._reconnect_pending = False
            return 0
        except Exception as e:
            attempt += 1
            logger.error("Reconnect attempt failed: %s", e, exc_info=True)
            if attempt == max_attempts:
                logger.error(
                    "Multimedia stream still down after %s reconnect attempts; "
                    "retrying every %.0fs until it connects or is stopped",
                    attempt,
                    reconnect_backoff(attempt),
                )
            self._reconnect_pending = True
            await asyncio.sleep(reconnect_backoff(attempt))
            return attempt

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def _start_health_check(self) -> None:
        if not self.enable_health_check or not self.twin_uuid:
            return
        try:
            from ..edge.health import EdgeHealthCheck

            self._health_check = EdgeHealthCheck(
                mqtt_client=self.client,
                twin_uuids=[self.twin_uuid],
                edge_id=self.twin_uuid,
                stale_timeout=SDK_EDGE_HEALTH_STALE_TIMEOUT_SECONDS,
                interval=SDK_EDGE_HEALTH_INTERVAL_SECONDS,
                # Surface the audio track's typed config on the
                # wire so multimedia twins render ``48 kHz · stereo``
                # from the heartbeat instead of falling back to the
                # asset spec (which silently mis-classifies multi-sensor
                # twins).  Video is left for later — the
                # video track here is a generic ``BaseVideoTrack`` that
                # does not implement ``get_stream_config`` yet.
                stream_config_provider=self._collect_stream_configs,
            )
            self._health_check.start()
            self._last_frame_count = 0
            self._health_monitor_task = asyncio.create_task(self._monitor_frame_count())
            logger.debug("Multimedia health check started")
        except Exception as e:
            logger.warning("Failed to start multimedia health check: %s", e)

    def _collect_stream_configs(self) -> dict[str, dict[str, Any]]:
        """Build the per-stream ``stream_config`` dict.

        Invoked on every heartbeat via the ``stream_config_provider``
        wiring above.  Returns the audio track's
        :meth:`BaseAudioTrack.get_stream_config` under the ``"audio"``
        key — NOT the legacy ``"stream"`` key that audio-only
        publishers use — so when the video side gets a
        ``get_stream_config`` hook later the wire shape
        is already prepared for ``{"video": …, "audio": …}`` per the
        multi-stream design.  Stuffing audio into ``"stream"``
        today would force a wire-breaking rename then.

        Known limitation (shared liveness counters).  ``EdgeHealthCheck``
        tracks ``frame_count`` / ``last_frame_time`` at the instance
        level, and :meth:`_monitor_frame_count` above forwards the
        *video* track's increments via ``update_frame_count``.  After
        this rename, the wire entry ``streams["audio"].frames_sent``
        therefore reflects video frames, not audio packets, while the
        ``stream_config.kind`` says ``"audio"``.  This mismatch is not
        new — previously the same wire data lived under the
        ambiguous ``streams["stream"]`` key — but the rename surfaces
        it.  The dashboard hides ``fps`` / ``frames_sent`` for audio
        rows so users don't see the mismatch; raw MQTT subscribers do.
        Proper fix is one ``EdgeHealthCheck`` per stream (see the
        ``get_health_data`` docstring's "inadequate for drivers with
        truly independent per-stream live metrics" note) — out of
        scope here.

        Empty when the audio track is gone (between reconnects) or
        hasn't implemented the hook — keeps the wire on the legacy
        single-``streams.stream`` shape rather than emitting a
        half-built block.  This causes a transient one-heartbeat
        key flap ("stream" → "audio") during reconnects, accepted
        because ``MultimediaStreamer`` has no production drivers
        today; revisit if/when it does.
        """
        result: dict[str, dict[str, Any]] = {}
        track = self.audio_track
        if track is not None:
            try:
                cfg = track.get_stream_config()
            except Exception as exc:
                logger.debug("Audio track get_stream_config raised: %s", exc)
                cfg = None
            if cfg is not None:
                result["audio"] = cfg
        # Video track is intentionally absent today: ``BaseVideoTrack``
        # has no ``get_stream_config`` hook yet.  When it lands, slot
        # the result in under ``result["video"]`` here.
        return result

    def _stop_health_check(self) -> None:
        if self._health_monitor_task:
            self._health_monitor_task.cancel()
            self._health_monitor_task = None
        if self._health_check:
            try:
                self._health_check.stop()
            except Exception as e:
                logger.warning("Error stopping multimedia health check: %s", e)
            self._health_check = None
        self._last_frame_count = 0

    async def _monitor_frame_count(self) -> None:
        """Poll the video track's frame counter and forward deltas to health check."""
        while self._is_running or self.pc is not None:
            try:
                if self.video_track and self._health_check:
                    current = read_liveness_counter(self.video_track)
                    if current < self._last_frame_count:
                        self._last_frame_count = current
                    if current > self._last_frame_count:
                        for _ in range(current - self._last_frame_count):
                            self._health_check.update_frame_count()
                        self._last_frame_count = current
            except Exception as e:
                logger.debug("Multimedia health monitor error: %s", e)
            await asyncio.sleep(0.1)

    # ------------------------------------------------------------------
    # Sync-frame telemetry
    # ------------------------------------------------------------------

    def _publish_camera_sync_frame(
        self,
        frame_index: int,
        pts: int,
        time_base_num: int,
        time_base_den: int,
        timestamp: float,
        timestamp_monotonic: float,
    ) -> None:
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
            "track_id": self.video_track.id if self.video_track else None,
            "twin_uuid": self.twin_uuid,
            "sensor": self.camera_name,
        }
        add_stream_clock_id(payload, self.sync_reference_twin_uuid)
        self.client.publish(topic, payload, qos=2)
        logger.info(
            f"Published camera_sync_frame: frame_index={frame_index}, pts={pts}, "
            f"time_base={time_base_num}/{time_base_den}, timestamp={timestamp:.3f}"
        )

    async def _wait_and_publish_camera_sync_frame(
        self, sync_frame: int = 30, timeout: float = 10.0
    ) -> None:
        """Wait for the video track to reach *sync_frame* and publish the anchor."""
        if self.video_track:
            self.video_track.sync_frame_target = sync_frame

        start_time = time.time()
        while self.video_track and self.video_track.sync_frame_pts is None:
            if time.time() - start_time > timeout:
                logger.warning(
                    "Timeout waiting for multimedia sync frame %s, current frame: %s",
                    sync_frame,
                    self.video_track.frame_count if self.video_track else 0,
                )
                return
            await asyncio.sleep(0.05)

        if self.video_track and self.video_track.sync_frame_pts is not None:
            frame_index = self.video_track.sync_frame_target
            pts = self.video_track.sync_frame_pts
            timestamp = self.video_track.sync_frame_timestamp
            timestamp_monotonic = self.video_track.sync_frame_timestamp_monotonic
            time_base_num = self.video_track.sync_frame_time_base_num
            time_base_den = self.video_track.sync_frame_time_base_den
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

    # ------------------------------------------------------------------
    # Cleanup helpers
    # ------------------------------------------------------------------

    async def _close_peer_connection(self) -> None:
        """Close the PC and both tracks.  Safe to call from within _run_task."""
        if self._health_monitor_task:
            self._health_monitor_task.cancel()
            try:
                await self._health_monitor_task
            except asyncio.CancelledError:
                pass
        self._stop_health_check()
        if self.pc is not None:
            try:
                await close_peer_connection(self.pc)
            finally:
                self.pc = None
        if self.video_track is not None:
            try:
                self.video_track.close()
                await asyncio.sleep(0.5)
            except Exception as e:
                logger.error("Error closing video track: %s", e)
            finally:
                self.video_track = None
        if self.audio_track is not None:
            try:
                self.audio_track.close()
                await asyncio.sleep(0.5)
            except Exception as e:
                logger.error("Error closing audio track: %s", e)
            finally:
                self.audio_track = None
        self._reset_state()

    async def _teardown_tracks_and_pc(self) -> None:
        """Quick cleanup after failed signaling: a bounded close, then a 0.5 s settle."""
        if self.pc is not None:
            try:
                await close_peer_connection(
                    self.pc, settle=0.5, error_log_level=logging.DEBUG
                )
            finally:
                self.pc = None
        for track in (self.video_track, self.audio_track):
            if track is not None:
                try:
                    track.close()
                except Exception:
                    pass
        self.video_track = None
        self.audio_track = None

    async def _cleanup_run(self) -> None:
        self._is_running = False
        self._should_reconnect = False
        self._event_loop = None
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
            self._monitor_task = None
        await self._close_peer_connection()
