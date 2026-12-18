"""Run a GStreamer audio pipeline (RTSP audio) and hand out Opus packets or PCM.

The pipeline comes from :func:`~cyberwave.sensor.gst_sources.audio_source_for_url`
and ends in the ``cw_audio_appsink``. A *forwarded* pipeline yields one Opus
packet per buffer (``rtpopusdepay``), passed to *on_opus* with its timestamp in
48 kHz samples; a *decoded* one yields s16le PCM, passed to *on_pcm*. A
pipeline error or end-of-stream (an intercom rebooting) restarts the pipeline
with backoff until :meth:`GstAudioSource.stop`, as
:class:`~cyberwave.sensor.camera_gstreamer.GstH264Source` does for video.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from .gst_sources import redact_credentials
from .rtp_audio import opus_packet_samples

logger = logging.getLogger(__name__)

_RESTART_BACKOFF_S = (1.0, 2.0, 5.0, 10.0)
_NS_PER_SAMPLE = 1e9 / 48000


def _load_gst() -> Any:
    from .camera_gstreamer import _load_gst as load

    return load()


class GstAudioSource:
    """Play an audio pipeline description and deliver what its appsink receives.

    Args:
        description: ``gst-launch`` description ending in ``cw_audio_appsink``.
        forwarded: The appsink receives Opus packets (else s16le PCM).
        on_opus: ``callback(packet, pts_samples, duration_samples)`` for forwarded pipelines.
        on_pcm: ``callback(pcm_bytes)`` for decoded pipelines.
    """

    def __init__(
        self,
        description: str,
        *,
        forwarded: bool,
        on_opus: Callable[[bytes, int, int], None] | None = None,
        on_pcm: Callable[[bytes], None] | None = None,
    ) -> None:
        self.description = description
        self.forwarded = forwarded
        self.on_opus = on_opus
        self.on_pcm = on_pcm
        self.restarts = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pipeline: Any = None
        self._next_pts = 0
        self._pts_base: int | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Build and play the pipeline; a supervisor thread keeps it running."""
        if self.running:
            return
        gst = _load_gst()
        self._stop.clear()
        self._build(gst)
        self._thread = threading.Thread(
            target=self._supervise, args=(gst,), daemon=True, name="gst-audio-source"
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the pipeline and the supervisor. Idempotent."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._teardown()

    def _build(self, gst: Any) -> None:
        pipeline = gst.parse_launch(self.description)
        sink = pipeline.get_by_name("cw_audio_appsink")
        sink.connect("new-sample", self._on_sample, gst)
        if pipeline.set_state(gst.State.PLAYING) == gst.StateChangeReturn.FAILURE:
            pipeline.set_state(gst.State.NULL)
            raise RuntimeError(
                f"GStreamer audio pipeline failed to start: {redact_credentials(self.description)}"
            )
        self._pipeline = pipeline
        # A restarted pipeline restarts its clock; keep the pts moving forward.
        self._pts_base = None
        logger.info("GStreamer audio source playing: %s", redact_credentials(self.description))

    def _teardown(self) -> None:
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            pipeline.set_state(_load_gst().State.NULL)

    def _on_sample(self, sink: Any, gst: Any) -> Any:
        sample = sink.emit("pull-sample")
        if sample is None:
            return gst.FlowReturn.OK
        buf = sample.get_buffer()
        ok, info = buf.map(gst.MapFlags.READ)
        if not ok:
            return gst.FlowReturn.OK
        try:
            data = bytes(info.data)
        finally:
            buf.unmap(info)
        try:
            if self.forwarded:
                self._deliver_opus(data, buf.pts, gst)
            elif self.on_pcm is not None:
                self.on_pcm(data)
        except Exception:
            logger.debug("GStreamer audio callback failed", exc_info=True)
        return gst.FlowReturn.OK

    def _deliver_opus(self, packet: bytes, pts_ns: int, gst: Any) -> None:
        if self.on_opus is None or not packet:
            return
        try:
            duration = opus_packet_samples(packet)
        except ValueError:
            return
        if pts_ns is None or pts_ns == gst.CLOCK_TIME_NONE:
            pts = self._next_pts
        else:
            samples = int(pts_ns / _NS_PER_SAMPLE)
            if self._pts_base is None:
                self._pts_base = samples - self._next_pts
            pts = max(samples - self._pts_base, self._next_pts)
        self._next_pts = pts + duration
        self.on_opus(packet, pts, duration)

    def _supervise(self, gst: Any) -> None:
        """Restart the pipeline on error or end-of-stream until stopped."""
        attempt = 0
        while not self._stop.is_set():
            pipeline = self._pipeline
            if pipeline is None:
                delay = _RESTART_BACKOFF_S[min(attempt, len(_RESTART_BACKOFF_S) - 1)]
                if self._stop.wait(delay):
                    return
                attempt += 1
                try:
                    self._build(gst)
                    self.restarts += 1
                except Exception as exc:
                    logger.warning("GStreamer audio pipeline restart failed: %s", exc)
                continue
            msg = pipeline.get_bus().timed_pop_filtered(
                200 * gst.MSECOND, gst.MessageType.ERROR | gst.MessageType.EOS
            )
            if msg is None:
                attempt = 0
                continue
            if msg.type == gst.MessageType.ERROR:
                err, debug = msg.parse_error()
                logger.warning(
                    "GStreamer audio pipeline error: %s (%s); restarting",
                    redact_credentials(str(err)),
                    redact_credentials(str(debug)),
                )
            else:
                logger.warning("GStreamer audio pipeline reached end of stream; restarting")
            self._teardown()


__all__ = ["GstAudioSource"]
