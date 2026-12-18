"""RTP time of frames sent as they arrive."""

from __future__ import annotations

import pytest

pytest.importorskip(
    "aiortc", reason="aiortc not installed (install with extras: camera)"
)

from cyberwave.sensor.base_video import RtpClock


def test_rtp_clock_counts_90khz_from_the_first_frame_and_always_rises() -> None:
    clock = RtpClock()
    pts = [clock.pts(t) for t in (10.0, 10.5, 10.5, 10.2, 11.0)]
    assert pts == [0, 45000, 45001, 45002, 90000]
