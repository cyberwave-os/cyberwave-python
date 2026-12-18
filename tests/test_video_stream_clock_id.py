"""Cameras declare the clock_id of their monotonic stamps once per stream."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip(
    "aiortc", reason="aiortc not installed (install with extras: camera)"
)

from cyberwave.sensor import base_video  # noqa: E402
from cyberwave.sensor.base_video import BaseVideoStreamer  # noqa: E402

CLOCK = "boottime:11111111-2222-3333-4444-555555555555"


class _Streamer(BaseVideoStreamer):
    def initialize_track(self):  # pragma: no cover - never called here
        raise NotImplementedError


def _streamer(monkeypatch: pytest.MonkeyPatch, clock_id: str | None) -> _Streamer:
    monkeypatch.setattr(base_video, "local_clock_id", lambda: clock_id)
    client = MagicMock()
    client.client_id = "python-sdk_live_abc"
    client.topic_prefix = ""
    streamer = _Streamer(client, twin_uuid="twin-1", camera_name="wrist")
    streamer.published = []
    monkeypatch.setattr(
        streamer,
        "_publish_message",
        lambda topic, payload: streamer.published.append((topic, payload)),
    )
    return streamer


def test_offer_declares_the_clock_id(monkeypatch: pytest.MonkeyPatch) -> None:
    streamer = _streamer(monkeypatch, CLOCK)
    streamer.pc = SimpleNamespace(localDescription=SimpleNamespace(type="offer"))

    streamer._send_offer("v=0\r\n")

    [(topic, payload)] = streamer.published
    assert topic == "cyberwave/twin/twin-1/webrtc-offer"
    assert payload["clock_id"] == CLOCK


def test_camera_sync_frame_declares_the_clock_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streamer = _streamer(monkeypatch, CLOCK)

    streamer._publish_camera_sync_frame(
        frame_index=30,
        pts=3000,
        time_base_num=1,
        time_base_den=30,
        timestamp=1755300000.5,
        timestamp_monotonic=100.5,
    )

    [(_, payload)] = streamer.published
    assert payload["clock_id"] == CLOCK
    assert payload["timestamp_monotonic"] == 100.5


def test_camera_sync_frame_declares_the_reference_robot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streamer = _streamer(monkeypatch, CLOCK)
    streamer.sync_reference_twin_uuid = "arm-1"
    streamer.pc = SimpleNamespace(localDescription=SimpleNamespace(type="offer"))

    streamer._publish_camera_sync_frame(
        frame_index=30,
        pts=3000,
        time_base_num=1,
        time_base_den=30,
        timestamp=1755300000.5,
        timestamp_monotonic=100.5,
    )
    streamer._send_offer("v=0\r\n")

    for _, payload in streamer.published:
        assert payload["sync_reference_twin_uuid"] == "arm-1"


def test_no_reference_robot_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    streamer = _streamer(monkeypatch, CLOCK)
    streamer.pc = SimpleNamespace(localDescription=SimpleNamespace(type="offer"))

    streamer._send_offer("v=0\r\n")

    [(_, payload)] = streamer.published
    assert "sync_reference_twin_uuid" not in payload


def test_no_clock_id_leaves_out_the_reference_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streamer = _streamer(monkeypatch, None)
    streamer.sync_reference_twin_uuid = "arm-1"
    streamer.pc = SimpleNamespace(localDescription=SimpleNamespace(type="offer"))

    streamer._send_offer("v=0\r\n")

    [(_, payload)] = streamer.published
    assert "sync_reference_twin_uuid" not in payload


def test_no_clock_id_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    streamer = _streamer(monkeypatch, None)
    streamer.pc = SimpleNamespace(localDescription=SimpleNamespace(type="offer"))

    streamer._send_offer("v=0\r\n")

    [(_, payload)] = streamer.published
    assert "clock_id" not in payload


def test_multimedia_sync_frame_declares_the_clock_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("av", reason="pyav not installed")
    from cyberwave.sensor import av_streamer

    monkeypatch.setattr(base_video, "local_clock_id", lambda: CLOCK)
    streamer = av_streamer.MultimediaStreamer.__new__(av_streamer.MultimediaStreamer)
    streamer.client = MagicMock(topic_prefix="")
    streamer.twin_uuid = "twin-1"
    streamer.camera_name = "wrist"
    streamer.video_track = None

    streamer._publish_camera_sync_frame(
        frame_index=30,
        pts=3000,
        time_base_num=1,
        time_base_den=30,
        timestamp=1755300000.5,
        timestamp_monotonic=100.5,
    )

    payload = streamer.client.publish.call_args.args[1]
    assert payload["clock_id"] == CLOCK
