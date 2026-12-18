"""The SDK against v1 served from the ``Recording`` table (backend CYB-4810).

Under ``VIDEO_RECORDING_CONTAINER=fmp4`` the backend's v1 recordings API reads
``Recording`` rows and adds fields to its responses (``type``, ``status``,
``kind``, ``stream``, playlist routes, the ``/data`` envelope's ``recording``
block and ``camera.format = "hls"``). The SDK needs no change: these tests feed
it v1 bodies as that deployment returns them, for every recording type, through
the generated models, and check what ``list`` and ``get`` make of them.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from cyberwave.exceptions import CyberwaveError
from cyberwave.managers.recordings import (
    RecordingListItem,
    RecordingManager,
    RecordingType,
)
from cyberwave.rest.models.recording_list_item import (
    RecordingListItem as RestRecordingListItem,
)
from cyberwave.rest.models.recording_materializing_schema import (
    RecordingMaterializingSchema,
)
from cyberwave.rest.models.recording_sources_envelope_schema import (
    RecordingSourcesEnvelopeSchema,
)

TWIN = "11111111-1111-4111-8111-111111111111"
ENV = "22222222-2222-4222-8222-222222222222"
START_US = 1_790_000_000_000_000
END_US = START_US + 180_000_000

_STREAM = {
    "container": "fmp4",
    "dir": f"video_telemetry/{TWIN}/cam0/{START_US}",
    "init_path": f"video_telemetry/{TWIN}/cam0/{START_US}/init.mp4",
    "playlist_path": f"video_telemetry/{TWIN}/cam0/{START_US}/playlist.m3u8",
    "first_index": 1,
    "last_index": 3,
    "segment_s": 60,
    "part_s": 180,
}


def _readiness(*streams: str) -> dict[str, Any]:
    return {
        "state": "ready",
        "reason": None,
        "retry_after_seconds": None,
        "streams": [
            {
                "type": s,
                "state": "ready",
                "required": s in ("camera", "robot"),
                "reason": None,
                "ready_until_us": None,
            }
            for s in streams
        ],
    }


def _item(body: dict[str, Any]) -> RecordingListItem:
    """A v1 list item body, through the generated model, as ``list`` wraps it."""
    return RecordingListItem._from_rest(RestRecordingListItem.from_dict(body))


#: One v1 list item per recording type, as an ``fmp4`` deployment lists them.
LIST_ITEMS: dict[str, dict[str, Any]] = {
    "robot": {
        "uuid": "robot-1",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "metadata": {
            "recording_type": "robot",
            "metadata_type": "TwinRecordingMetadata",
            "path": "recordings/robot.parquet",
            "joint_names": ["j1", "j2"],
            "num_rows": 120,
            "start_timestamp_us": START_US,
            "end_timestamp_us": END_US,
            "context": "live",
        },
        "playback_readiness": _readiness("robot"),
        "type": "robot",
        "status": "completed",
        "kind": "robot",
        "session_id": "robot-session",
    },
    "fmp4": {
        "uuid": "part-1",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "metadata": {
            "recording_type": "camera",
            "session_id": "sess-1",
            "sensor_id": "cam0",
            "twin_uuids": [TWIN],
            "start_timestamp_us": START_US,
            "end_timestamp_us": END_US,
            "is_final": True,
            "stream_source": "live",
            "context": "live",
        },
        "playback_readiness": _readiness("camera"),
        "type": "camera",
        "status": "completed",
        "kind": "part",
        "session_id": "sess-1",
        "part_number": 1,
        "part_count": 1,
        "is_final_part": True,
        "playlist_url": f"/api/v1/environments/{ENV}/recordings/part-1/playlist.m3u8",
        "session_playlist_url": (
            f"/api/v1/environments/{ENV}/recordings/part-1/playlist.m3u8?scope=session"
        ),
        "stream": _STREAM,
    },
    # Historical TS / MP4 cameras reach ``Recording`` only through the copy, and
    # keep the ``recording_id`` v1 always listed them under.
    "ts": {
        "uuid": "ts-recording-id",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "metadata": {
            "recording_type": "camera",
            "metadata_type": "CameraRecordingMetadata",
            "recording_id": "ts-recording-id",
            "mp4_path": "videos/ts.mp4",
            "start_timestamp_us": START_US,
            "end_timestamp_us": END_US,
            "context": "live",
        },
        "playback_readiness": _readiness("camera"),
        "type": "camera",
        "status": "completed",
        "kind": None,
    },
    # Each source stands on its own (2026-11-05): depth maps and pointcloud RGB
    # are their own items, with a single depth / pointcloud stream.
    "depth_map": {
        "uuid": "depth-1",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "metadata": {
            "recording_type": "depth_map",
            "session_id": "depth-session",
            "start_timestamp_us": START_US,
            "end_timestamp_us": END_US,
            "frame_count": 4,
            "context": "live",
        },
        "playback_readiness": _readiness("depth"),
        "type": "depth_map",
        "status": "completed",
    },
    "pointcloud_rgb": {
        "uuid": "rgb-1",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "metadata": {
            "recording_type": "pointcloud_rgb",
            "session_id": "rgb-session",
            "start_timestamp_us": START_US,
            "end_timestamp_us": END_US,
            "frame_count": 4,
            "context": "live",
        },
        "playback_readiness": _readiness("pointcloud"),
        "type": "pointcloud_rgb",
        "status": "completed",
    },
    # A camera still links the point clouds recorded with it, for older callers,
    # until CYB-4812 removes the links.
    "camera_linked_depth": {
        "uuid": "cam-depth",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "metadata": {
            "recording_type": "camera",
            "mp4_path": "videos/depth-cam.mp4",
            "pointcloud": {TWIN: "depth-row"},
        },
        "playback_readiness": _readiness("camera", "depth"),
        "type": "camera",
        "status": "completed",
    },
    "camera_linked_rgb": {
        "uuid": "cam-rgb",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "metadata": {
            "recording_type": "camera",
            "mp4_path": "videos/rgb-cam.mp4",
            "colored_pointcloud": {TWIN: "rgb-row"},
        },
        "playback_readiness": _readiness("camera", "pointcloud"),
        "type": "camera",
        "status": "completed",
    },
}


@pytest.mark.parametrize(
    ("name", "types"),
    [
        ("robot", {RecordingType.ROBOT}),
        ("fmp4", {RecordingType.CAMERA}),
        ("ts", {RecordingType.CAMERA}),
        ("depth_map", {RecordingType.DEPTH}),
        ("pointcloud_rgb", {RecordingType.POINTCLOUD}),
        ("camera_linked_depth", {RecordingType.CAMERA, RecordingType.DEPTH}),
        ("camera_linked_rgb", {RecordingType.CAMERA, RecordingType.POINTCLOUD}),
    ],
)
def test_list_items_of_every_type_classify(name: str, types: set) -> None:
    item = _item(LIST_ITEMS[name])

    assert item.uuid == LIST_ITEMS[name]["uuid"]
    assert item.types == frozenset(types)
    assert item.is_playback_ready


def test_list_item_carries_the_added_fields_through_the_generated_model() -> None:
    rest = RestRecordingListItem.from_dict(LIST_ITEMS["fmp4"])

    assert rest.kind == "part"
    assert rest.type == "camera"
    assert rest.stream is not None and rest.stream.first_index == 1
    assert rest.session_playlist_url.endswith("?scope=session")


def test_list_items_of_an_older_server_still_parse() -> None:
    """A deployment reading ``TwinTelemetry`` leaves every added field out."""
    body = {
        key: LIST_ITEMS["ts"][key]
        for key in (
            "uuid",
            "twin_uuid",
            "environment_uuid",
            "metadata",
            "playback_readiness",
        )
    }

    item = _item(body)

    assert item.types == frozenset({RecordingType.CAMERA})


# ============================================================================ get


def _envelope(twin_data: dict[str, Any], recording: dict[str, Any] | None = None):
    return RecordingSourcesEnvelopeSchema.from_dict(
        {
            "items": {
                "is_combined": False,
                "twin_uuids": [TWIN],
                "twin_data": {TWIN: twin_data},
                "start_timestamp_us": START_US,
                "end_timestamp_us": END_US,
            },
            "total": 0,
            "limit": 0,
            "offset": 0,
            "recording": recording,
        }
    )


def _detail(kind: str | None, recording_type: str, **fields: Any) -> dict[str, Any]:
    return {
        "uuid": "row-1",
        "type": recording_type,
        "status": "completed",
        "twin_uuid": TWIN,
        "environment_uuid": ENV,
        "session_id": "sess-1",
        "start_timestamp_us": START_US,
        "end_timestamp_us": END_US,
        "duration_s": 180.0,
        "is_synced": False,
        "kind": kind,
        **fields,
    }


HLS_MEDIA = {
    "format": "hls",
    "playlist_url": f"/api/v1/environments/{ENV}/recordings/part-1/playlist.m3u8",
    "session_playlist_url": (
        f"/api/v1/environments/{ENV}/recordings/part-1/playlist.m3u8?scope=session"
    ),
    "live": False,
    "timing": "sei",
    "segments": [
        {
            "index": i,
            "media_start_s": 60.0 * (i - 1),
            "media_duration_s": 60.0,
            "first_timestamp_us": START_US + (i - 1) * 60_000_000,
            "last_timestamp_us": START_US + i * 60_000_000 - 1,
        }
        for i in (1, 2, 3)
    ],
}

#: The ``/data`` twin entry of every type, as an ``fmp4`` deployment serves it.
TWIN_DATA: dict[str, dict[str, Any]] = {
    "robot": {
        "actuation": {
            "format": "parquet",
            "signed_url": "https://signed.test/robot.parquet",
            "joint_names": ["j1", "j2"],
            "num_rows": 120,
        }
    },
    "fmp4": {
        "camera": {
            "format": "hls",
            "hls": {
                "media": HLS_MEDIA,
                "recording_uuid": "part-1",
                "session_id": "sess-1",
                "status": "completed",
            },
            "first_timestamp_us": START_US,
            "last_timestamp_us": END_US,
        }
    },
    "ts": {"camera": {"format": "mp4", "signed_url": "https://signed.test/ts.mp4"}},
    # A point-cloud item's /data carries its own stream alone.
    "depth_map": {
        "pointcloud": {
            "format": "parquet",
            "status": "ready",
            "signed_url": "https://signed.test/depth.parquet",
        },
    },
    "pointcloud_rgb": {
        "colored_pointcloud": {
            "format": "parquet",
            "status": "ready",
            "signed_url": "https://signed.test/rgb.parquet",
        },
    },
    "camera_linked_depth": {
        "camera": {"format": "mp4", "signed_url": "https://signed.test/cam.mp4"},
        "pointcloud": {
            "format": "parquet",
            "status": "ready",
            "signed_url": "https://signed.test/depth.parquet",
        },
    },
    "camera_linked_rgb": {
        "camera": {"format": "mp4", "signed_url": "https://signed.test/cam.mp4"},
        "colored_pointcloud": {
            "format": "parquet",
            "status": "ready",
            "signed_url": "https://signed.test/rgb.parquet",
        },
    },
    "audio": {
        "camera": {"format": "mp4", "signed_url": "https://signed.test/cam.mp4"},
        "audio": {"signed_url": "https://signed.test/session.mp3"},
    },
}

#: What ``get`` downloads from each, by source.
EXPECTED_SOURCES: dict[str, set[str]] = {
    "robot": {"actuation"},
    # No MP4 exists for an fMP4 part: its media is the HLS stream, which the
    # SDK does not download. Nothing else is lost.
    "fmp4": set(),
    "ts": {"camera"},
    "depth_map": {"pointcloud"},
    "pointcloud_rgb": {"colored_pointcloud"},
    "camera_linked_depth": {"camera", "pointcloud"},
    "camera_linked_rgb": {"camera", "colored_pointcloud"},
    "audio": {"camera", "audio"},
}

RECORDING_BLOCKS: dict[str, dict[str, Any]] = {
    "robot": _detail(
        "robot",
        "robot",
        parquet={"signed_url": "https://signed.test/robot.parquet", "num_rows": 120},
    ),
    "fmp4": _detail("part", "camera", part_number=1, media=HLS_MEDIA, stream=_STREAM),
    "ts": _detail(
        None,
        "camera",
        media={
            "format": "mp4",
            "signed_url": "https://signed.test/ts.mp4",
            "first_timestamp_us": START_US,
            "last_timestamp_us": END_US,
        },
    ),
}


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    fetched: list[str] = []

    def fake_download(url: str, dest: Path, **_: Any) -> None:
        dest.write_bytes(b"data")
        fetched.append(url)

    monkeypatch.setattr(RecordingManager, "_download", staticmethod(fake_download))
    return fetched


@pytest.mark.parametrize("name", sorted(TWIN_DATA))
def test_get_of_every_type(name: str, downloads: list[str]) -> None:
    api = MagicMock()
    api.src_app_api_environments_recordings_get_recording_data.return_value = _envelope(
        TWIN_DATA[name], RECORDING_BLOCKS.get(name)
    )

    recording = RecordingManager(api).get("row-1", environment_id=ENV)

    try:
        assert set(recording.local_paths) == EXPECTED_SOURCES[name]
    finally:
        recording.close()


def test_get_parses_the_recording_block_and_hls_camera() -> None:
    envelope = _envelope(TWIN_DATA["fmp4"], RECORDING_BLOCKS["fmp4"])

    assert envelope.recording is not None
    assert envelope.recording.kind == "part"
    assert envelope.recording.stream.last_index == 3
    camera = envelope.items.twin_data[TWIN]["camera"]
    assert camera["format"] == "hls"
    assert len(camera["hls"]["media"]["segments"]) == 3


def test_get_of_a_part_still_recording_its_first_segment_says_so() -> None:
    api = MagicMock()
    api.src_app_api_environments_recordings_get_recording_data.return_value = (
        RecordingMaterializingSchema.from_dict(
            {
                "detail": "Recording assets are still materializing",
                "playback_readiness": {
                    "state": "materializing",
                    "reason": "camera_hls_pending",
                    "retry_after_seconds": 5,
                    "streams": [
                        {
                            "type": "camera",
                            "state": "materializing",
                            "required": True,
                            "reason": "camera_hls_pending",
                            "ready_until_us": None,
                        }
                    ],
                },
                "retry_after_seconds": 5,
            }
        )
    )

    with pytest.raises(CyberwaveError, match="camera_hls_pending"):
        RecordingManager(api).get("part-1", environment_id=ENV)


def test_list_of_an_fmp4_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    api = MagicMock()
    api.src_app_api_environments_recordings_get_environment_recordings.return_value = (
        SimpleNamespace(
            items=[
                RestRecordingListItem.from_dict(body) for body in LIST_ITEMS.values()
            ],
            next_cursor=None,
            has_more=False,
        )
    )

    items = RecordingManager(api).list(ENV, start="2026-09-21", end="2026-09-21")

    assert [item.uuid for item in items] == [b["uuid"] for b in LIST_ITEMS.values()]
    assert [i.uuid for i in items.filter(RecordingType.DEPTH)] == [
        "depth-1",
        "cam-depth",
    ]
    assert [i.uuid for i in items.filter(RecordingType.POINTCLOUD)] == [
        "rgb-1",
        "cam-rgb",
    ]
    assert [i.uuid for i in items.filter(RecordingType.ROBOT)] == ["robot-1"]
