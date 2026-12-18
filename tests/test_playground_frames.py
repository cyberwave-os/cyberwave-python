"""``frames=`` accepts local images and URLs without hand-encoding (CYB-4679).

The run payload must carry every frame, in order, in the
``MLModelFrameSchema`` wire shape that ``POST /mlmodels/{uuid}/run`` sends to
the cloud VLM as one multi-image request.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from cyberwave.models.playground import (
    MAX_IMAGE_BYTES,
    MAX_RUN_REQUEST_BYTES,
    PlaygroundHandle,
    compress_image_bytes,
    encode_frames,
)

_UUID = "11111111-1111-1111-1111-111111111111"


def _png(seed: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + bytes([seed]) * 8


class _Transport:
    def __init__(self) -> None:
        self.body: dict[str, Any] = {}

    def param_serialize(self, **kwargs: Any) -> tuple[Any, ...]:
        self.body = kwargs["body"]
        return ("POST", "/url", {}, None)

    def call_api(self, *_args: Any) -> SimpleNamespace:
        return SimpleNamespace(read=lambda: None)

    def response_deserialize(self, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(data={"status": "completed"})


def _handle() -> tuple[PlaygroundHandle, _Transport]:
    transport = _Transport()
    entry = SimpleNamespace(uuid=_UUID, name="Gemini", allowed_structured_tasks=None)
    return PlaygroundHandle(entry, SimpleNamespace(api_client=transport)), transport  # type: ignore[arg-type]


def test_frames_mix_paths_bytes_urls_and_metadata(tmp_path) -> None:
    path = tmp_path / "frame.png"
    path.write_bytes(_png(1))
    frames = encode_frames(
        [
            str(path),
            _png(2),
            io.BytesIO(_png(3)),
            "https://example.com/frame.jpg",
            "data:image/png;base64,AAAA",
            {"image": _png(4), "camera_id": "wrist", "timestamp": 120.0},
            {"image_url": "https://example.com/top.jpg", "camera_id": "top"},
        ]
    )
    decoded = [base64.b64decode(f["image_base64"]) for f in frames[:3]]
    assert decoded == [_png(1), _png(2), _png(3)]
    assert frames[3] == {"image_url": "https://example.com/frame.jpg"}
    assert frames[4] == {"image_base64": "data:image/png;base64,AAAA"}
    assert frames[5]["camera_id"] == "wrist" and frames[5]["timestamp"] == 120
    assert base64.b64decode(frames[5]["image_base64"]) == _png(4)
    assert frames[6] == {"image_url": "https://example.com/top.jpg", "camera_id": "top"}


@pytest.mark.parametrize(
    "frames",
    [
        ["does/not/exist.png"],
        [{"camera_id": "wrist"}],
        [{"image": _png(1), "image_url": "https://example.com/a.jpg"}],
    ],
)
def test_bad_frames_fail_before_any_request(frames) -> None:
    with pytest.raises(ValueError, match=r"frames\[0\]"):
        encode_frames(frames)


@pytest.mark.parametrize("timestamp", [float("inf"), float("nan"), True, "soon"])
def test_bad_timestamps_fail_before_any_request(timestamp) -> None:
    with pytest.raises(ValueError, match=r"frames\[0\]\.timestamp must be a"):
        encode_frames([{"image": _png(1), "timestamp": timestamp}])


def test_frames_must_be_a_list() -> None:
    with pytest.raises(TypeError, match="list of images"):
        encode_frames("https://example.com/a.jpg")


def test_run_sends_eight_ordered_frames_in_one_request() -> None:
    handle, transport = _handle()
    handle.run(prompt="What changed?", frames=[_png(i) for i in range(8)])
    sent = transport.body["frames"]
    assert [base64.b64decode(f["image_base64"]) for f in sent] == [
        _png(i) for i in range(8)
    ]
    assert transport.body["prompt"] == "What changed?"
    assert transport.body.get("image_base64") is None


def test_primary_image_and_frames_travel_together() -> None:
    handle, transport = _handle()
    handle.run(
        image=_png(9),
        frames=[{"image": _png(1), "camera_id": "wrist", "timestamp": 0}],
    )
    assert base64.b64decode(transport.body["image_base64"]) == _png(9)
    assert transport.body["frames"][0]["camera_id"] == "wrist"
    assert transport.body["frames"][0]["timestamp"] == 0


# ---------------------------------------------------------------------------
# Upload size: every SDK-encoded image <= 1 MiB, the request <= 32 MiB
# ---------------------------------------------------------------------------


def _noise_png(width: int, height: int, mode: str = "RGB") -> bytes:
    """Incompressible PNG: random pixels make it several MiB."""
    from PIL import Image

    channels = len(mode)
    image = Image.frombytes(
        mode, (width, height), os.urandom(width * height * channels)
    )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _size(data: bytes) -> tuple[int, int]:
    from PIL import Image

    return Image.open(io.BytesIO(data)).size


def test_images_within_budget_are_sent_byte_for_byte() -> None:
    """Single-image regression: a small image is never re-encoded."""
    small = _noise_png(64, 64)
    assert compress_image_bytes(small) is small
    handle, transport = _handle()
    handle.run(prompt="x", image=small)
    assert base64.b64decode(transport.body["image_base64"]) == small


def test_large_image_is_compressed_under_one_mib_keeping_aspect() -> None:
    big = _noise_png(3000, 1500)
    assert len(big) > 4 * MAX_IMAGE_BYTES
    out = compress_image_bytes(big)
    assert len(out) <= MAX_IMAGE_BYTES
    assert out[:2] == b"\xff\xd8"  # JPEG
    width, height = _size(out)
    assert abs(width / height - 2.0) < 0.02


def test_transparent_png_is_flattened_before_jpeg() -> None:
    out = compress_image_bytes(_noise_png(1600, 1600, "RGBA"))
    assert len(out) <= MAX_IMAGE_BYTES and out[:2] == b"\xff\xd8"


def test_exif_orientation_survives_the_re_encode() -> None:
    from PIL import Image

    image = Image.frombytes("RGB", (2000, 1000), os.urandom(2000 * 1000 * 3))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° on display
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=100, exif=exif)
    assert len(buf.getvalue()) > MAX_IMAGE_BYTES
    width, height = _size(compress_image_bytes(buf.getvalue()))
    assert height > width


def test_undecodable_or_pillow_less_input_is_left_for_the_server(monkeypatch) -> None:
    blob = b"\x00" * (2 * MAX_IMAGE_BYTES)
    assert compress_image_bytes(blob) is blob
    monkeypatch.setitem(sys.modules, "PIL", None)
    big = b"\x89PNG" + b"\x01" * (2 * MAX_IMAGE_BYTES)
    assert compress_image_bytes(big) is big


def test_eight_large_frames_fit_one_request() -> None:
    handle, transport = _handle()
    big = _noise_png(2000, 2000)
    handle.run(prompt="x", image=big, frames=[big] * 7)
    images = [transport.body["image_base64"]] + [
        frame["image_base64"] for frame in transport.body["frames"]
    ]
    assert len(images) == 8
    assert all(len(base64.b64decode(item)) <= MAX_IMAGE_BYTES for item in images)
    assert len(json.dumps(transport.body)) < MAX_RUN_REQUEST_BYTES


def test_pre_encoded_base64_is_sent_as_given() -> None:
    payload = base64.b64encode(_noise_png(1200, 1200)).decode("ascii")
    handle, transport = _handle()
    handle.run(prompt="x", image_base64=payload, frames=[{"image_base64": payload}])
    assert transport.body["image_base64"] == payload
    assert transport.body["frames"][0]["image_base64"] == payload


def test_request_over_32_mib_fails_before_upload() -> None:
    handle, transport = _handle()
    oversized = "A" * (MAX_RUN_REQUEST_BYTES + 1)
    with pytest.raises(ValueError, match="32 MiB limit"):
        handle.run(prompt="x", image_base64=oversized)
    assert transport.body == {}  # never serialized for the wire


def test_depth_maps_are_never_flattened_by_compression() -> None:
    """A 16-bit depth PNG goes up unchanged; the server rejects it as a frame."""
    from PIL import Image

    depth = Image.frombytes("I;16", (1200, 1200), os.urandom(1200 * 1200 * 2))
    buf = io.BytesIO()
    depth.save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) > MAX_IMAGE_BYTES
    assert compress_image_bytes(data) is data
