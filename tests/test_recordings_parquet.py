import types

import pytest

from cyberwave.managers.recordings import RecordingManager, RecordingType


class _Env:
    def __init__(self, twin_data):
        self.items = type("I", (), {"twin_data": twin_data})()


def _make_recording(twin_data, local_paths=None):
    from cyberwave.managers.recordings import Recording

    return Recording(
        uuid="r1",
        twin_uuid="t1",
        environment_uuid="env-1",
        types=frozenset({RecordingType.POINTCLOUD}),
        signed_urls=_Env(twin_data),
        local_paths=local_paths or {},
        tempdir="",
    )


def test_contextual_methods_depth_only():
    rec = _make_recording({"t1": {"pointcloud": {"format": "parquet"}}})
    assert hasattr(rec, "read_depth")
    assert "read_depth" in dir(rec)
    assert not hasattr(rec, "read_pointcloud")
    assert "read_pointcloud" not in dir(rec)
    assert not hasattr(rec, "show_video")
    assert "show_video" not in dir(rec)


def test_contextual_methods_colored_only():
    rec = _make_recording({"t1": {"colored_pointcloud": {"format": "parquet"}}})
    assert hasattr(rec, "read_pointcloud")
    assert "read_pointcloud" in dir(rec)
    assert not hasattr(rec, "read_depth")


def test_contextual_methods_video_present():
    rec = _make_recording({"t1": {"camera": {"signed_url": "https://x/v.mp4"}}})
    assert hasattr(rec, "show_video")
    assert "show_video" in dir(rec)
    assert not hasattr(rec, "read_depth")
    assert not hasattr(rec, "read_pointcloud")


def test_contextual_depth_camera_has_video_and_depth():
    rec = _make_recording(
        {
            "t1": {
                "camera": {"signed_url": "https://x/v.mp4"},
                "pointcloud": {"format": "parquet"},
            }
        }
    )
    assert hasattr(rec, "show_video")
    assert hasattr(rec, "read_depth")
    assert not hasattr(rec, "read_pointcloud")


def test_read_depth_reconstructs_frames(tmp_path):
    np = pytest.importorskip("numpy")
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")

    frame = np.arange(4 * 5, dtype=np.uint16).reshape(4, 5)
    table = pa.table(
        {
            "timestamp_us": [10],
            "rows": [4],
            "cols": [5],
            "dtype": ["uint16"],
            "data": [frame.tobytes()],
        }
    )
    path = tmp_path / "depth.parquet"
    pq.write_table(table, str(path))

    rec = _make_recording(
        {"t1": {"pointcloud": {"format": "parquet"}}},
        local_paths={"pointcloud": [path]},
    )
    frames = rec.read_depth()
    assert len(frames) == 1
    assert frames[0]["timestamp_us"] == 10
    assert np.array_equal(frames[0]["frame"], frame)


def test_read_depth_joins_multiple_parts_in_timestamp_order(tmp_path):
    """Several downloaded depth parquet parts are joined and returned in
    timestamp order, even when the parts arrive out of order on disk."""
    np = pytest.importorskip("numpy")
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")

    def _write(name, ts):
        frame = np.full((2, 2), ts, dtype=np.uint16)
        table = pa.table(
            {
                "timestamp_us": [ts],
                "rows": [2],
                "cols": [2],
                "dtype": ["uint16"],
                "data": [frame.tobytes()],
            }
        )
        path = tmp_path / name
        pq.write_table(table, str(path))
        return path

    # Part filenames sort so the later-timestamp part comes first lexically;
    # the reader must still emit frames in timestamp order.
    p_late = _write("a_part.parquet", 30)
    p_early = _write("b_part.parquet", 10)

    rec = _make_recording(
        {"t1": {"pointcloud": {"format": "parquet"}}},
        local_paths={"pointcloud": [p_late, p_early]},
    )
    frames = rec.read_depth()
    assert [f["timestamp_us"] for f in frames] == [10, 30]


def _native_part(tmp_path, name, frames, *, encoding, layout):
    """A Parquet part as the backend's sensor writer lays it out."""
    np = pytest.importorskip("numpy")
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")

    def encode(frame):
        raw = np.ascontiguousarray(frame).astype(frame.dtype.newbyteorder("<"))
        data = raw.tobytes()
        if encoding == "byte_planes":
            k = raw.dtype.itemsize
            data = np.frombuffer(data, dtype=np.uint8).reshape(-1, k).T.tobytes()
        return data

    # Like SensorParquetWriter: the schema has no metadata; the cyberwave.*
    # keys go to the footer at close, so they are not in schema_arrow.
    schema = pa.schema(
        [
            ("timestamp_us", pa.int64()),
            ("rows", pa.int32()),
            ("cols", pa.int32()),
            ("dtype", pa.string()),
            ("data", pa.binary()),
        ]
    )
    table = pa.table(
        {
            "timestamp_us": [ts for ts, _ in frames],
            "rows": [f.shape[0] for _, f in frames],
            "cols": [f.shape[1] for _, f in frames],
            "dtype": [f.dtype.name for _, f in frames],
            "data": [encode(f) for _, f in frames],
        },
        schema=schema,
    )
    path = tmp_path / name
    writer = pq.ParquetWriter(str(path), schema, compression="zstd")
    writer.write_table(table)
    writer.add_key_value_metadata(
        {
            "cyberwave.schema_version": "1",
            "cyberwave.encoding": encoding,
            "cyberwave.layout": layout,
        }
    )
    writer.close()
    assert pq.ParquetFile(str(path)).schema_arrow.metadata is None
    return path


@pytest.mark.parametrize("encoding", ["raw", "byte_planes"])
def test_read_depth_decodes_native_parquet_parts(tmp_path, encoding):
    np = pytest.importorskip("numpy")
    frames = [(10, np.arange(20, dtype=np.uint16).reshape(4, 5) * 300)]
    path = _native_part(
        tmp_path, "depth.parquet", frames, encoding=encoding, layout="depth_u16"
    )
    rec = _make_recording(
        {"t1": {"pointcloud": {"format": "parquet"}}},
        local_paths={"pointcloud": [path]},
    )
    (frame,) = rec.read_depth()
    assert frame["timestamp_us"] == 10
    assert frame["frame"].dtype == np.uint16
    assert np.array_equal(frame["frame"], frames[0][1])


@pytest.mark.parametrize("encoding", ["raw", "byte_planes"])
def test_read_pointcloud_decodes_native_parquet_parts(tmp_path, encoding):
    np = pytest.importorskip("numpy")
    cloud = np.random.default_rng(1).normal(size=(7, 6)).astype("<f4")
    path = _native_part(
        tmp_path, "cloud.parquet", [(5, cloud)], encoding=encoding, layout="xyzrgb"
    )
    rec = _make_recording(
        {"t1": {"colored_pointcloud": {"format": "parquet"}}},
        local_paths={"colored_pointcloud": [path]},
    )
    (frame,) = rec.read_pointcloud()
    assert np.array_equal(frame["frame"], cloud)


def test_read_pointcloud_joins_legacy_and_native_parts(tmp_path):
    """A stream spanning a FlatBuffer-era recording (served converted, no
    footer keys, int64 columns) and native byte-plane parts reads as one."""
    np = pytest.importorskip("numpy")
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")

    legacy_cloud = np.full((2, 3), 1.5, dtype="<f4")
    legacy = tmp_path / "legacy.parquet"
    pq.write_table(
        pa.table(
            {
                "timestamp_us": [1],
                "rows": [2],
                "cols": [3],
                "dtype": ["float32"],
                "data": [legacy_cloud.tobytes()],
            }
        ),
        str(legacy),
    )
    native_cloud = np.arange(12, dtype="<f4").reshape(4, 3)
    native = _native_part(
        tmp_path,
        "native.parquet",
        [(9, native_cloud)],
        encoding="byte_planes",
        layout="xyz",
    )

    rec = _make_recording(
        {"t1": {"colored_pointcloud": {"format": "parquet"}}},
        local_paths={"colored_pointcloud": [native, legacy]},
    )
    frames = rec.read_pointcloud()
    assert [f["timestamp_us"] for f in frames] == [1, 9]
    assert np.array_equal(frames[0]["frame"], legacy_cloud)
    assert np.array_equal(frames[1]["frame"], native_cloud)


def test_read_refuses_an_unknown_encoding(tmp_path):
    pytest.importorskip("numpy")
    import numpy as np

    from cyberwave.exceptions import CyberwaveError

    path = _native_part(
        tmp_path,
        "future.parquet",
        [(1, np.zeros((1, 3), dtype="<f4"))],
        encoding="delta",  # a future encoding this SDK does not know
        layout="xyz",
    )
    rec = _make_recording(
        {"t1": {"colored_pointcloud": {"format": "parquet"}}},
        local_paths={"colored_pointcloud": [path]},
    )
    with pytest.raises(CyberwaveError, match="unknown frame encoding 'delta'"):
        rec.read_pointcloud()


def test_missing_contextual_method_raises_attribute_error():
    rec = _make_recording({"t1": {"pointcloud": {"format": "parquet"}}})
    with pytest.raises(AttributeError):
        rec.read_pointcloud  # noqa: B018 — attribute access should raise
    _ = types  # import used by other helpers


def test_collect_sources_ready_parquet():
    env = _Env(
        {
            "twin-1": {
                "colored_pointcloud": {
                    "format": "parquet",
                    "status": "ready",
                    "signed_url": "https://x/y.parquet",
                    "timestamps": [1, 2],
                }
            }
        }
    )
    sources = RecordingManager._collect_sources(env)
    assert ("colored_pointcloud", "https://x/y.parquet", "y.parquet") in [
        (s, u, n) for (s, u, n) in sources
    ]


def test_collect_sources_generating_is_skipped():
    env = _Env(
        {
            "twin-1": {
                "pointcloud": {
                    "format": "parquet",
                    "status": "generating",
                    "signed_url": None,
                    "message": "Parquet is being generated, retry in a few minutes.",
                }
            }
        }
    )
    sources = RecordingManager._collect_sources(env)
    assert sources == []


def test_collect_sources_flatbuffer_unchanged():
    env = _Env(
        {
            "twin-1": {
                "pointcloud": {
                    "format": "flatbuffer",
                    "signed_urls": ["https://x/a.fb", "https://x/b.fb"],
                }
            }
        }
    )
    sources = RecordingManager._collect_sources(env)
    assert len(sources) == 2
    assert all(n.endswith(".fb") for (_s, _u, n) in sources)
