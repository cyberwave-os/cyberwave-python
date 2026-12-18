"""A driver must start against the platform's *current* URDF, not a local copy of it.

``urdf_file`` is a stable URL whose content changes: the backend re-renders it in place
from ``universal_schema`` whenever an operator corrects the robot, and deliberately does
not version it. A cached file therefore carries no freshness information whatsoever.

The resolver used to return the cached copy whenever one existed, which meant a long-lived
edge node kept solving IK and collision checks against geometry the platform had already
corrected — for as long as the process lived, with nothing saying so. These tests pin the
replacement contract: download once per process, atomically, and refuse to substitute a
cached file when the download fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cyberwave.driver.kinematics.arm import urdf_source
from cyberwave.driver.kinematics.arm.urdf_source import (
    UrdfResolutionError,
    absolutize_urdf_url,
    resolve_asset_urdf,
    resolve_urdf_url,
)

URL = "https://platform.example/media/urdf_projects/arm-1/robot.urdf"
CURRENT = b"<robot name='arm'><!-- corrected zero --></robot>"
STALE = b"<robot name='arm'><!-- superseded zero --></robot>"


class _Response:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def fresh_process(monkeypatch):
    """A resolver with no record of what this process already refreshed."""
    monkeypatch.setattr(urdf_source, "_refreshed_paths", set())


@pytest.fixture
def downloads(monkeypatch):
    """Record every download and serve ``CURRENT`` unless a test says otherwise."""
    calls: list[str] = []

    def _urlopen(url: str, timeout: float | None = None) -> _Response:
        calls.append(url)
        return _Response(CURRENT)

    monkeypatch.setattr(urdf_source, "urlopen", _urlopen)
    return calls


def _cached_copy(cache_dir: Path, payload: bytes = STALE) -> Path:
    destination = urdf_source._cache_path(URL, cache_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return destination


def test_startup_replaces_an_existing_cached_urdf(tmp_path, fresh_process, downloads):
    """The regression: a cached file must not shortcut the first resolution."""
    cached = _cached_copy(tmp_path)

    resolved = resolve_urdf_url(URL, cache_dir=tmp_path)

    assert downloads == [URL]
    assert Path(resolved) == cached
    assert cached.read_bytes() == CURRENT


def test_a_second_resolution_in_the_same_process_reuses_the_download(
    tmp_path, fresh_process, downloads
):
    """Freshness is per process start, so resolving twice must not re-fetch."""
    first = resolve_urdf_url(URL, cache_dir=tmp_path)
    second = resolve_urdf_url(URL, cache_dir=tmp_path)

    assert first == second
    assert downloads == [URL]


def test_a_new_process_downloads_again(tmp_path, fresh_process, downloads):
    resolve_urdf_url(URL, cache_dir=tmp_path)
    # What a restart looks like: the file survives, the in-process record does not.
    urdf_source._refreshed_paths.clear()

    resolve_urdf_url(URL, cache_dir=tmp_path)

    assert downloads == [URL, URL]


def test_force_redownloads_within_a_process(tmp_path, fresh_process, downloads):
    resolve_urdf_url(URL, cache_dir=tmp_path)
    resolve_urdf_url(URL, cache_dir=tmp_path, force=True)

    assert downloads == [URL, URL]


def test_a_failed_download_refuses_to_serve_the_cached_copy(
    tmp_path, fresh_process, monkeypatch
):
    cached = _cached_copy(tmp_path)

    def _boom(url: str, timeout: float | None = None) -> _Response:
        raise OSError("name resolution failed")

    monkeypatch.setattr(urdf_source, "urlopen", _boom)

    with pytest.raises(UrdfResolutionError) as excinfo:
        resolve_urdf_url(URL, cache_dir=tmp_path)

    # The stale file is left alone — it is not truncated, and no partial is left behind —
    # but it is not handed to the caller either.
    assert cached.read_bytes() == STALE
    assert list(tmp_path.glob("*.part")) == []
    assert "cached URDF carries no freshness information" in str(excinfo.value)


def test_an_empty_response_is_not_written_over_a_good_file(
    tmp_path, fresh_process, monkeypatch
):
    cached = _cached_copy(tmp_path, payload=CURRENT)
    monkeypatch.setattr(
        urdf_source, "urlopen", lambda url, timeout=None: _Response(b"   \n")
    )

    with pytest.raises(UrdfResolutionError):
        resolve_urdf_url(URL, cache_dir=tmp_path)

    assert cached.read_bytes() == CURRENT
    assert list(tmp_path.glob("*.part")) == []


def test_another_processs_partial_download_is_left_alone(
    tmp_path, fresh_process, downloads
):
    """Concurrent downloads of one URL must not share a temp file.

    A fixed ``<name>.part`` sibling is shared by every process fetching the same URL,
    so one truncating it while another renames it publishes an empty URDF.
    """
    cached = _cached_copy(tmp_path)
    foreign = cached.with_name(cached.name + ".part")
    foreign.write_bytes(b"another process, mid-write")

    path = resolve_urdf_url(URL, cache_dir=tmp_path)

    assert Path(path).read_bytes() == CURRENT
    assert foreign.read_bytes() == b"another process, mid-write"


def test_a_non_http_url_is_rejected(tmp_path, fresh_process):
    with pytest.raises(UrdfResolutionError):
        resolve_urdf_url("/vendor/robot.urdf", cache_dir=tmp_path)


# The backend concatenates settings.MEDIA_URL into urdf_file, and that is absolute only in
# production. Every other deployment serves "/media/...", so the SDK has to join it against
# the platform base URL or it is unusable outside prod.
RELATIVE = "/media/urdf_projects/arm-1/robot.urdf"
BASE = "https://platform.example"


def test_a_relative_url_resolves_against_the_base_url(
    tmp_path, fresh_process, downloads
):
    resolve_urdf_url(RELATIVE, base_url=BASE, cache_dir=tmp_path)

    assert downloads == [URL]


def test_a_relative_url_resolves_against_a_base_url_with_a_trailing_slash(
    tmp_path, fresh_process, downloads
):
    resolve_urdf_url(RELATIVE, base_url=BASE + "/", cache_dir=tmp_path)

    assert downloads == [URL]


def test_a_relative_url_falls_back_to_the_base_url_env_var(
    tmp_path, fresh_process, downloads, monkeypatch
):
    monkeypatch.setenv("CYBERWAVE_BASE_URL", BASE)

    resolve_urdf_url(RELATIVE, cache_dir=tmp_path)

    assert downloads == [URL]


def test_a_relative_url_without_any_base_says_so(tmp_path, fresh_process, monkeypatch):
    """The old message named the URL but not the fix, which is the base URL."""
    monkeypatch.delenv("CYBERWAVE_BASE_URL", raising=False)

    with pytest.raises(UrdfResolutionError) as excinfo:
        resolve_urdf_url(RELATIVE, cache_dir=tmp_path)

    assert "no platform base URL" in str(excinfo.value)


def test_an_absolute_url_ignores_the_base_url(tmp_path, fresh_process, downloads):
    """A production urdf_file is already absolute and must not be re-based."""
    resolve_urdf_url(URL, base_url="https://elsewhere.example", cache_dir=tmp_path)

    assert downloads == [URL]


def test_resolve_asset_urdf_passes_the_base_url_through(
    tmp_path, fresh_process, downloads
):
    resolve_asset_urdf({"urdf_file": RELATIVE}, base_url=BASE, cache_dir=tmp_path)

    assert downloads == [URL]


def test_absolutize_leaves_non_rooted_values_alone(monkeypatch):
    """A bare path is not a platform URL; joining it would invent one."""
    monkeypatch.delenv("CYBERWAVE_BASE_URL", raising=False)

    assert absolutize_urdf_url("vendor/robot.urdf", BASE) == "vendor/robot.urdf"
    assert absolutize_urdf_url(URL, BASE) == URL
    assert absolutize_urdf_url(RELATIVE, None) == RELATIVE


def test_resolve_asset_urdf_follows_urdf_file(tmp_path, fresh_process, downloads):
    class _Twin:
        urdf_file = URL

    assert resolve_asset_urdf(_Twin(), cache_dir=tmp_path) == str(
        urdf_source._cache_path(URL, tmp_path)
    )
    assert resolve_asset_urdf({"urdf_file": URL}, cache_dir=tmp_path) is not None
    assert downloads == [URL]  # same URL, same process


def test_an_entity_without_urdf_file_raises(tmp_path, fresh_process):
    with pytest.raises(UrdfResolutionError):
        resolve_asset_urdf({}, cache_dir=tmp_path)
