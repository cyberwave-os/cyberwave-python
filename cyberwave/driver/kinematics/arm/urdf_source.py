"""Resolve a robot's URDF from the platform, for the libraries that need a file.

pinocchio, frax and ros2_control all take a URDF path. That is fine — a URDF is a
perfectly good *input format*. What is not fine is which URDF: the file has to be the one
the platform derives from ``universal_schema``, because that is where a robot's truth
lives and where operators correct it.

Two ways drivers used to get this wrong:

* a hardcoded URL to a specific project's archive on the CDN, which pins the driver to
  one revision of one robot and never sees a schema correction;
* the project's ``main.zip``/``upload.zip``, which is the *pristine upload* — deliberately
  never rewritten — so a joint zero fixed months ago is still wrong in it.

``resolve_asset_urdf`` follows the twin or asset's ``urdf_file`` URL instead. The backend
renders that file from the schema (``src.lib.urdf_schema_export``), so it carries every
patch, every authored correction, and the robot's ``<ros2_control>`` / ``<transmission>``
blocks. It fetches the URDF only, never the meshes the URDF references.

``urdf_file`` is a *stable URL whose content changes*: the platform re-renders it in place
whenever the schema changes, and deliberately does not version it. So a local copy carries
no freshness information at all, and the cache under ``~/.cyberwave/urdf/`` cannot be a
freshness mechanism — it is only there to make repeated resolutions within one process
cheap and to keep the file whole while it is replaced. Every process start re-downloads,
which is the point at which a driver can still safely change its mind about the geometry
it is about to move hardware with. It used to return the cached file whenever one existed,
so a long-lived edge node could run for weeks against a URDF an operator had already
corrected, and nothing said so.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(
    os.environ.get("CYBERWAVE_URDF_CACHE_DIR") or Path.home() / ".cyberwave" / "urdf"
)

#: Seconds to wait on a platform URDF download before giving up.
#:
#: Public because edge nodes install the same URDF to their own destination instead of
#: this cache, so they call ``urlopen`` themselves. Without a shared constant one of
#: them omitted the timeout entirely, and ``urlopen`` has none by default — a stalled
#: media connection blocked hardware-node startup indefinitely, which reads as a hung
#: node rather than as a failed download.
URDF_DOWNLOAD_TIMEOUT_S = 60

# Cache paths this process has already refreshed. Keyed by resolved path, so it accounts
# for both the URL and the cache directory. Never persisted: "refreshed" is a property of
# a process lifetime, and persisting it would be the staleness bug all over again.
_refreshed_paths: set[str] = set()


class UrdfResolutionError(RuntimeError):
    """The platform's URDF for this robot could not be resolved.

    Raised rather than returning a fallback path. A driver that silently falls back to a
    stale or vendor URDF will move real hardware to the wrong pose, so refusing to start
    is the safer failure.
    """


def _cache_path(url: str, cache_dir: Path) -> Path:
    """A stable per-URL cache path that keeps the original filename readable.

    The URL is hashed rather than sanitized into a path so two projects with the same
    ``robot.urdf`` basename cannot collide, while the basename is kept as the suffix so
    ``ls ~/.cyberwave/urdf`` is self-describing.
    """
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    name = Path(urlparse(url).path).name or "robot.urdf"
    return cache_dir / f"{digest}-{name}"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=URDF_DOWNLOAD_TIMEOUT_S) as response:  # noqa: S310
        payload = response.read()
    if not payload.strip():
        raise UrdfResolutionError(f"URDF at {url} is empty")
    # Written via a temp sibling then renamed, so a driver reading the cache concurrently
    # never sees a half-written URDF — and so a failed download leaves the previous file
    # intact instead of truncating it to nothing. The temp name is unique per call: a
    # fixed ``.part`` name is shared by two processes fetching the same URL, and one
    # truncating it under the other's rename publishes an empty file.
    fd, name = tempfile.mkstemp(
        dir=destination.parent, prefix=destination.name + ".", suffix=".part"
    )
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def absolutize_urdf_url(url: str, base_url: str | None = None) -> str:
    """Resolve a possibly root-relative ``urdf_file`` against the platform's base URL.

    The backend builds ``urdf_file`` by concatenating ``settings.MEDIA_URL``, which is
    absolute only in production — every other deployment (local, test, and anything not
    overriding it) serves ``/media/urdf_projects/...``. That is correct for a browser and
    useless to an SDK, so the join happens here rather than by forcing an absolute
    ``MEDIA_URL`` server-side, which would hardcode one hostname and break access from
    Docker or another machine.

    Absolute URLs are returned untouched. When there is no base to join against, the
    relative URL is returned as-is so the caller reports the original value.
    """
    if not url or url.startswith(("http://", "https://")):
        return url
    if not url.startswith("/"):
        return url

    base = base_url or os.environ.get("CYBERWAVE_BASE_URL")
    if not base:
        return url
    return urljoin(base.rstrip("/") + "/", url.lstrip("/"))


def resolve_urdf_url(
    url: str,
    *,
    base_url: str | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> str:
    """Download ``url`` into the local cache and return the file path.

    Downloads on the first resolution of this URL in this process — even when a cached
    copy exists — because the platform re-renders ``urdf_file`` in place and a local file
    therefore says nothing about whether it is current. Later resolutions of the same URL
    reuse what this process already fetched; ``force`` re-downloads unconditionally.

    A failed download raises rather than falling back to the cached copy. That copy may be
    the pre-correction geometry, and a driver that starts against it moves real hardware to
    the wrong pose — refusing to start is the safer failure.

    ``base_url`` resolves a root-relative ``urdf_file`` — see :func:`absolutize_urdf_url`.
    Pass ``client.config.base_url``; it falls back to ``CYBERWAVE_BASE_URL``.
    """
    resolved = absolutize_urdf_url(url, base_url)
    if not resolved or not resolved.startswith(("http://", "https://")):
        if resolved and resolved.startswith("/"):
            raise UrdfResolutionError(
                f"URDF URL {resolved!r} is relative and no platform base URL was "
                "available to resolve it against. Pass base_url=client.config.base_url, "
                "or set CYBERWAVE_BASE_URL."
            )
        raise UrdfResolutionError(f"Not a downloadable URDF URL: {url!r}")
    url = resolved

    destination = _cache_path(url, cache_dir or DEFAULT_CACHE_DIR)
    if destination.exists() and str(destination) in _refreshed_paths and not force:
        logger.debug("Reusing URDF %s refreshed earlier in this process", destination)
        return str(destination)

    logger.info("Downloading platform URDF %s -> %s", url, destination)
    try:
        _download(url, destination)
    except UrdfResolutionError:
        raise
    except Exception as exc:
        raise UrdfResolutionError(
            f"Could not download the URDF at {url}: {exc}. Refusing to fall back to "
            f"{destination} — a cached URDF carries no freshness information, so it may "
            "describe geometry the platform has already corrected."
        ) from exc
    _refreshed_paths.add(str(destination))
    return str(destination)


def resolve_asset_urdf(
    entity: Any,
    *,
    base_url: str | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> str:
    """Return a local path to the platform's URDF for a twin or asset.

    ``entity`` is anything carrying a ``urdf_file`` URL — a ``TwinSchema``, an
    ``AssetSchema``, or a plain mapping from a REST response. That field points at the
    schema-derived served URDF.

    Prefer the ``AssetSchema`` when the robot's own URDF is wanted: a twin's
    ``urdf_file`` becomes the composed multi-robot ``scene.urdf`` once an environment
    URDF bundle has set ``urdf_file_override`` on it, while the asset's never does.

    URDF only: this downloads the single ``.urdf`` file, not the meshes it references.
    The mesh URIs inside it are left as the platform wrote them, so a caller that loads
    collision or visual geometry has to install the meshes itself (they are in the
    twin's ``zip_file`` archive).

    ``base_url`` resolves the root-relative ``urdf_file`` that every non-production
    backend emits. Pass ``client.config.base_url``; it falls back to
    ``CYBERWAVE_BASE_URL``.
    """
    url = None
    if isinstance(entity, dict):
        url = entity.get("urdf_file")
    else:
        url = getattr(entity, "urdf_file", None)

    if not url:
        raise UrdfResolutionError(
            "This twin/asset has no urdf_file URL, so the platform has no URDF to serve "
            "for it. Upload a URDF for the asset, or rebuild its universal_schema."
        )
    return resolve_urdf_url(
        str(url), base_url=base_url, cache_dir=cache_dir, force=force
    )


__all__ = [
    "DEFAULT_CACHE_DIR",
    "URDF_DOWNLOAD_TIMEOUT_S",
    "UrdfResolutionError",
    "absolutize_urdf_url",
    "resolve_asset_urdf",
    "resolve_urdf_url",
]
