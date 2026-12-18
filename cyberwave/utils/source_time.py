"""Monotonic source stamps on measured joint state.

Every stream stamps its samples with its computer's monotonic clock and says which
clock that is, so the backend can line streams up without trusting wall clocks.
Video already does this: every frame's video sync data carries
``capture_monotonic_ns``. :func:`enrich_joint_update` does it for joint updates,
on every Python publish path.

``clock_epoch_offset_ns`` maps that clock onto the wall clock (epoch ns =
``source_timestamp_ns + clock_epoch_offset_ns``), read by the producer next to
the stamp. A recording maps every stream on one ``clock_id`` through its
reference stream's offset, so streams line up by their monotonic stamps alone
and a wall-clock step between them can't shift one against the other.

``clock_id`` names the clock domain:

- Linux: ``boottime:{boot_id}``, from ``/proc/sys/kernel/random/boot_id``. Every
  container on a computer reads the same ``boot_id``, so they agree on one domain
  without talking to each other. A reboot mints a new one.
- Native macOS: ``monotonic:{kern.bootsessionuuid}``.
- Anywhere else, or when the id can't be read: no ``clock_id``, and nothing is
  stamped. A stamp whose clock can't be named can't be aligned.
"""

from __future__ import annotations

import functools
import logging
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any

from .time_reference import MONOTONIC_CLOCK_NAME, monotonic_ns

logger = logging.getLogger(__name__)

SOURCE_TIMESTAMP_NS_KEY = "source_timestamp_ns"
CLOCK_ID_KEY = "clock_id"
CLOCK_EPOCH_OFFSET_NS_KEY = "clock_epoch_offset_ns"
#: This clock measured against the rig master's, on a rig spread over several
#: computers. See :mod:`cyberwave.driver.rig_clock`.
RIG_CLOCK_KEY = "rig_clock"

_LINUX_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"

# ``clock_id`` values are short names (``boottime:{uuid}``); anything longer is
# not one.
MAX_CLOCK_ID_LENGTH = 128

# Top-level keys of a flat joint ``/update`` payload that are not
# ``joint_name: position`` pairs.
JOINT_UPDATE_METADATA_KEYS = frozenset(
    {
        "source_type",
        "source_subtype",
        "workload_uuid",
        "session_id",
        "stream_instance_id",
        "timestamp",
        "ts",
        "ts_raw",
        "ts_norm",
        "ts_unix",
        "ts_us",
        "type",
        "mqtt_topic",
        "camera_frame_counters",
        "applied_position_targets",
        "positions",
        "velocities",
        "accelerations",
        "efforts",
        "joint_name",
        "joint_state",
        "update_mode",
        SOURCE_TIMESTAMP_NS_KEY,
        CLOCK_ID_KEY,
        CLOCK_EPOCH_OFFSET_NS_KEY,
        RIG_CLOCK_KEY,
    }
)


def _read_linux_boot_id() -> str | None:
    try:
        with open(_LINUX_BOOT_ID_PATH, encoding="ascii") as handle:
            value = handle.read().strip()
    except OSError:
        return None
    return value or None


def _read_darwin_boot_session_uuid() -> str | None:
    try:
        result = subprocess.run(
            ["sysctl", "-n", "kern.bootsessionuuid"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


@functools.lru_cache(maxsize=1)
def local_clock_id() -> str | None:
    """The ``clock_id`` of :func:`~cyberwave.utils.time_reference.monotonic_ns` here.

    Read once per process: the domain only changes on a reboot, which also
    restarts the process. ``None`` when the clock can't be named.
    """
    if sys.platform.startswith("linux"):
        boot_id = _read_linux_boot_id()
        if boot_id is None:
            logger.warning(
                "Cannot read %s; joint updates carry no source_timestamp_ns",
                _LINUX_BOOT_ID_PATH,
            )
            return None
        # CLOCK_BOOTTIME on any kernel since 2.6.39. The fallback clock stops
        # during suspend, so it is a different domain and is named apart.
        kind = "boottime" if MONOTONIC_CLOCK_NAME == "CLOCK_BOOTTIME" else "monotonic"
        return f"{kind}:{boot_id}"
    if sys.platform == "darwin":
        session = _read_darwin_boot_session_uuid()
        if session is None:
            logger.warning(
                "Cannot read kern.bootsessionuuid; joint updates carry no "
                "source_timestamp_ns"
            )
            return None
        return f"monotonic:{session}"
    return None


def clock_epoch_offset_ns() -> int:
    """Wall clock minus :func:`~cyberwave.utils.time_reference.monotonic_ns`, now.

    Read as the tightest of three wall/monotonic/wall brackets, so a preemption
    between the reads costs at most the bracket it lands in.
    """
    best: tuple[int, int] | None = None
    for _ in range(3):
        before = time.time_ns()
        mono = monotonic_ns()
        after = time.time_ns()
        width = after - before
        if best is None or width < best[0]:
            best = (width, before + width // 2 - mono)
    assert best is not None
    return best[1]


def _is_command(payload: Mapping[str, Any]) -> bool:
    if payload.get("as_targets"):
        return True
    return any(isinstance(key, str) and key.startswith("target_") for key in payload)


def _is_joint_value(key: Any, value: Any) -> bool:
    # NaN counts: it moves into ``positions`` with the rest, as an aggregated
    # caller would send it, and readers skip it there.
    if key in JOINT_UPDATE_METADATA_KEYS:
        return False
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _is_stamp(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_clock_id(value: Any) -> bool:
    # Same rule as Vector and the backend: no surrounding whitespace, so a value
    # the SDK publishes is never dropped downstream.
    return (
        isinstance(value, str)
        and value == value.strip()
        and 0 < len(value) <= MAX_CLOCK_ID_LENGTH
    )


def validate_source_stamp(
    source_timestamp_ns: int | None, clock_id: str | None
) -> None:
    """Refuse a stamp a reader could not align.

    ``clock_id`` names the clock of a stamp, so it needs one. A stamp without a
    ``clock_id`` is read from this computer's clock.

    Raises:
        ValueError: ``clock_id`` without ``source_timestamp_ns``, a stamp that is
            not a non-negative integer, or a ``clock_id`` that is empty, longer
            than ``MAX_CLOCK_ID_LENGTH`` or has surrounding whitespace.
    """
    if clock_id is not None and source_timestamp_ns is None:
        raise ValueError("clock_id needs the source_timestamp_ns it names the clock of")
    if source_timestamp_ns is not None and not _is_stamp(source_timestamp_ns):
        raise ValueError(
            "source_timestamp_ns must be a non-negative integer of nanoseconds, "
            f"got {source_timestamp_ns!r}"
        )
    if clock_id is not None and not _is_clock_id(clock_id):
        raise ValueError(
            "clock_id must be a non-empty string without surrounding whitespace, "
            f"got {clock_id!r}"
        )


_STAMP_KEYS = (
    SOURCE_TIMESTAMP_NS_KEY,
    CLOCK_ID_KEY,
    CLOCK_EPOCH_OFFSET_NS_KEY,
    RIG_CLOCK_KEY,
)

_RigClockProvider = Callable[[str], "dict[str, Any] | None"]
_rig_clock_provider: _RigClockProvider | None = None


def set_rig_clock_provider(provider: _RigClockProvider | None) -> None:
    """Install the source of this process's ``rig_clock`` (the rig clock exchange).

    *provider* is called with a stamp's ``clock_id`` and returns the valid
    declaration for it, or ``None``.
    """
    global _rig_clock_provider
    _rig_clock_provider = provider


def _rig_clock_for(clock: str, given: Any = None) -> dict[str, Any] | None:
    if isinstance(given, Mapping) and given.get(CLOCK_ID_KEY) == clock:
        return dict(given)
    provider = _rig_clock_provider
    if provider is None:
        return None
    try:
        return provider(clock)
    except Exception:
        logger.debug("rig_clock provider failed", exc_info=True)
        return None


def _epoch_offset_for(clock: str, given: Any = None) -> int | None:
    if isinstance(given, int) and not isinstance(given, bool):
        return given
    # Only this computer's clock can be read here.
    return clock_epoch_offset_ns() if clock == local_clock_id() else None


def _resolve_stamp(
    payload: Mapping[str, Any],
    source_timestamp_ns: int | None,
    clock_id: str | None,
) -> dict[str, Any] | None:
    """The stamp fields to write, or ``None`` when the update stays unstamped."""
    has_stamp = SOURCE_TIMESTAMP_NS_KEY in payload
    has_clock = CLOCK_ID_KEY in payload
    if has_stamp or has_clock:
        # A stamp the driver already set wins, but only a whole one: half a
        # stamp, or one of the wrong type, can't be aligned and must not look
        # like it can.
        stamp = payload.get(SOURCE_TIMESTAMP_NS_KEY)
        own_clock = payload.get(CLOCK_ID_KEY) if has_clock else local_clock_id()
        if _is_stamp(stamp) and _is_clock_id(own_clock):
            return _stamp_fields(
                stamp,
                own_clock,
                _epoch_offset_for(own_clock, payload.get(CLOCK_EPOCH_OFFSET_NS_KEY)),
                _rig_clock_for(own_clock, payload.get(RIG_CLOCK_KEY)),
            )
        logger.warning(
            "Dropping an incomplete joint source stamp (%s=%r, %s=%r)",
            SOURCE_TIMESTAMP_NS_KEY,
            stamp,
            CLOCK_ID_KEY,
            payload.get(CLOCK_ID_KEY),
        )
        return None
    clock = clock_id if clock_id is not None else local_clock_id()
    if clock is None:
        return None
    stamp = monotonic_ns() if source_timestamp_ns is None else int(source_timestamp_ns)
    return _stamp_fields(stamp, clock, _epoch_offset_for(clock), _rig_clock_for(clock))


def _stamp_fields(
    stamp: int,
    clock: str,
    offset: int | None,
    rig_clock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {SOURCE_TIMESTAMP_NS_KEY: stamp, CLOCK_ID_KEY: clock}
    if offset is not None:
        fields[CLOCK_EPOCH_OFFSET_NS_KEY] = offset
    if rig_clock is not None:
        # Only while the link to the master is valid; an expired one is left out.
        fields[RIG_CLOCK_KEY] = rig_clock
    return fields


def enrich_joint_update(
    twin_uuid: str,
    payload: Any,
    *,
    source_timestamp_ns: int | None = None,
    clock_id: str | None = None,
) -> Any:
    """Add ``source_timestamp_ns``, ``clock_id`` and ``clock_epoch_offset_ns``.

    Stamps a measured joint update. ``clock_epoch_offset_ns`` is added only for
    this computer's clock, the one clock whose offset can be read here.

    Called on every joint ``/update`` publish path. Returns a new dict and never
    mutates ``payload``; anything it leaves alone is returned as is.

    - Commands (``as_targets``, any ``target_*`` field) are never touched.
    - A stamp the driver already set wins: a payload that carries
      ``source_timestamp_ns`` keeps it, with its own ``clock_id`` or, without
      one, this computer's. Half a stamp otherwise (a ``clock_id`` alone, or a
      stamp that is not a non-negative integer) is removed, never published.
    - A flat payload (``{"_1": 0.5, ...}``) becomes aggregated, with positions
      under ``positions``, whenever a field is added. In the flat format, Vector
      and :func:`~cyberwave.driver.ros2.message_payload.joint_positions_from_transport_payload`
      read any unknown top-level number as a joint position.
    - Single-joint updates (``joint_name`` / ``joint_state``) and payloads with no
      joint positions are left alone.

    Args:
        twin_uuid: Twin the update belongs to. Unused on one computer; it picks
            the rig clock offset once updates cross computers.
        payload: The joint ``/update`` message about to be published.
        source_timestamp_ns: When the joints were read, from
            :func:`~cyberwave.utils.time_reference.monotonic_ns`. Defaults to now;
            pass the read time when the publish happens later.
        clock_id: The clock of ``source_timestamp_ns``. Defaults to
            :func:`local_clock_id`.
    """
    del twin_uuid  # Reserved for the rig clock offset across computers.
    if not isinstance(payload, Mapping) or _is_command(payload):
        return payload
    if "joint_name" in payload or "joint_state" in payload:
        return payload

    resolved = _resolve_stamp(payload, source_timestamp_ns, clock_id)
    if resolved is None and not any(key in payload for key in _STAMP_KEYS):
        return payload

    nested = payload.get("positions")
    if isinstance(nested, Mapping):
        message = dict(payload)
    else:
        joints = {k: v for k, v in payload.items() if _is_joint_value(k, v)}
        if not joints:
            return payload
        # A flat payload whose driver stamped it is converted too, so its own
        # stamp is not read as a joint.
        message = {k: v for k, v in payload.items() if k not in joints}
        message["positions"] = joints
        # The aggregated format always carries a wall-clock timestamp, as
        # update_joints_state writes it.
        message.setdefault("timestamp", time.time())

    for key in _STAMP_KEYS:
        message.pop(key, None)
    if resolved is not None:
        message.update(resolved)
    return message
