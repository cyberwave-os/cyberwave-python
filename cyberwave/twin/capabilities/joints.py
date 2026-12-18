"""Joints handle and nested calibration REST API."""

from __future__ import annotations

import copy
import math
import os
import sys
import threading
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence

from ...consumers.callback_hub import CallbackHub, StateSubscription
from ...consumers.mqtt_live_view import LiveMappingView
from ...constants import EDGE_STATE_SOURCE_TYPES
from ...exceptions import TwinStateUnavailableError
from ...data.state_representation import parse_joint_mqtt_payload
from ...manifest.driver_config import (
    JOINT_UPDATE_TOPIC_SLUG,
    LOCOMOTION_COMMANDS,
    supported_mqtt_commands,
)
from ...mqtt.state import (
    FIRST_READ_TIMEOUT_S,
    attach_topic_listener,
    mqtt_client_for,
)

from .._helpers import _default_control_source_type, _normalize_locomotion_source_type
from ..runtime_state import (
    active_runtime_mode,
    new_runtime_ready_events,
    runtime_mode_from_mqtt_source_type,
)

if TYPE_CHECKING:
    from ..base import Twin
    from cyberwave.rest.models.twin_joint_calibration_schema import (
        TwinJointCalibrationSchema,
    )

_JOINT_DATA_KINDS = frozenset({"position", "velocity", "acceleration", "effort"})
_CONTROLLABLE_JOINT_TYPES = frozenset({"revolute", "prismatic", "continuous"})
# Write-side channel per ``what_data`` kind. Each kind has its own wire channel;
# ``acceleration`` (rad/s² or m/s²) and ``effort`` (N·m or N) are never aliased.
_MQTT_SET_KEY = {
    "position": "positions",
    "velocity": "velocities",
    "acceleration": "accelerations",
    "effort": "efforts",
}

# Names that must not be resolved as joint keys via ``__getattr__`` (avoids touching ``_twin`` APIs).
_JOINTS_HANDLE_RESERVED_ATTRS = frozenset(
    {"twin", "client", "uuid", "name", "capabilities", "asset_id", "environment_id"}
)


def _local_universal_schema(twin: Twin) -> dict[str, Any] | None:
    """Read universal schema from twin/asset payloads without a REST round-trip."""
    data = twin._data
    if hasattr(data, "universal_schema"):
        raw = data.universal_schema
        if isinstance(raw, dict):
            return raw
    if isinstance(data, dict):
        raw = data.get("universal_schema")
        if isinstance(raw, dict):
            return raw

    asset_id = twin.asset_id
    if not asset_id:
        return None
    try:
        asset = twin.client.assets.get(asset_id)
    except Exception:
        return None
    if hasattr(asset, "universal_schema") and isinstance(asset.universal_schema, dict):
        return asset.universal_schema
    if isinstance(asset, dict) and isinstance(asset.get("universal_schema"), dict):
        return asset["universal_schema"]
    return None


def controllable_joint_names(twin: Twin) -> List[str]:
    """Joint names from the twin universal schema (revolute, prismatic, continuous).

    Sorted by name on purpose: recordings store joint state and actions in sorted
    order, and trained policies expect it. To find a specific joint, match by name
    rather than by position in this list.
    """
    schema = _local_universal_schema(twin)
    if not schema:
        return []
    joints = schema.get("joints", [])
    controllable = [
        j["name"]
        for j in joints
        if isinstance(j, dict)
        and j.get("name")
        and j.get("type") in _CONTROLLABLE_JOINT_TYPES
    ]
    return sorted(controllable)


def wheel_joint_names(twin: Twin) -> frozenset[str]:
    """Wheels the platform reports in ``capabilities.wheel_joints``.

    A wheel is driven by speed: it is a joint to read, never a target angle.
    """
    names = twin.capabilities.get("wheel_joints")
    if not isinstance(names, list):
        return frozenset()
    return frozenset(name for name in names if isinstance(name, str))


# Catalog commands that move a mobile base.
_BASE_DRIVE_COMMANDS = (LOCOMOTION_COMMANDS - {"stop"}) | {"cmd_vel"}


def _base_drive_advice(twin: Twin, source_type: str) -> str:
    """Name a call that drives *twin*'s base, as its command catalog allows."""
    default_source = _default_control_source_type(twin.client)
    arg = "" if source_type == default_source else f"source_type={source_type!r}"
    schema = twin.driver.get_mqtt_schema()
    if hasattr(twin, "move_forward"):
        try:
            twin._validate_outbound_command(
                "move_forward",
                schema,
                source_type=_normalize_locomotion_source_type(source_type),
            )
        except ValueError:
            pass
        else:
            return f"Drive the base with move_forward({arg}) or turn_left({arg})."
    drive = [name for name in supported_mqtt_commands(schema) if name in _BASE_DRIVE_COMMANDS]
    if drive:
        # Catalog commands take arguments, so show where they go.
        call_args = f"..., {arg}" if arg else "..."
        calls = " or ".join(f"twin.commands.{name}({call_args})" for name in drive)
        return f"Drive the base with its catalog command: {calls}."
    if not hasattr(twin, "move_forward"):
        return "Its command catalog has no drive command."
    return (
        "Its command catalog has no drive command; in simulation, "
        "move_forward(source_type='sim') drives any mobile base."
    )


_SDK_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + os.sep


def _caller_stacklevel() -> int:
    """``warnings.warn`` stacklevel of the first caller outside the SDK.

    Shortcuts such as ``twin.set_joints`` would otherwise blame their own line.
    """
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_SDK_DIR):
        frame = frame.f_back
        level += 1
    return level


def _normalize_what_data(what_data: Sequence[str]) -> List[str]:
    kinds = [str(k).strip().lower() for k in what_data if str(k).strip()]
    if not kinds:
        kinds = ["position"]
    unknown = set(kinds) - _JOINT_DATA_KINDS
    if unknown:
        raise ValueError(
            f"Unknown what_data kind(s): {sorted(unknown)}. "
            f"Use: {sorted(_JOINT_DATA_KINDS)}"
        )
    return kinds


def _resolve_joint_names(
    names: Sequence[str],
    *,
    what_joints: Optional[Sequence[str]] = None,
) -> List[str]:
    names = list(names)
    if what_joints is None:
        return names
    requested = list(what_joints)
    unknown = set(requested) - set(names)
    if names and unknown:
        raise ValueError(
            f"Unknown joint name(s): {sorted(unknown)}. "
            f"Controllable: {names}"
        )
    return requested


class JointsCalibrationHandle:
    """Joint calibration metadata (REST only — no outbound MQTT gate)."""

    def __init__(self, twin: Twin) -> None:
        self._twin = twin

    def get(self, robot_type: Optional[str] = None) -> Any:
        return self._twin.client.twins.get_calibration(self._twin.uuid, robot_type=robot_type)

    def set(
        self,
        joint_calibration: "TwinJointCalibrationSchema | dict[str, Any]",
        robot_type: str,
    ) -> Any:
        return self._twin.client.twins.update_calibration(
            self._twin.uuid, joint_calibration, robot_type
        )

    def delete(self, robot_type: Optional[str] = None) -> None:
        self._twin.client.twins.delete_calibration(self._twin.uuid, robot_type=robot_type)


class JointStateView(LiveMappingView):
    """Live dict of joint state; refreshes in place on every MQTT update."""

    def __init__(
        self,
        handle: "JointsHandle",
        *,
        what_joints: Optional[Sequence[str]],
        kinds: Sequence[str],
    ) -> None:
        self._handle = handle
        self._what_joints = what_joints
        self._kinds = list(kinds)
        super().__init__(handle._joint_hub, self._compute_data)

    def _compute_data(self) -> Dict[str, Any]:
        handle = self._handle
        mode = handle._active_runtime_mode()
        with handle._joint_lock:
            curr = copy.deepcopy(handle._ensure_curr_joints(mode))
            handle._merge_list_joints_into(curr)
        if self._what_joints is None:
            names = sorted(curr.keys())
        else:
            names = _resolve_joint_names(handle._names(), what_joints=self._what_joints)
        if len(self._kinds) == 1 and self._kinds[0] == "position":
            return {name: curr.get(name, {}).get("position", 0.0) for name in names}
        result: Dict[str, Dict[str, float]] = {}
        for kind in self._kinds:
            result[kind] = {name: curr.get(name, {}).get(kind, 0.0) for name in names}
        return result

    def __repr__(self) -> str:
        return f"JointStateView({dict.__repr__(self)})"


class JointsHandle:
    """Grouped joint state — background MQTT listener keeps ``_curr_joints`` fresh."""

    def __init__(self, twin: Twin) -> None:
        object.__setattr__(self, "_twin", twin)
        object.__setattr__(self, "_curr_joints_by_mode", {})
        object.__setattr__(self, "_joint_attached_topics", set())
        object.__setattr__(self, "_joint_listeners_attached", False)
        object.__setattr__(self, "_received_mqtt_by_mode", new_runtime_ready_events())
        object.__setattr__(self, "_joint_lock", threading.Lock())
        object.__setattr__(self, "_calibration", JointsCalibrationHandle(twin))
        object.__setattr__(self, "_controllable_names_cache", None)
        object.__setattr__(self, "_joint_hub", CallbackHub(label="joints"))
        self._start_listening()

    @property
    def calibration(self) -> JointsCalibrationHandle:
        return self._calibration

    def on_update(self, callback: Any) -> StateSubscription:
        """Register *callback* to run on every inbound joint update.

        *callback* receives a ``{joint_name: position}`` snapshot dict.
        """
        self._start_listening()
        return self._joint_hub.subscribe(callback)

    def list(self) -> List[str]:
        return self._names()

    def _names(self) -> List[str]:
        """Cached controllable joint names (universal schema can be a REST hit).

        Only non-empty results are cached, so a not-yet-loaded schema at handle
        creation recomputes on the next call instead of sticking at ``[]``.
        """
        cached = self._controllable_names_cache
        if cached:
            return cached
        names = controllable_joint_names(self._twin)
        if names:
            object.__setattr__(self, "_controllable_names_cache", names)
        return names

    def _topic_prefix(self) -> str:
        config = getattr(getattr(self._twin, "client", None), "config", None)
        return getattr(config, "topic_prefix", None) or ""

    def _active_runtime_mode(self) -> str:
        return active_runtime_mode(self._twin.client)

    def _zero_joint_entry(self) -> Dict[str, float]:
        return {"position": 0.0, "velocity": 0.0, "acceleration": 0.0, "effort": 0.0}

    def _ensure_curr_joints(self, runtime_mode: str | None = None) -> Dict[str, Dict[str, float]]:
        mode = runtime_mode or self._active_runtime_mode()
        if mode not in self._curr_joints_by_mode:
            self._curr_joints_by_mode[mode] = {
                name: self._zero_joint_entry() for name in self.list()
            }
        return self._curr_joints_by_mode[mode]

    def _merge_list_joints_into(self, curr: Dict[str, Dict[str, float]]) -> None:
        """Ensure every schema joint from :meth:`list` exists in *curr* (missing → 0)."""
        for name in self.list():
            if name not in curr:
                curr[name] = self._zero_joint_entry()

    def _on_joint_payload(self, payload: dict[str, Any]) -> None:
        """MQTT callback — runs on every ``/update`` message while subscribed.

        Only joint names returned by :meth:`list` are written into the cache;
        all other names are silently dropped. When the schema is empty (not yet
        loaded) every name is accepted so the listener never freezes on startup.
        """
        mode = runtime_mode_from_mqtt_source_type(
            payload.get("source_type"),
            client=self._twin.client,
        )
        batch = parse_joint_mqtt_payload(payload)
        if not batch.has_measured:
            return

        schema = set(self._names())

        def _apply(values: dict[str, float]) -> dict[str, float]:
            if not schema:
                return values
            return {k: v for k, v in values.items() if k in schema}

        # Each measured channel fills only its own field; a channel the payload does
        # not carry leaves the cached value untouched.
        channels = {
            "position": _apply(batch.positions),
            "velocity": _apply(batch.velocities),
            "acceleration": _apply(batch.accelerations),
            "effort": _apply(batch.efforts),
        }
        if not any(channels.values()):
            return

        with self._joint_lock:
            curr = self._ensure_curr_joints(mode)
            for kind, values in channels.items():
                for name, val in values.items():
                    if name not in curr:
                        curr[name] = self._zero_joint_entry()
                    curr[name][kind] = val
            self._merge_list_joints_into(curr)
            self._received_mqtt_by_mode[mode].set()
            snapshot = {name: vals.get("position", 0.0) for name, vals in curr.items()}
        self._joint_hub.notify(lambda s=snapshot: dict(s))

    def _joint_update_topic(self) -> str:
        """MQTT topic for joint state — always ``cyberwave/joint/{uuid}/update``."""
        return (
            f"{self._topic_prefix()}"
            f"{JOINT_UPDATE_TOPIC_SLUG.format(twin_uuid=self._twin.uuid)}"
        )

    def _start_listening(self) -> None:
        """Subscribe once to ``/joint/.../update``; callback keeps ``_curr_joints`` updated."""
        if self._joint_listeners_attached:
            return
        try:
            mqtt_client_for(self._twin)
        except TwinStateUnavailableError:
            return
        topic = self._joint_update_topic()
        attach_topic_listener(
            self._twin,
            topic=topic,
            on_payload=self._on_joint_payload,
            attached_topics=self._joint_attached_topics,
        )
        self._joint_listeners_attached = True

    def _await_initial_joint_state(self, *, timeout: float) -> None:
        """Wait for the first joint MQTT update for the active runtime mode.

        On timeout, seeds zeros from :meth:`list` for that mode only.
        """
        mode = self._active_runtime_mode()
        if self._received_mqtt_by_mode[mode].is_set():
            return
        with self._joint_lock:
            if mode in self._curr_joints_by_mode:
                return
        if not self._received_mqtt_by_mode[mode].wait(timeout=timeout):
            with self._joint_lock:
                self._ensure_curr_joints(mode)
                self._received_mqtt_by_mode[mode].set()

    def get(
        self,
        *,
        what_joints: Optional[Sequence[str]] = None,
        what_data: Sequence[str] = ("position",),
        timeout: float = FIRST_READ_TIMEOUT_S,
        after_update_callback: Optional[Any] = None,
    ) -> "JointStateView":
        """Return a **live** :class:`JointStateView` of joint state.

        Return a **live** :class:`JointStateView` (a real ``dict`` subclass) that
        refreshes in-place on every inbound MQTT update, so the same object
        always reflects the latest state without calling ``get()`` again.
        ``json.dumps(view)``, ``view.copy()``, and ``isinstance(view, dict)`` all
        work. Call :meth:`~JointStateView.stop` to cancel the live subscription
        and freeze the dict at its last-known values.

        *what_data* selects which fields each joint exposes: ``position``
        (default), ``velocity``, ``acceleration`` and ``effort``. Each kind is read
        from its own wire channel (``positions`` / ``velocities`` /
        ``accelerations`` / ``efforts``). A kind the source never reports reads as
        0.0; that 0.0 is a placeholder, not a reading. Many drivers do not publish
        ``accelerations``, so a 0.0 acceleration does not mean the joint is still.
        A single kind yields ``{joint_name: value}``; multiple kinds yield
        ``{kind: {joint_name: value}}``.

        If no MQTT joint update arrives within *timeout* (default 3s) before the
        first read, the view falls back to every controllable joint from
        :meth:`list` with zero values instead of raising. Only joints returned by
        :meth:`list` are ever present in the view. Pass ``what_joints`` to
        restrict further. Reads use
        :attr:`~cyberwave.config.CyberwaveConfig.runtime_mode` (``live`` vs
        ``simulation``); inbound MQTT is bucketed by ``source_type``.

        Pass *after_update_callback* to also run a function on every inbound update
        (it receives a ``{joint_name: position}`` snapshot dict); it is cancelled
        together with the live subscription when :meth:`~JointStateView.stop` is
        called. See :meth:`on_update` for a standalone, separately-cancellable
        subscription.

        Prefer :meth:`~cyberwave.twin.mixins.JointsCapableMixin.get_joints` /
        :meth:`~cyberwave.twin.mixins.JointsCapableMixin.set_joints` on the twin for
        the same behavior via stable shortcuts.
        """
        kinds = _normalize_what_data(what_data)
        self._start_listening()
        self._await_initial_joint_state(timeout=timeout)
        view = JointStateView(self, what_joints=what_joints, kinds=kinds)
        if after_update_callback is not None:
            view._attach(self.on_update(after_update_callback))
        return view

    def set(
        self,
        values: Mapping[str, float] | float | str | None = None,
        position: Optional[float] = None,
        *,
        joint: Optional[str] = None,
        joint_name: Optional[str] = None,
        what_joints: Optional[Sequence[str]] = None,
        what_data: str = "position",
        degrees: bool = False,
        mode: str = "absolute",
        source_type: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        """Publish joint command(s) on the catalog joint-update topic.

        *what_data* is one of ``position``, ``velocity``, ``acceleration`` or
        ``effort``, published on the ``positions`` / ``velocities`` /
        ``accelerations`` / ``efforts`` channel respectively (rad or m, rad/s or
        m/s, rad/s² or m/s², N·m or N). A driver that does not implement a channel
        ignores it. Twin shortcuts :meth:`~cyberwave.twin.mixins.JointsCapableMixin.set_joints`
        / :meth:`~cyberwave.twin.mixins.JointsCapableMixin.set_pose` delegate here.
        ``joint_name`` is accepted as a backwards-compatible alias for ``joint``.

        Wheels (``capabilities["wheel_joints"]``) take no target angle on any
        runtime, live included: the twin's schema drives them by speed. A
        ``position`` command that sets only wheels raises ``ValueError``, and one
        that mixes wheels with other joints drops the wheels with a warning.
        """
        if joint is not None and joint_name is not None and joint != joint_name:
            raise ValueError(
                f"Received conflicting joint names: joint={joint!r}, joint_name={joint_name!r}"
            )
        if joint_name is not None:
            warnings.warn(
                "joints.set(..., joint_name=...) is deprecated; use joint=... instead.",
                FutureWarning,
                stacklevel=2,
            )
        if joint is None:
            joint = joint_name

        if values is None:
            if joint is None or position is None:
                raise TypeError(
                    "joints.set() requires either values mapping, "
                    "joints.set(joint_name, value), or "
                    "joints.set(joint_name='...', position=value)"
                )
            values = float(position)
            position = None

        if isinstance(values, str):
            if position is None:
                raise TypeError(
                    "joints.set(joint_name, value) requires a numeric second argument"
                )
            joint = values
            values = float(position)

        kind = str(what_data).strip().lower()
        if kind not in _JOINT_DATA_KINDS:
            raise ValueError(
                f"Unknown what_data {what_data!r}. Use: {sorted(_MQTT_SET_KEY)}"
            )

        if isinstance(values, (int, float)):
            if joint is None:
                raise ValueError("joint name required when values is a scalar")
            payload_values = {joint: float(values)}
        elif isinstance(values, Mapping):
            payload_values = dict(values)
        else:
            raise TypeError(
                "joints.set() expects a mapping {joint_name: value}, "
                f"or joints.set(joint_name, value); got {type(values).__name__}"
            )

        if what_joints is not None:
            allowed = set(_resolve_joint_names(self._names(), what_joints=what_joints))
            payload_values = {k: v for k, v in payload_values.items() if k in allowed}

        if degrees and kind == "position":
            payload_values = {
                name: math.radians(val) for name, val in payload_values.items()
            }

        if source_type is None:
            source_type = _default_control_source_type(self._twin.client)
        resolved_source = _normalize_locomotion_source_type(source_type) or source_type

        controllable = set(self.list())
        unknown = set(payload_values) - controllable
        if (
            resolved_source not in EDGE_STATE_SOURCE_TYPES
            and controllable
            and unknown
        ):
            raise ValueError(
                f"Unknown joint name(s): {sorted(unknown)}. "
                f"Controllable: {sorted(controllable)}"
            )

        # A driver reporting measured wheel angles (edge sources) is not a target.
        if kind == "position" and resolved_source not in EDGE_STATE_SOURCE_TYPES:
            wheels = wheel_joint_names(self._twin)
            posed_wheels = sorted(set(payload_values) & wheels)
            if posed_wheels and len(posed_wheels) == len(payload_values):
                raise ValueError(
                    f"Joint(s) {posed_wheels} are wheels: they take a speed, not a "
                    f"target angle. {_base_drive_advice(self._twin, source_type)}"
                )
            if posed_wheels:
                warnings.warn(
                    f"Ignoring target angles for wheel joint(s) {posed_wheels}. "
                    f"{_base_drive_advice(self._twin, source_type)}",
                    UserWarning,
                    stacklevel=_caller_stacklevel(),
                )
                payload_values = {
                    name: val for name, val in payload_values.items() if name not in wheels
                }

        mqtt_key = _MQTT_SET_KEY[kind]
        data: Dict[str, Any] = {"mode": mode, mqtt_key: payload_values, "timestamp": timestamp}

        resolved = self._twin._resolve_topic_and_payload(
            command="joint_update",
            data=data,
            channel="joint_update",
            source_type=source_type,
        )
        self._twin._publish_resolved(resolved)

        with self._joint_lock:
            curr = self._ensure_curr_joints(self._active_runtime_mode())
            for name, val in payload_values.items():
                if name not in curr:
                    curr[name] = self._zero_joint_entry()
                curr[name][kind] = val

        self._start_listening()

    def set_joints(
        self,
        positions: Mapping[str, float] | float,
        *,
        joint: Optional[str] = None,
        mode: str = "absolute",
        degrees: bool = False,
        source_type: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        warnings.warn(
            "joints.set_joints() is deprecated; use joints.set(..., what_data='position')",
            DeprecationWarning,
            stacklevel=2,
        )
        self.set(
            positions,
            joint=joint,
            what_data="position",
            mode=mode,
            degrees=degrees,
            source_type=source_type,
            timestamp=timestamp,
        )

    def get_all(self) -> Dict[str, float]:
        warnings.warn(
            "joints.get_all() is deprecated; use joints.get()",
            DeprecationWarning,
            stacklevel=2,
        )
        return dict(self.get())

    def _resolve_joint_key(self, key: str | int) -> str:
        """Map integer index (from :meth:`list` order) or name to a joint name."""
        if isinstance(key, int):
            names = self.list()
            if not names:
                raise IndexError("no controllable joints on this twin")
            index = key + len(names) if key < 0 else key
            if index < 0 or index >= len(names):
                raise IndexError(
                    f"joint index {key} out of range for {len(names)} joint(s)"
                )
            return names[index]
        return str(key)

    def __getitem__(self, key: str | int) -> float:
        name = self._resolve_joint_key(key)
        return self.get(what_joints=[name], what_data=["position"])[name]

    def __setitem__(self, key: str | int, value: float) -> None:
        self.set(value, joint=self._resolve_joint_key(key))

    def __getattr__(self, name: str) -> float:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        if name in _JOINTS_HANDLE_RESERVED_ATTRS:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        if name not in self.list():
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        return self.get(what_joints=[name], what_data=["position"])[name]

    def __setattr__(self, name: str, value: Any) -> None:
        if name in (
            "_twin",
            "_curr_joints_by_mode",
            "_joint_attached_topics",
            "_joint_listeners_attached",
            "_received_mqtt_by_mode",
            "_joint_lock",
            "_calibration",
            "_controllable_names_cache",
            "_joint_hub",
        ):
            super().__setattr__(name, value)
        else:
            self.set(value, joint=name)
