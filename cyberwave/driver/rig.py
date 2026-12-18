"""Rig discovery from docking, read once at driver startup.

A rig is a dock tree: twins joined by ``attach_to_twin_uuid`` (up) and
``child_twin_uuids`` (down). Docking is the only declaration.

- **Master:** the root of the tree. It must run a driver, because in a rig spread
  over several computers its process publishes the clock the others measure
  against. Walking up from any twin reaches the same root, so every member
  agrees on the master without talking to the others. That holds for any valid
  dock tree; a tree deeper than :data:`MAX_RIG_DEPTH` is cut off and may not.
- **Members:** every twin docked under another one, at any depth. A twin docked
  nowhere is not in a rig and keeps today's behaviour.
- **Local masters:** each robot is the local master for the twins docked under
  it. On one computer they share its ``clock_id``, so nothing is measured.

Docking is read once, when the driver connects. An edit takes effect after
``cyberwave edge restart``; nothing changes mid-run.

Discovery can fail (the backend is unreachable) or stop early (a cycle, a tree
deeper than :data:`MAX_RIG_DEPTH`). :attr:`RigTopology.status` says which, and only
a :attr:`~RigTopology.complete` topology is membership a reader may rely on.

Across computers, :class:`RigClockExchange` measures each computer's clock
against the master's (:mod:`.rig_clock`). Processes on one computer share a
``clock_id``, so their stamps compare directly and nothing is measured.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import UUID

logger = logging.getLogger(__name__)

# A dock tree deeper than this is a data error (or a cycle the visited set
# missed through inconsistent links); discovery stops rather than loop.
MAX_RIG_DEPTH = 32

_ROBOT_CAPABILITIES = ("has_joints", "can_locomote", "can_actuate")


class RigDiscoveryStatus(str, Enum):
    """How far rig discovery got."""

    #: The whole dock tree was read.
    COMPLETE = "complete"
    #: Read, but cut short by a cycle or by :data:`MAX_RIG_DEPTH`.
    INCOMPLETE = "incomplete"
    #: A lookup failed; the twin runs standalone.
    FAILED = "failed"
    #: Turned off, or no client to read with; the twin runs standalone.
    DISABLED = "disabled"


@dataclass(frozen=True)
class RigNode:
    """One twin in a dock tree, as read at startup."""

    uuid: str
    parent_uuid: str | None
    child_uuids: tuple[str, ...]
    is_robot: bool


@dataclass(frozen=True)
class RigTopology:
    """The dock tree a driver's twin belongs to, read once at startup."""

    twin_uuid: str
    root_uuid: str
    nodes: Mapping[str, RigNode] = field(default_factory=dict)
    status: RigDiscoveryStatus = RigDiscoveryStatus.COMPLETE

    @property
    def complete(self) -> bool:
        """True when the whole dock tree was read: membership can be relied on.

        A standalone topology from a failed or disabled discovery is not
        complete, even though it looks like a twin docked nowhere.
        """
        return self.status is RigDiscoveryStatus.COMPLETE

    @property
    def in_rig(self) -> bool:
        """True when the twin is docked to anything, up or down."""
        return len(self.nodes) > 1

    @property
    def master_uuid(self) -> str | None:
        """The rig master (the root), or ``None`` when not in a rig."""
        return self.root_uuid if self.in_rig else None

    @property
    def is_master(self) -> bool:
        return self.in_rig and self.twin_uuid == self.root_uuid

    @property
    def members(self) -> tuple[str, ...]:
        """Every twin docked under another one, at any depth, in discovery order."""
        return tuple(uuid for uuid in self.nodes if uuid != self.root_uuid)

    @property
    def local_masters(self) -> tuple[str, ...]:
        """Robots of the rig: each is the local master for the twins under it."""
        return tuple(uuid for uuid, node in self.nodes.items() if node.is_robot)

    def local_master_for(self, uuid: str) -> str | None:
        """The nearest robot at or above *uuid*, or ``None`` when there is none."""
        seen: set[str] = set()
        current: str | None = uuid
        while current is not None and current not in seen:
            seen.add(current)
            node = self.nodes.get(current)
            if node is None:
                return None
            if node.is_robot:
                return current
            current = node.parent_uuid
        return None

    @property
    def local_master(self) -> str | None:
        """This twin's local master."""
        return self.local_master_for(self.twin_uuid)

    @classmethod
    def standalone(
        cls,
        twin_uuid: str,
        *,
        is_robot: bool = False,
        status: RigDiscoveryStatus = RigDiscoveryStatus.COMPLETE,
    ) -> RigTopology:
        """A twin docked nowhere, or one whose dock tree could not be read."""
        node = RigNode(twin_uuid, None, (), is_robot)
        return cls(
            twin_uuid=twin_uuid,
            root_uuid=twin_uuid,
            nodes={twin_uuid: node},
            status=status,
        )

    @classmethod
    def standalone_from_twin(
        cls, twin: Any, *, status: RigDiscoveryStatus
    ) -> RigTopology:
        """Standalone after a failed or disabled discovery, keeping is_robot."""
        node = rig_node_from_twin(twin)
        return cls.standalone(node.uuid, is_robot=node.is_robot, status=status)


def _data_field(twin: Any, name: str) -> Any:
    data = getattr(twin, "_data", twin)
    if isinstance(data, Mapping):
        return data.get(name)
    return getattr(data, name, None)


def _is_uuid_value(value: Any) -> bool:
    return isinstance(value, (str, UUID)) and bool(str(value))


def rig_node_from_twin(twin: Any) -> RigNode:
    """Read a :class:`RigNode` from an SDK twin (or its raw data)."""
    uuid = str(getattr(twin, "uuid", None) or _data_field(twin, "uuid"))
    parent = _data_field(twin, "attach_to_twin_uuid")
    children = _data_field(twin, "child_twin_uuids")
    if not isinstance(children, (list, tuple)):
        children = ()
    capabilities = getattr(twin, "capabilities", None)
    if not isinstance(capabilities, Mapping):
        capabilities = _data_field(twin, "capabilities")
    if not isinstance(capabilities, Mapping):
        capabilities = {}
    return RigNode(
        uuid=uuid,
        parent_uuid=str(parent) if _is_uuid_value(parent) else None,
        child_uuids=tuple(str(child) for child in children if _is_uuid_value(child)),
        is_robot=any(bool(capabilities.get(key)) for key in _ROBOT_CAPABILITIES),
    )


def discover_rig(
    twin: Any,
    fetch_twin: Callable[[str], Any],
    *,
    max_depth: int = MAX_RIG_DEPTH,
) -> RigTopology:
    """Walk ``attach_to_twin_uuid`` up to the root, then ``child_twin_uuids`` down.

    Args:
        twin: The driver's own twin (an SDK twin or its raw data).
        fetch_twin: Fetches another twin by UUID, e.g. ``client.twins.get``.
        max_depth: Stop walking past this many levels, up or down.

    Raises:
        Whatever ``fetch_twin`` raises. The driver logs it and runs standalone.
    """
    start = rig_node_from_twin(twin)
    nodes: dict[str, RigNode] = {start.uuid: start}

    def node(uuid: str) -> RigNode:
        if uuid not in nodes:
            nodes[uuid] = rig_node_from_twin(fetch_twin(uuid))
        return nodes[uuid]

    status = RigDiscoveryStatus.COMPLETE
    root = start
    chain = [start.uuid]
    for _ in range(max_depth):
        parent_uuid = root.parent_uuid
        if parent_uuid is None:
            break
        if parent_uuid in chain:
            # The API refuses circular docking, so this is corrupt data. Every
            # twin on the loop picks its smallest UUID, so they still agree.
            cycle = chain[chain.index(parent_uuid) :]
            root = nodes[min(cycle)]
            status = RigDiscoveryStatus.INCOMPLETE
            logger.warning(
                "Dock tree of twin %s has a cycle through %s; treating %s as the root",
                start.uuid,
                ", ".join(cycle),
                root.uuid,
            )
            break
        root = node(parent_uuid)
        chain.append(root.uuid)
    else:
        status = RigDiscoveryStatus.INCOMPLETE
        logger.warning(
            "Dock tree of twin %s is deeper than %d; treating %s as the root",
            start.uuid,
            max_depth,
            root.uuid,
        )

    # Down from the root, breadth first. The walk keeps only nodes reached from
    # the root, so the topology is the same whichever twin discovered it.
    tree: dict[str, RigNode] = {root.uuid: root}
    frontier = [root]
    for _ in range(max_depth):
        if not frontier:
            break
        next_frontier: list[RigNode] = []
        for parent in frontier:
            for child_uuid in parent.child_uuids:
                if child_uuid in tree:
                    continue
                child = node(child_uuid)
                tree[child_uuid] = child
                next_frontier.append(child)
        frontier = next_frontier
    if frontier:
        status = RigDiscoveryStatus.INCOMPLETE
        logger.warning(
            "Dock tree under %s is deeper than %d; the rest is left out",
            root.uuid,
            max_depth,
        )

    # The twin's own chain up is part of the rig even when a parent's
    # child_twin_uuids is stale and does not list it.
    current: RigNode | None = start
    while current is not None and current.uuid not in tree:
        tree[current.uuid] = current
        current = nodes.get(current.parent_uuid) if current.parent_uuid else None

    return RigTopology(
        twin_uuid=start.uuid, root_uuid=root.uuid, nodes=tree, status=status
    )


class RigClockExchange:
    """This computer's clock measured against the rig master's (:mod:`.rig_clock`).

    - On the master: publish its clock on Zenoh at 100 Hz.
    - Elsewhere in the rig: subscribe, estimate this clock's offset to the
      master's, declare it as ``rig_clock`` in this process's joint updates, and
      refresh it once a second on the twin's telemetry topic (``type:
      "rig_clock"``) so a camera's frames can be mapped too.

    Nothing runs outside a rig, when discovery did not read the whole dock tree,
    or without a data bus. A process on the master's clock declares nothing:
    :attr:`offset_ns` stays ``None``, never a claimed zero.
    """

    #: How often a follower refreshes its declaration on telemetry.
    TELEMETRY_INTERVAL_S = 1.0

    def __init__(
        self,
        rig: RigTopology,
        clock_id: str | None,
        *,
        data_bus_for: Callable[[str], Any] | None = None,
        publish_telemetry: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.rig = rig
        self.clock_id = clock_id
        self._data_bus_for = data_bus_for
        self._publish_telemetry = publish_telemetry
        self._publisher: Any = None
        self._estimator: Any = None
        self._subscription: Any = None
        self._stop = threading.Event()
        self._telemetry_thread: threading.Thread | None = None

    @property
    def role(self) -> str:
        """``master``, ``follower`` or ``off``."""
        if self._publisher is not None:
            return "master"
        if self._estimator is not None:
            return "follower"
        return "off"

    def start(self) -> None:
        from .rig_clock import (
            RIG_CLOCK_CHANNEL,
            RigClockEstimator,
            RigClockPublisher,
            RigClockSample,
            set_active_rig_clock,
        )
        from ..utils.time_reference import monotonic_ns

        rig = self.rig
        if not rig.in_rig:
            return
        reason = None
        if not rig.complete:
            reason = f"rig discovery is {rig.status.value}"
        elif self.clock_id is None:
            reason = "this clock can't be named"
        elif self._data_bus_for is None:
            reason = "no data bus"
        if reason is not None:
            logger.info(
                "Rig clock exchange off (twin=%s, master=%s): %s; only streams on "
                "one clock_id can be aligned",
                rig.twin_uuid,
                rig.master_uuid,
                reason,
            )
            return
        master = rig.root_uuid
        try:
            bus = self._data_bus_for(master)
        except Exception as exc:
            logger.warning(
                "Rig clock exchange off (twin=%s): no data bus for the master's "
                "clock stream: %s",
                rig.twin_uuid,
                exc,
            )
            return
        if rig.is_master:
            self._publisher = RigClockPublisher(
                lambda payload: bus.publish_raw(RIG_CLOCK_CHANNEL, payload),
                master,
                self.clock_id,
            )
            self._publisher.start()
            logger.info(
                "Rig clock: publishing the master clock (twin=%s, clock_id=%s)",
                master,
                self.clock_id,
            )
            return
        estimator = RigClockEstimator(self.clock_id)

        def on_sample(sample: Any) -> None:
            received = monotonic_ns()
            parsed = RigClockSample.from_wire(getattr(sample, "payload", sample))
            if parsed is not None and parsed.master_twin_uuid == master:
                estimator.add(parsed, received)

        # Every sample counts: the lower envelope needs them all, not the latest.
        self._subscription = bus.subscribe(
            RIG_CLOCK_CHANNEL, on_sample, raw=True, policy="fifo"
        )
        self._estimator = estimator
        set_active_rig_clock(estimator)
        if self._publish_telemetry is not None:
            self._telemetry_thread = threading.Thread(
                target=self._refresh_telemetry,
                name="cyberwave-rig-clock-telemetry",
                daemon=True,
            )
            self._telemetry_thread.start()
        logger.info(
            "Rig clock: following the master's clock (twin=%s, master=%s, clock_id=%s)",
            rig.twin_uuid,
            master,
            self.clock_id,
        )

    def _refresh_telemetry(self) -> None:
        while not self._stop.wait(self.TELEMETRY_INTERVAL_S):
            declaration = self.declaration()
            if declaration is None or self._publish_telemetry is None:
                continue
            try:
                self._publish_telemetry(declaration)
            except Exception:
                logger.debug("rig_clock telemetry not published", exc_info=True)

    def stop(self) -> None:
        from .rig_clock import set_active_rig_clock

        self._stop.set()
        if self._publisher is not None:
            self._publisher.stop()
        if self._estimator is not None:
            set_active_rig_clock(None)
        for closer in ("undeclare", "close"):
            close = getattr(self._subscription, closer, None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("rig clock subscription close", exc_info=True)
                break
        if self._telemetry_thread is not None:
            self._telemetry_thread.join(timeout=2.0)
            self._telemetry_thread = None

    def declaration(self) -> dict[str, Any] | None:
        """This process's valid ``rig_clock``, or ``None``."""
        if self._estimator is None:
            return None
        return self._estimator.declaration()

    @property
    def offset_ns(self) -> int | None:
        """This clock minus the master's while the link is valid; else ``None``."""
        declaration = self.declaration()
        return None if declaration is None else declaration["offset_ns"]

    def payload_fields(self) -> dict[str, Any]:
        """Fields for this twin's joint payloads: ``rig_clock`` while valid."""
        declaration = self.declaration()
        return {} if declaration is None else {"rig_clock": declaration}
