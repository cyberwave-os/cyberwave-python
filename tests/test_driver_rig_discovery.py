"""Rig discovery from docking, read once at driver startup (environment sync stage 1)."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from cyberwave.driver.cloud.connection import CloudConnectionMixin
from cyberwave.driver.rig import RigDiscoveryStatus, RigTopology, discover_rig

ARM = {"has_joints": True}
CAMERA = {"sensors": [{"id": "rgb", "type": "camera"}]}


def _twin(
    uuid: str,
    parent: str | None = None,
    children: tuple[str, ...] = (),
    capabilities: dict[str, Any] | None = None,
) -> SimpleNamespace:
    data = {
        "uuid": uuid,
        "attach_to_twin_uuid": parent,
        "child_twin_uuids": list(children),
        "capabilities": capabilities or {},
    }
    return SimpleNamespace(uuid=uuid, _data=data, capabilities=data["capabilities"])


def _bimanual() -> dict[str, SimpleNamespace]:
    """Tab 3 of the design: left arm is the root, right arm docked under it."""
    twins = [
        _twin("left", None, ("right", "cam-l"), ARM),
        _twin("cam-l", "left", (), CAMERA),
        _twin("right", "left", ("cam-r", "overhead"), ARM),
        _twin("cam-r", "right", (), CAMERA),
        _twin("overhead", "right", (), CAMERA),
    ]
    return {t.uuid: t for t in twins}


class _Fetcher:
    def __init__(self, twins: dict[str, SimpleNamespace]) -> None:
        self.twins = twins
        self.calls: list[str] = []

    def __call__(self, uuid: str) -> SimpleNamespace:
        self.calls.append(uuid)
        return self.twins[uuid]


def test_nested_tree_resolves_root_local_masters_and_members() -> None:
    twins = _bimanual()

    rig = discover_rig(twins["cam-r"], _Fetcher(twins))

    assert rig.in_rig
    assert rig.root_uuid == rig.master_uuid == "left"
    assert not rig.is_master
    assert set(rig.members) == {"cam-l", "right", "cam-r", "overhead"}
    assert set(rig.local_masters) == {"left", "right"}
    assert rig.local_master == "right"
    assert rig.local_master_for("cam-l") == "left"
    assert rig.local_master_for("overhead") == "right"
    assert rig.local_master_for("right") == "right"
    assert rig.complete


def test_every_twin_agrees_on_the_rig() -> None:
    twins = _bimanual()

    rigs = [discover_rig(t, _Fetcher(twins)) for t in twins.values()]

    assert {r.master_uuid for r in rigs} == {"left"}
    assert {frozenset(r.nodes) for r in rigs} == {frozenset(twins)}
    assert [r.twin_uuid for r in rigs if r.is_master] == ["left"]


def test_each_twin_is_fetched_at_most_once() -> None:
    twins = _bimanual()
    fetch = _Fetcher(twins)

    discover_rig(twins["overhead"], fetch)

    assert sorted(fetch.calls) == sorted(set(fetch.calls))
    assert "overhead" not in fetch.calls  # the driver's own twin is not refetched


def test_twin_docked_nowhere_is_not_in_a_rig() -> None:
    lone = _twin("lone", capabilities=ARM)

    rig = discover_rig(lone, _Fetcher({}))

    assert not rig.in_rig
    assert rig.master_uuid is None
    assert not rig.is_master
    assert rig.members == ()
    # Read and found alone: that is membership a reader can rely on.
    assert rig.complete


def test_parent_with_a_stale_child_list_still_includes_the_twin() -> None:
    twins = {
        "arm": _twin("arm", None, (), ARM),
        "cam": _twin("cam", "arm", (), CAMERA),
    }

    rig = discover_rig(twins["cam"], _Fetcher(twins))

    assert rig.master_uuid == "arm"
    assert rig.members == ("cam",)
    assert rig.local_master == "arm"


def test_a_cycle_stops_the_walk(caplog: pytest.LogCaptureFixture) -> None:
    twins = {
        "a": _twin("a", "b", ("b",), ARM),
        "b": _twin("b", "a", ("a",), ARM),
    }

    with caplog.at_level(logging.WARNING):
        rig = discover_rig(twins["a"], _Fetcher(twins))

    assert rig.root_uuid == "a"
    assert set(rig.nodes) == {"a", "b"}
    assert "cycle" in caplog.text
    assert rig.status is RigDiscoveryStatus.INCOMPLETE
    assert not rig.complete


def test_both_twins_on_a_cycle_pick_the_same_root() -> None:
    twins = {
        "b": _twin("b", "a", ("a",), ARM),
        "a": _twin("a", "b", ("b",), ARM),
    }

    rigs = [discover_rig(t, _Fetcher(twins)) for t in twins.values()]

    assert {r.root_uuid for r in rigs} == {"a"}
    assert [r.twin_uuid for r in rigs if r.is_master] == ["a"]


def test_depth_is_bounded() -> None:
    twins = {f"t{i}": _twin(f"t{i}", f"t{i + 1}") for i in range(10)}
    twins["t10"] = _twin("t10")

    rig = discover_rig(twins["t0"], _Fetcher(twins), max_depth=3)

    assert rig.root_uuid == "t3"
    assert rig.status is RigDiscoveryStatus.INCOMPLETE


def test_no_robot_above_a_camera_has_no_local_master() -> None:
    twins = {
        "base": _twin("base", None, ("cam",), {}),
        "cam": _twin("cam", "base", (), CAMERA),
    }

    rig = discover_rig(twins["cam"], _Fetcher(twins))

    assert rig.master_uuid == "base"
    assert rig.local_master is None


def test_non_string_links_are_ignored() -> None:
    from unittest.mock import MagicMock

    twin = MagicMock()
    twin.uuid = "mocked"

    rig = discover_rig(twin, _Fetcher({}))

    assert not rig.in_rig


# --- the driver hook ---------------------------------------------------------


class _Host(CloudConnectionMixin):
    def __init__(self, twin: Any, fetch: Any) -> None:
        self._twin = twin
        self._cw = SimpleNamespace(twins=SimpleNamespace(get=fetch))


def test_driver_reads_the_rig_once() -> None:
    twins = _bimanual()
    fetch = _Fetcher(twins)
    host = _Host(twins["cam-l"], fetch)

    asyncio.run(host._discover_rig_async())
    first_calls = list(fetch.calls)
    asyncio.run(host._discover_rig_async())

    assert host.rig is not None
    assert host.rig.master_uuid == "left"
    assert fetch.calls == first_calls
    assert host._rig_clock_exchange is not None
    assert host._rig_clock_exchange.payload_fields() == {}
    # Skipped, so nothing is measured, and nothing claims a zero offset.
    assert host._rig_clock_exchange.offset_ns is None


def test_a_failed_lookup_runs_standalone() -> None:
    def fail(uuid: str) -> Any:
        raise RuntimeError("backend down")

    host = _Host(_twin("cam", "arm", (), CAMERA), fail)

    asyncio.run(host._discover_rig_async())

    assert host.rig == RigTopology.standalone("cam", status=RigDiscoveryStatus.FAILED)
    # Looks standalone, but it was not read: not membership to rely on.
    assert not host.rig.complete


def test_a_robot_that_runs_standalone_is_its_own_local_master() -> None:
    def fail(uuid: str) -> Any:
        raise RuntimeError("backend down")

    host = _Host(_twin("arm", "base", (), ARM), fail)

    asyncio.run(host._discover_rig_async())

    assert host.rig is not None
    assert not host.rig.in_rig
    assert host.rig.local_master == "arm"


def test_discovery_can_be_turned_off() -> None:
    twins = _bimanual()
    fetch = _Fetcher(twins)
    host = _Host(twins["cam-l"], fetch)
    host.RIG_DISCOVERY = False

    asyncio.run(host._discover_rig_async())

    assert fetch.calls == []
    assert host.rig is not None and not host.rig.in_rig
    assert host.rig.status is RigDiscoveryStatus.DISABLED
