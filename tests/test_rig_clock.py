"""The rig clock across computers: the master's stream and the lower-envelope estimate."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from cyberwave.driver import rig_clock
from cyberwave.driver.rig import (
    RigClockExchange,
    RigDiscoveryStatus,
    RigNode,
    RigTopology,
)
from cyberwave.driver.rig_clock import (
    RIG_CLOCK_VALIDITY_NS,
    RIG_CLOCK_WINDOW_NS,
    RIG_OBSERVATION_FLOOR_NS,
    RigClockEstimator,
    RigClockSample,
    active_rig_clock,
    set_active_rig_clock,
)
from cyberwave.utils import source_time
from cyberwave.utils.source_time import enrich_joint_update

MASTER = "00000000-0000-0000-0000-00000000000a"
FOLLOWER = "00000000-0000-0000-0000-00000000000b"
MASTER_CLOCK = "boottime:aaaa"
LOCAL_CLOCK = "boottime:bbbb"
S = 1_000_000_000
MS = 1_000_000

#: The follower's clock reads this much more than the master's.
TRUE_OFFSET = 7 * S


@pytest.fixture(autouse=True)
def _no_active_clock():
    set_active_rig_clock(None)
    yield
    set_active_rig_clock(None)


def _sample(
    master_mono: int, *, clock: str = MASTER_CLOCK, epoch: int = 100 * S
) -> RigClockSample:
    return RigClockSample(MASTER, clock, master_mono, master_mono + epoch)


def _feed(estimator: RigClockEstimator, sends: list[tuple[int, int]]) -> None:
    """``(master send time, one-way delay)`` pairs, received on the follower's clock."""
    for sent, delay in sends:
        estimator.add(_sample(sent), sent + delay + TRUE_OFFSET)


def test_the_offset_is_the_lower_envelope_of_the_samples() -> None:
    estimator = RigClockEstimator(LOCAL_CLOCK)
    _feed(
        estimator,
        [(1 * S, 5 * MS), (1 * S + 10 * MS, 300_000), (1 * S + 20 * MS, 9 * MS)],
    )

    declaration = estimator.declaration(now_ns=1 * S + 20 * MS + 9 * MS + TRUE_OFFSET)

    assert declaration is not None
    # High by exactly the shortest delay seen, never low.
    assert declaration["offset_ns"] == TRUE_OFFSET + 300_000
    assert declaration["method"] == "rig_observation"
    assert declaration["clock_id"] == LOCAL_CLOCK
    assert declaration["reference_clock_id"] == MASTER_CLOCK
    assert declaration["master_twin_uuid"] == MASTER
    assert declaration["reference_epoch_offset_ns"] == 100 * S
    assert declaration["uncertainty_ns"] >= RIG_OBSERVATION_FLOOR_NS
    assert (
        declaration["valid_until_ns"]
        == declaration["observed_at_ns"] + RIG_CLOCK_VALIDITY_NS
    )


def test_a_local_stamp_maps_onto_the_recording_timeline() -> None:
    estimator = RigClockEstimator(LOCAL_CLOCK)
    _feed(estimator, [(1 * S, 0)])
    d = estimator.declaration(now_ns=1 * S + TRUE_OFFSET)
    assert d is not None

    # Something both computers saw at master time 1 s.
    local_stamp = 1 * S + TRUE_OFFSET
    epoch = local_stamp - d["offset_ns"] + d["reference_epoch_offset_ns"]

    assert epoch == 1 * S + 100 * S


def test_old_minima_leave_the_window() -> None:
    estimator = RigClockEstimator(LOCAL_CLOCK)
    _feed(estimator, [(0, 100_000)])
    later = RIG_CLOCK_WINDOW_NS + 1 * S
    _feed(estimator, [(later, 2 * MS)])

    declaration = estimator.declaration(now_ns=later + 2 * MS + TRUE_OFFSET)

    assert declaration is not None
    assert declaration["offset_ns"] == TRUE_OFFSET + 2 * MS


def test_the_link_expires_five_seconds_after_the_last_sample() -> None:
    estimator = RigClockEstimator(LOCAL_CLOCK)
    _feed(estimator, [(1 * S, MS)])
    received = 1 * S + MS + TRUE_OFFSET

    assert estimator.declaration(now_ns=received + RIG_CLOCK_VALIDITY_NS) is not None
    assert estimator.declaration(now_ns=received + RIG_CLOCK_VALIDITY_NS + 1) is None


def test_nothing_is_declared_on_the_masters_clock() -> None:
    estimator = RigClockEstimator(MASTER_CLOCK)
    _feed(estimator, [(1 * S, 0)])

    assert estimator.declaration(now_ns=1 * S + TRUE_OFFSET) is None


def test_a_rebooted_master_starts_the_estimate_over() -> None:
    estimator = RigClockEstimator(LOCAL_CLOCK)
    _feed(estimator, [(1 * S, 0)])
    # New boot: a new clock_id, and its clock restarted near zero.
    estimator.add(_sample(2 * S, clock="boottime:cccc"), 50 * S)

    declaration = estimator.declaration(now_ns=50 * S)

    assert declaration is not None
    assert declaration["reference_clock_id"] == "boottime:cccc"
    assert declaration["offset_ns"] == 48 * S


@pytest.mark.parametrize(
    "wire",
    [
        b"not json",
        {
            "v": 2,
            "master_twin_uuid": MASTER,
            "clock_id": "c",
            "monotonic_ns": 1,
            "wall_ns": 2,
        },
        {
            "v": 1,
            "master_twin_uuid": MASTER,
            "clock_id": "",
            "monotonic_ns": 1,
            "wall_ns": 2,
        },
        {
            "v": 1,
            "master_twin_uuid": MASTER,
            "clock_id": "c",
            "monotonic_ns": 1.5,
            "wall_ns": 2,
        },
    ],
)
def test_malformed_samples_are_ignored(wire: Any) -> None:
    assert RigClockSample.from_wire(wire) is None


def test_a_sample_survives_the_wire() -> None:
    sample = RigClockSample(MASTER, MASTER_CLOCK, 5, 9, 3)

    assert RigClockSample.from_wire(json.dumps(sample.to_wire()).encode()) == sample


# --- joint updates -----------------------------------------------------------


def test_joint_updates_declare_a_valid_rig_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(source_time, "local_clock_id", lambda: LOCAL_CLOCK)
    estimator = RigClockEstimator(LOCAL_CLOCK, clock=lambda: 1 * S + TRUE_OFFSET)
    _feed(estimator, [(1 * S, 0)])
    set_active_rig_clock(estimator)

    out = enrich_joint_update(MASTER, {"positions": {"_1": 0.5}}, source_timestamp_ns=3)

    assert out["rig_clock"]["offset_ns"] == TRUE_OFFSET
    assert out["clock_id"] == LOCAL_CLOCK


def test_an_expired_link_is_left_out_of_joint_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(source_time, "local_clock_id", lambda: LOCAL_CLOCK)
    now = {"t": 1 * S + TRUE_OFFSET}
    estimator = RigClockEstimator(LOCAL_CLOCK, clock=lambda: now["t"])
    _feed(estimator, [(1 * S, 0)])
    set_active_rig_clock(estimator)
    now["t"] += RIG_CLOCK_VALIDITY_NS + 1

    out = enrich_joint_update(MASTER, {"positions": {"_1": 0.5}}, source_timestamp_ns=3)

    assert "rig_clock" not in out
    assert "source_timestamp_ns" in out


def test_a_stamp_from_another_clock_gets_no_rig_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(source_time, "local_clock_id", lambda: LOCAL_CLOCK)
    estimator = RigClockEstimator(LOCAL_CLOCK, clock=lambda: 1 * S + TRUE_OFFSET)
    _feed(estimator, [(1 * S, 0)])
    set_active_rig_clock(estimator)

    out = enrich_joint_update(
        MASTER, {"positions": {"_1": 0.5}}, source_timestamp_ns=3, clock_id="ptp:x"
    )

    assert "rig_clock" not in out
    assert active_rig_clock("ptp:x") is None


# --- the exchange ----------------------------------------------------------------


class _Bus:
    """One Zenoh key space shared by every twin's bus, as on a LAN."""

    def __init__(self, network: dict[str, list[Any]], twin: str) -> None:
        self.network = network
        self.twin = twin
        self.published: list[bytes] = []

    def publish_raw(self, channel: str, payload: bytes) -> None:
        self.published.append(payload)
        for callback in self.network.get(f"{self.twin}/{channel}", []):
            callback(SimpleNamespace(payload=payload))

    def subscribe(self, channel: str, callback: Any, *, raw: bool, policy: str) -> Any:
        assert raw and policy == "fifo"
        self.network.setdefault(f"{self.twin}/{channel}", []).append(callback)
        return SimpleNamespace(close=lambda: None)


def _rig(twin: str) -> RigTopology:
    return RigTopology(
        twin_uuid=twin,
        root_uuid=MASTER,
        nodes={
            MASTER: RigNode(MASTER, None, (FOLLOWER,), True),
            FOLLOWER: RigNode(FOLLOWER, MASTER, (), True),
        },
    )


def test_the_master_publishes_and_a_follower_declares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network: dict[str, list[Any]] = {}
    buses: dict[str, _Bus] = {}

    def bus_for(twin: str) -> _Bus:
        return buses.setdefault(twin, _Bus(network, twin))

    telemetry: list[dict[str, Any]] = []
    follower = RigClockExchange(
        _rig(FOLLOWER),
        LOCAL_CLOCK,
        data_bus_for=bus_for,
        publish_telemetry=telemetry.append,
    )
    master = RigClockExchange(_rig(MASTER), MASTER_CLOCK, data_bus_for=bus_for)
    monkeypatch.setattr(rig_clock.RigClockPublisher, "start", lambda self: None)
    follower.start()
    master.start()

    master._publisher.publish_once()

    assert master.role == "master" and follower.role == "follower"
    assert master.declaration() is None
    declaration = follower.declaration()
    assert declaration is not None
    assert declaration["reference_clock_id"] == MASTER_CLOCK
    payload = follower.payload_fields()["rig_clock"]
    # The uncertainty grows with drift between the two reads, so on a slow runner
    # the later read can be a nanosecond larger; everything else is identical.
    assert payload["uncertainty_ns"] >= declaration["uncertainty_ns"]
    assert {**payload, "uncertainty_ns": 0} == {**declaration, "uncertainty_ns": 0}
    assert active_rig_clock(LOCAL_CLOCK) is not None

    follower.stop()
    master.stop()
    assert active_rig_clock(LOCAL_CLOCK) is None


@pytest.mark.parametrize(
    ("rig", "clock", "bus"),
    [
        (RigTopology.standalone(FOLLOWER), LOCAL_CLOCK, True),
        (
            RigTopology(
                twin_uuid=FOLLOWER,
                root_uuid=MASTER,
                nodes=_rig(FOLLOWER).nodes,
                status=RigDiscoveryStatus.INCOMPLETE,
            ),
            LOCAL_CLOCK,
            True,
        ),
        (_rig(FOLLOWER), None, True),
        (_rig(FOLLOWER), LOCAL_CLOCK, False),
    ],
    ids=["standalone", "incomplete-discovery", "unnamed-clock", "no-data-bus"],
)
def test_the_exchange_stays_off_without_what_it_needs(
    rig: RigTopology, clock: str | None, bus: bool
) -> None:
    exchange = RigClockExchange(
        rig, clock, data_bus_for=(lambda twin: _Bus({}, twin)) if bus else None
    )

    exchange.start()

    assert exchange.role == "off"
    assert exchange.offset_ns is None
    assert exchange.payload_fields() == {}


def test_a_follower_refreshes_its_declaration_on_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    network: dict[str, list[Any]] = {}
    buses: dict[str, _Bus] = {}
    refreshed = threading.Event()
    telemetry: list[dict[str, Any]] = []

    def publish(declaration: dict[str, Any]) -> None:
        telemetry.append(declaration)
        refreshed.set()

    monkeypatch.setattr(RigClockExchange, "TELEMETRY_INTERVAL_S", 0.01)
    follower = RigClockExchange(
        _rig(FOLLOWER),
        LOCAL_CLOCK,
        data_bus_for=lambda twin: buses.setdefault(twin, _Bus(network, twin)),
        publish_telemetry=publish,
    )
    follower.start()
    publisher = rig_clock.RigClockPublisher(
        lambda payload: buses[MASTER].publish_raw("rig_clock", payload),
        MASTER,
        MASTER_CLOCK,
    )
    publisher.publish_once()

    assert refreshed.wait(2.0)
    follower.stop()
    assert telemetry[0]["clock_id"] == LOCAL_CLOCK


def test_the_driver_publishes_rig_clock_telemetry_on_the_twin_topic() -> None:
    from cyberwave.driver.cloud.connection import CloudConnectionMixin

    published: list[tuple[str, dict[str, Any]]] = []
    host = CloudConnectionMixin()
    host._twin = SimpleNamespace(uuid=FOLLOWER)
    host._cw = SimpleNamespace(
        mqtt=SimpleNamespace(
            topic_prefix="local/",
            publish=lambda topic, payload: published.append((topic, payload)),
        )
    )

    host._publish_rig_clock_telemetry({"offset_ns": 1})

    [(topic, payload)] = published
    assert topic == f"local/cyberwave/twin/{FOLLOWER}/telemetry"
    assert payload["type"] == "rig_clock"
    assert payload["rig_clock"] == {"offset_ns": 1}
