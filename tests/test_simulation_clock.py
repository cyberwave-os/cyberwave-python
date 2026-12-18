"""Tests for ``sim.clock`` (cyberwave.managers.simulation_clock), API mocked."""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

from cyberwave.exceptions import CyberwaveError, CyberwaveValidationError
from cyberwave.managers.simulation_clock import (
    SimulationClock,
    SimulationClockUnavailableError,
)
from cyberwave.managers.simulations import Simulation, SimulationManager

EPOCH = 1_800_000_000.0  # Unix seconds the fake wall clock starts at


class FakeWallClock:
    """A wall clock that only moves when something sleeps on it."""

    def __init__(self, now: float = EPOCH) -> None:
        self.now = now
        self.slept: List[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.slept.append(seconds)
        self.now += seconds


class FakeSimulator:
    """Steps at a real-time factor and reports every 5 s, like the platform shows it."""

    def __init__(
        self,
        wall: FakeWallClock,
        *,
        factor: float,
        started_at: float,
        report_every: float = 5.0,
    ) -> None:
        self.wall = wall
        self.started_at = started_at
        self.report_every = report_every
        # (wall time, simulation time, factor from then on)
        self._segments: List[Tuple[float, float, float]] = [(started_at, 0.0, factor)]

    def change_factor(self, at: float, factor: float) -> None:
        self._segments.append((at, self.sim_time(at), factor))

    def _segment(self, wall_time: float) -> Tuple[float, float, float]:
        return [segment for segment in self._segments if segment[0] <= wall_time][-1]

    def sim_time(self, wall_time: Optional[float] = None) -> float:
        wall_time = self.wall.now if wall_time is None else wall_time
        start, sim_start, factor = self._segment(wall_time)
        return sim_start + (wall_time - start) * factor

    def entry(self) -> Dict[str, Any]:
        """The run's listing entry: the last report and its age."""
        now = self.wall.now
        reports = math.floor((now - self.started_at) / self.report_every)
        reported_at = self.started_at + reports * self.report_every
        return _entry(
            sim_time_s=self.sim_time(reported_at),
            real_time_factor=self._segment(reported_at)[2],
            pace_age_s=now - reported_at,
        )


def _entry(status: str = "running", **pace: Any) -> Dict[str, Any]:
    return {"simulation_id": "sim-1", "status": status, "backend": "mujoco", **pace}


def _stopping_run(
    wall: FakeWallClock, *, started_at: float, end: float
) -> Callable[[], List[Dict[str, Any]]]:
    """A run that steps at real time to ``end`` and stays there, while the
    platform keeps stamping every 5 s report as new, at the last pace."""

    def entries() -> List[Dict[str, Any]]:
        reported_at = started_at + math.floor((wall.now - started_at) / 5.0) * 5.0
        return [
            _entry(
                sim_time_s=min(end, reported_at - started_at),
                real_time_factor=1.0,
                pace_age_s=wall.now - reported_at,
            )
        ]

    return entries


def _listing_api(entries: Callable[[], List[Dict[str, Any]]]) -> MagicMock:
    """A fake DefaultApi whose simulations listing is ``entries()`` when it is read."""
    api = MagicMock()
    api.api_client.param_serialize.return_value = ()
    api.api_client.response_deserialize.side_effect = (
        lambda *args, **kwargs: SimpleNamespace(data={"active_simulations": entries()})
    )
    return api


def _listing_reads(api: MagicMock) -> int:
    return api.api_client.response_deserialize.call_count


def _sim(
    api: MagicMock, *, status: str = "running", simulation_id: str = "sim-1"
) -> Simulation:
    return Simulation(
        "env-1",
        simulation_id,
        status,
        True,
        "mujoco",
        {},
        _manager=SimulationManager(api),
    )


def _clock(api: MagicMock, wall: FakeWallClock, **settings: Any) -> SimulationClock:
    return SimulationClock(
        _sim(api), wall_clock=wall.time, wall_sleep=wall.sleep, **settings
    )


# ---------------------------------------------------------------------------
# Reading the time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_now_extrapolates_from_the_last_report_at_its_factor(factor: float) -> None:
    wall = FakeWallClock()
    api = _listing_api(
        lambda: [_entry(sim_time_s=100.0, real_time_factor=factor, pace_age_s=3.0)]
    )
    clock = _clock(api, wall)

    # The report is 3 s old when it is read.
    assert clock.now() == pytest.approx(100.0 + 3.0 * factor, abs=1e-9)
    wall.now += 6.0  # 9 s old: still within the 10 s maximum age
    assert clock.now() == pytest.approx(100.0 + 9.0 * factor, abs=1e-9)
    assert clock.real_time_factor == factor
    assert clock.anchor_age_s == pytest.approx(9.0, abs=1e-9)
    assert _listing_reads(api) == 1


def test_anchor_pairs_the_report_with_this_hosts_wall_time() -> None:
    wall = FakeWallClock()

    def entries() -> List[Dict[str, Any]]:
        wall.now += 0.25  # the request takes 0.25 s
        return [
            _entry(
                sim_time_s=42.0,
                real_time_factor=0.8,
                target_real_time_factor=1.0,
                pace_age_s=1.5,
            )
        ]

    anchor = _clock(_listing_api(entries), wall).anchor

    assert anchor.sim_time_s == 42.0
    # Received at EPOCH + 0.25, when the report was 1.5 s old.
    assert anchor.wall_time_s == pytest.approx(EPOCH + 0.25 - 1.5, abs=1e-9)
    assert anchor.real_time_factor == 0.8
    assert anchor.target_real_time_factor == 1.0
    # The round trip plus half of the 0.1 s the report's age is rounded to.
    assert anchor.uncertainty_s == pytest.approx(0.25 + 0.05, abs=1e-9)


def test_reads_the_run_again_once_the_anchor_is_older_than_the_maximum_age() -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=1.0, started_at=EPOCH - 1.0)
    api = _listing_api(lambda: [simulator.entry()])
    clock = _clock(api, wall)

    assert clock.now() == pytest.approx(1.0, abs=1e-9)  # report from EPOCH - 1
    wall.now += 9.0  # anchor 10 s old: not older than the maximum
    assert clock.now() == pytest.approx(10.0, abs=1e-9)
    assert _listing_reads(api) == 1

    wall.now += 0.5  # 10.5 s old: read again, now anchored on the report from EPOCH + 9
    assert clock.now() == pytest.approx(simulator.sim_time(), abs=1e-9)
    assert _listing_reads(api) == 2
    assert clock.anchor_age_s == pytest.approx(0.5, abs=1e-9)


def test_reads_the_run_at_most_once_every_two_seconds() -> None:
    wall = FakeWallClock()
    # The platform's latest report is already 12 s old, older than the maximum age.
    api = _listing_api(
        lambda: [_entry(sim_time_s=50.0, real_time_factor=1.0, pace_age_s=12.0)]
    )
    clock = _clock(api, wall)

    for _ in range(3):
        clock.now()
    wall.now += 1.9
    clock.now()
    assert _listing_reads(api) == 1

    wall.now += 0.1
    clock.now()
    assert _listing_reads(api) == 2


def test_concurrent_readers_share_one_request() -> None:
    wall = FakeWallClock()

    def slow_entries() -> List[Dict[str, Any]]:
        time.sleep(0.05)  # long enough for the other threads to queue behind it
        return [_entry(sim_time_s=10.0, real_time_factor=1.0, pace_age_s=0.0)]

    api = _listing_api(slow_entries)
    clock = _clock(api, wall)
    barrier = threading.Barrier(8)
    readings: List[float] = []

    def read() -> None:
        barrier.wait()
        readings.append(clock.now())

    threads = [threading.Thread(target=read) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)

    assert readings == [10.0] * 8
    assert _listing_reads(api) == 1


def test_a_reader_is_not_held_by_another_threads_request() -> None:
    wall = FakeWallClock()
    in_flight = threading.Event()
    release = threading.Event()
    reports = iter([10.0, 20.5])

    def entries() -> List[Dict[str, Any]]:
        sim_time = next(reports)
        if sim_time == 20.5:
            in_flight.set()
            release.wait(timeout=5.0)
        return [_entry(sim_time_s=sim_time, real_time_factor=1.0, pace_age_s=0.0)]

    api = _listing_api(entries)
    clock = _clock(api, wall)
    assert clock.now() == pytest.approx(10.0, abs=1e-9)

    wall.now += 10.5  # older than the maximum age: the next read goes to the run
    reader = threading.Thread(target=clock.now)
    reader.start()
    assert in_flight.wait(timeout=5.0)
    # Fails the test instead of hanging it if the read below waits.
    threading.Timer(2.0, release.set).start()

    # Answered from the anchor in force while the other thread's request is out.
    assert clock.now() == pytest.approx(20.5, abs=1e-9)
    assert not release.is_set()

    release.set()
    reader.join(timeout=5.0)
    assert clock.now() == pytest.approx(20.5, abs=1e-9)
    assert _listing_reads(api) == 2


def test_sim_clock_is_one_clock_per_handle() -> None:
    api = _listing_api(
        lambda: [_entry(sim_time_s=5.0, real_time_factor=1.0, pace_age_s=0.0)]
    )
    sim = _sim(api)
    other = _sim(api, simulation_id="sim-2")

    assert isinstance(sim.clock, SimulationClock)
    assert sim.clock is sim.clock
    assert other.clock is not sim.clock


# ---------------------------------------------------------------------------
# Wall time <-> simulation time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_to_wall_and_from_wall_round_trip(factor: float) -> None:
    wall = FakeWallClock()
    api = _listing_api(
        lambda: [_entry(sim_time_s=100.0, real_time_factor=factor, pace_age_s=2.0)]
    )
    clock = _clock(api, wall)
    anchor = clock.anchor

    assert clock.to_wall(100.0) == pytest.approx(anchor.wall_time_s, abs=1e-6)
    assert clock.to_wall(110.0) == pytest.approx(
        anchor.wall_time_s + 10.0 / factor, abs=1e-6
    )
    assert clock.from_wall(wall.now) == pytest.approx(clock.now(), abs=1e-6)
    for sim_time in (0.0, 99.5, 100.0, 250.0):
        assert clock.from_wall(clock.to_wall(sim_time)) == pytest.approx(
            sim_time, abs=1e-6
        )
    for unix_seconds in (EPOCH - 60.0, EPOCH, EPOCH + 3600.0):
        assert clock.to_wall(clock.from_wall(unix_seconds)) == pytest.approx(
            unix_seconds, abs=1e-6
        )


def test_to_wall_raises_while_the_run_does_not_advance() -> None:
    api = _listing_api(
        lambda: [_entry(sim_time_s=7.0, real_time_factor=0.0, pace_age_s=1.0)]
    )
    clock = _clock(api, FakeWallClock())

    assert clock.now() == 7.0
    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        clock.to_wall(8.0)
    assert excinfo.value.reason == "not_advancing"


# ---------------------------------------------------------------------------
# No guessing
# ---------------------------------------------------------------------------


def test_raises_without_a_current_report() -> None:
    wall = FakeWallClock()
    api = _listing_api(lambda: [_entry()])  # running, but no pace fields
    clock = _clock(api, wall)

    for _ in range(3):
        with pytest.raises(SimulationClockUnavailableError) as excinfo:
            clock.now()
    error = excinfo.value
    assert isinstance(error, CyberwaveError)
    assert error.reason == "no_report"
    assert error.simulation_id == "sim-1"
    assert "no current progress report" in str(error)
    assert _listing_reads(api) == 1  # not one request per call

    wall.now += 2.0
    with pytest.raises(SimulationClockUnavailableError):
        clock.now()
    assert _listing_reads(api) == 2


def test_raises_for_a_report_without_simulation_time() -> None:
    api = _listing_api(lambda: [_entry(real_time_factor=1.0, pace_age_s=1.0)])
    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        _clock(api, FakeWallClock()).now()
    assert excinfo.value.reason == "no_report"
    assert "not its simulation time" in str(excinfo.value)


@pytest.mark.parametrize("status", ["completed", "failed", "stopped"])
def test_raises_for_a_run_that_has_ended(status: str) -> None:
    # The listing keeps an ended run briefly, without pace fields.
    api = _listing_api(lambda: [_entry(status=status)])
    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        _clock(api, FakeWallClock()).now()
    assert excinfo.value.reason == "ended"
    assert f"status: {status}" in str(excinfo.value)


def test_a_stopped_handle_raises_without_a_request() -> None:
    api = _listing_api(
        lambda: [_entry(sim_time_s=1.0, real_time_factor=1.0, pace_age_s=0.0)]
    )
    sim = _sim(api, status="stopped")

    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        sim.clock.now()
    assert excinfo.value.reason == "ended"
    assert _listing_reads(api) == 0


def test_raises_while_the_run_is_loading() -> None:
    api = _listing_api(lambda: [_entry(status="loading")])
    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        _clock(api, FakeWallClock()).now()
    assert excinfo.value.reason == "not_running"
    assert "wait_until_active" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Sleeping in simulation time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("factor", "wall_seconds"), [(0.5, 20.0), (2.0, 5.0)])
def test_sleep_waits_sim_seconds_scaled_by_the_factor(
    factor: float, wall_seconds: float
) -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=factor, started_at=EPOCH - 103.0)
    api = _listing_api(lambda: [simulator.entry()])
    clock = _clock(api, wall)
    before = simulator.sim_time()

    reached = clock.sleep(10)

    assert sum(wall.slept) == pytest.approx(wall_seconds, abs=1e-9)
    assert reached == pytest.approx(before + 10.0, abs=1e-9)
    assert simulator.sim_time() == pytest.approx(before + 10.0, abs=1e-9)
    assert max(wall.slept) <= 10.0  # re-synced at least every maximum age


def test_sleep_follows_a_change_of_pace() -> None:
    wall = FakeWallClock(EPOCH + 1.0)
    simulator = FakeSimulator(wall, factor=0.5, started_at=EPOCH - 100.0)
    simulator.change_factor(at=EPOCH + 3.0, factor=2.0)
    clock = _clock(_listing_api(lambda: [simulator.entry()]), wall)
    before = simulator.sim_time()

    reached = clock.sleep(30)

    # 60 s at the first factor; the reports show it speed up after 2 s.
    assert wall.slept == pytest.approx([10.0, 6.5])
    assert reached == pytest.approx(before + 30.0, abs=1e-9)
    assert simulator.sim_time() == pytest.approx(before + 30.0, abs=1e-9)


@pytest.mark.parametrize(("boot", "factor"), [(10.0, 1.0), (25.0, 1.0), (20.0, 0.5)])
def test_sleep_before_the_first_report_counts_from_the_time_at_the_call(
    boot: float, factor: float
) -> None:
    """A run that is still starting up when sleep() is called: its first
    report is not extrapolated back as if it had stepped all along."""
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=factor, started_at=EPOCH + boot)

    def entries() -> List[Dict[str, Any]]:
        # Running, but no report until the simulator steps.
        return [_entry() if wall.now < simulator.started_at else simulator.entry()]

    clock = _clock(_listing_api(entries), wall)

    reached = clock.sleep(10)

    # At 0 when called: 10 s of simulation time have passed since.
    assert simulator.sim_time() == pytest.approx(10.0, abs=1e-9)
    assert reached == pytest.approx(10.0, abs=1e-9)


def test_a_wait_far_past_a_stall_ends_after_the_report_timeout() -> None:
    """A routine re-read finds the pace at 0 long before the target: the wait
    gives the run ``report_timeout_s`` to move again, then raises
    ``not_advancing`` instead of waiting for the platform to drop the report."""
    wall = FakeWallClock()
    entries = _stopping_run(wall, started_at=EPOCH - 55.0, end=60.0)
    clock = _clock(_listing_api(entries), wall, report_timeout_s=30.0)

    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        clock.wait_until(120.0)
    assert excinfo.value.reason == "not_advancing"
    assert "short of 120" in excinfo.value.message
    # The run stops at 60 s (5 s in), a re-read 40 s in sees it still there, and
    # the wait gives it the 30 s of report_timeout_s from then.
    assert wall.now == pytest.approx(EPOCH + 70.0, abs=1e-9)


def test_a_run_that_stops_advancing_neither_runs_on_nor_ends_a_wait() -> None:
    """The platform stamps each report of a finished run as new, its simulation
    time unchanged: the clock takes the pace as 0, and a wait past the end
    raises instead of returning a time the run never reached."""
    wall = FakeWallClock()
    entries = _stopping_run(wall, started_at=EPOCH - 55.0, end=60.0)
    clock = _clock(_listing_api(entries), wall)

    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        clock.wait_until(65.0)
    assert excinfo.value.reason == "not_advancing"
    assert wall.now == pytest.approx(EPOCH + 15.0, abs=1e-9)

    assert clock.now() == pytest.approx(60.0, abs=1e-9)
    wall.now += 33.0  # the last report, still at 60 s, is 3 s old
    assert clock.now() == pytest.approx(60.0, abs=1e-9)
    assert clock.real_time_factor == 0.0


def test_a_wait_confirms_the_run_has_not_ended_before_it_returns() -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=1.0, started_at=EPOCH - 58.0)

    def entries() -> List[Dict[str, Any]]:
        # Completed at 60 s of simulation time, 2 s from now.
        if wall.now >= EPOCH + 2.0:
            return [_entry(status="completed")]
        return [simulator.entry()]

    clock = _clock(_listing_api(entries), wall)

    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        clock.wait_until(62.0)
    assert excinfo.value.reason == "ended"


def test_a_failed_read_is_retried_and_does_not_end_the_wait() -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=1.0, started_at=EPOCH - 100.0)
    failures = [ConnectionError("502 Bad Gateway")] * 2

    def entries() -> List[Dict[str, Any]]:
        if wall.now >= EPOCH + 20.0 and failures:
            raise failures.pop()
        return [simulator.entry()]

    clock = _clock(_listing_api(entries), wall)
    before = simulator.sim_time()

    reached = clock.sleep(30)

    assert not failures
    assert reached == pytest.approx(before + 30.0, abs=1e-9)
    assert simulator.sim_time() == pytest.approx(before + 30.0, abs=1e-9)


def test_a_wait_gives_up_after_report_timeout_s_of_failed_reads() -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=1.0, started_at=EPOCH - 100.0)

    def entries() -> List[Dict[str, Any]]:
        if wall.now >= EPOCH + 20.0:
            raise ConnectionError("502 Bad Gateway")
        return [simulator.entry()]

    clock = _clock(_listing_api(entries), wall, report_timeout_s=6.0)

    with pytest.raises(CyberwaveError) as excinfo:
        clock.sleep(60)
    assert not isinstance(excinfo.value, SimulationClockUnavailableError)
    # Failing from EPOCH + 20 on, retried every 2 s for 6 s.
    assert wall.now == pytest.approx(EPOCH + 26.0, abs=1e-9)


def test_now_holds_when_a_newer_report_shows_the_run_slowed() -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=2.0, started_at=EPOCH - 100.0)
    simulator.change_factor(at=EPOCH + 1.0, factor=0.5)
    clock = _clock(_listing_api(lambda: [simulator.entry()]), wall)

    readings = []
    for _ in range(12):
        readings.append(clock.now())
        wall.now += 5.5

    # Estimated 211 at factor 2; the next report shows the run at 207 by then.
    assert readings[1:3] == pytest.approx([211.0, 211.0], abs=1e-9)
    assert readings == sorted(readings)
    assert readings[-1] == pytest.approx(simulator.sim_time(EPOCH + 60.5), abs=1.0)


def test_now_starts_over_after_a_reset() -> None:
    wall = FakeWallClock()
    reset_at = EPOCH + 12.0

    def entries() -> List[Dict[str, Any]]:
        # 100 s in at EPOCH; reset to 0 at EPOCH + 12.
        sim_time = (
            100.0 + wall.now - EPOCH if wall.now < reset_at else wall.now - reset_at
        )
        return [_entry(sim_time_s=sim_time, real_time_factor=1.0, pace_age_s=0.0)]

    clock = _clock(_listing_api(entries), wall)

    assert clock.now() == pytest.approx(100.0, abs=1e-9)
    wall.now += 11.0
    assert clock.now() == pytest.approx(111.0, abs=1e-9)
    wall.now += 11.0
    assert clock.now() == pytest.approx(10.0, abs=1e-9)


def test_wait_until_returns_at_once_when_the_run_is_past_it() -> None:
    wall = FakeWallClock()
    clock = _clock(
        _listing_api(
            lambda: [_entry(sim_time_s=50.0, real_time_factor=1.0, pace_age_s=1.0)]
        ),
        wall,
    )

    assert clock.wait_until(30.0) == pytest.approx(51.0, abs=1e-9)
    assert clock.sleep(0) == pytest.approx(51.0, abs=1e-9)
    assert wall.slept == []


def test_wait_until_waits_for_the_first_report() -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=1.0, started_at=EPOCH)

    def entries() -> List[Dict[str, Any]]:
        # Running, but the first report only comes in after 5 s.
        return [_entry() if wall.now < EPOCH + 5.0 else simulator.entry()]

    clock = _clock(_listing_api(entries), wall)

    assert clock.wait_until(20.0) == pytest.approx(20.0, abs=1e-9)
    assert simulator.sim_time() == pytest.approx(20.0, abs=1e-9)
    assert wall.slept[:3] == [2.0, 2.0, 2.0]  # polled for the report


def test_wait_until_raises_when_no_report_arrives_in_time() -> None:
    wall = FakeWallClock()
    clock = _clock(_listing_api(lambda: [_entry()]), wall, report_timeout_s=6.0)

    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        clock.wait_until(60.0)
    assert excinfo.value.reason == "no_report"
    assert "Waited 6 s" in str(excinfo.value)
    assert sum(wall.slept) == pytest.approx(6.0, abs=1e-9)


def test_wait_until_raises_when_the_run_ends_first() -> None:
    wall = FakeWallClock()
    simulator = FakeSimulator(wall, factor=1.0, started_at=EPOCH)

    def entries() -> List[Dict[str, Any]]:
        return [
            (
                _entry(status="completed")
                if wall.now >= EPOCH + 30.0
                else simulator.entry()
            )
        ]

    clock = _clock(_listing_api(entries), wall)

    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        clock.wait_until(100.0)
    assert excinfo.value.reason == "ended"


def test_wait_until_raises_at_once_while_the_run_is_loading() -> None:
    wall = FakeWallClock()
    clock = _clock(_listing_api(lambda: [_entry(status="loading")]), wall)

    with pytest.raises(SimulationClockUnavailableError) as excinfo:
        clock.wait_until(10.0)
    assert excinfo.value.reason == "not_running"
    assert wall.slept == []


# ---------------------------------------------------------------------------
# Arguments and exports
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf, True, "10"])
def test_sleep_rejects_a_bad_duration(value: Any) -> None:
    api = _listing_api(
        lambda: [_entry(sim_time_s=1.0, real_time_factor=1.0, pace_age_s=0.0)]
    )
    with pytest.raises(CyberwaveValidationError):
        _clock(api, FakeWallClock()).sleep(value)
    assert _listing_reads(api) == 0


@pytest.mark.parametrize(
    "settings",
    [
        {"max_anchor_age_s": 0.0},
        {"max_anchor_age_s": math.nan},
        {"report_timeout_s": -1.0},
    ],
)
def test_rejects_bad_settings(settings: Dict[str, Any]) -> None:
    with pytest.raises(CyberwaveValidationError):
        _clock(_listing_api(list), FakeWallClock(), **settings)


def test_error_is_exported_from_the_package() -> None:
    import cyberwave

    assert "SimulationClockUnavailableError" in cyberwave.__all__
    assert cyberwave.SimulationClockUnavailableError is SimulationClockUnavailableError
