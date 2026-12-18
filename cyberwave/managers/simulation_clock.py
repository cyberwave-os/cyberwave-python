"""A run's simulation time, as a clock: ``sim.clock``.

A MuJoCo or Isaac Sim run does not have to step at wall-clock speed: heavy
physics runs slower than real time and an unthrottled run faster, so
``time.sleep(10)`` is not ten seconds of simulation. About every 5 s the
simulator reports its simulation time and its measured pace (simulated seconds
per wall second, the *real-time factor*), and the simulations listing returns
the latest report with the run's entry.

:class:`SimulationClock` pairs the report's simulation time with the wall time
it held at, and extrapolates from that anchor at the measured rate until a newer
report replaces it. The anchor (:class:`SimulationClockAnchor`) correlates two
clocks: a simulation time, the wall time it held at, the rate between them, and
how precisely that wall time is known. A newer report whose simulation time did
not move while wall time went on shows the run stalled or finished: the clock
stops advancing there.

The clock is read-only: it observes the run's time and never changes it.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Tuple

from ..exceptions import CyberwaveError, CyberwaveValidationError

if TYPE_CHECKING:
    from .simulations import Simulation

# A report arrives about every 5 s, so reading the run more often finds nothing
# new. Bounds the requests one clock makes, however old its anchor is.
_MIN_RESYNC_INTERVAL_S = 2.0
# The listing rounds a report's age to 0.1 s.
_PACE_AGE_RESOLUTION_S = 0.1
# A wait ends once the estimate is this close below its target.
_TARGET_TOLERANCE_S = 1e-6
# A report whose simulation time is more than this below the one before shows
# the run was reset: the clock starts over from it instead of holding.
_RESET_S = 3.0


class SimulationClockUnavailableError(CyberwaveError):
    """The run's simulation time cannot be read now, and the clock will not guess it.

    ``reason`` says why:

    - ``"ended"``: the run has ended (``completed``, ``failed`` or ``stopped``).
    - ``"not_running"``: the run is not running yet, e.g. still ``loading``.
    - ``"no_report"``: the run is running but has no current progress report:
      it started moments ago, or its simulator stopped reporting.
    - ``"not_advancing"``: the measured real-time factor is 0, so no wall time
      maps to another simulation time; or a wait found the run stopped short
      of its target (its reports stopped advancing).

    Attributes:
        reason: One of the values above.
        simulation_id: The run the clock belongs to.
    """

    def __init__(self, message: str, *, reason: str, simulation_id: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.simulation_id = simulation_id


@dataclass(frozen=True)
class SimulationClockAnchor:
    """A simulation time, the wall time it held at, and the rate between them.

    Attributes:
        sim_time_s: The simulation time the simulator reported, in seconds.
        wall_time_s: When the run was at ``sim_time_s``, in Unix seconds on
            this host's clock.
        real_time_factor: The measured pace, in simulated seconds per wall
            second: 0.5 is half real time, 2 is twice real time.
        uncertainty_s: How far ``wall_time_s`` can be off, in seconds, as far
            as this host can tell: the round trip of the request that read the
            report plus the rounding of the report's age. The time the report
            took to travel from the simulator is not included.
        target_real_time_factor: The pace the run is held to, or ``None`` when
            it runs unthrottled or the simulator does not say.
    """

    sim_time_s: float
    wall_time_s: float
    real_time_factor: float
    uncertainty_s: float = 0.0
    target_real_time_factor: Optional[float] = None

    def _sim_time_at(self, wall_time_s: float) -> float:
        return (
            self.sim_time_s + (wall_time_s - self.wall_time_s) * self.real_time_factor
        )


class SimulationClock:
    """The simulation time of one run, estimated from its progress reports.

    Read it through the run's handle, ``sim.clock``, which keeps one clock per
    handle. Construct one only to change its settings or, in tests, to pass a
    fake wall clock::

        sim.clock.now()            # estimated simulation time, in seconds
        sim.clock.sleep(10)        # until 10 s of simulation time have passed
        sim.clock.wait_until(120)  # until the run reaches 120 s

    The clock anchors on the run's last progress report
    (:class:`SimulationClockAnchor`) and extrapolates from it at the measured
    real-time factor. Once the anchor is older than ``max_anchor_age_s`` it
    reads the run again, at most once every 2 s. A report whose simulation
    time did not move while wall time went on means the run stalled or
    finished: the clock takes its pace as 0 from that report. :meth:`now`
    never goes back: when a newer report shows the run went slower than
    estimated, it holds until the run catches up. Only a reset, a report whose
    simulation time went back by more than 3 s, moves it back. Without a
    current report, or once the run is not running, it raises
    :class:`SimulationClockUnavailableError` instead of guessing.

    Thread-safe: a lock guards the anchor, so threads that read together share
    one request. Neither the request nor waiting holds the lock: while one
    thread reads the run, the others extrapolate from the anchor in force,
    and wait for the read only when there is no anchor yet.

    Args:
        simulation: The run to follow.
        max_anchor_age_s: Read the run again once the anchor is older than this
            many wall seconds.
        report_timeout_s: How long :meth:`sleep` and :meth:`wait_until` wait for
            a progress report while the run has none (it started moments ago,
            or its simulator went quiet), and how long they retry reads of the
            run that keep failing (an API or network error), before they raise.
        wall_clock: Returns the wall time in Unix seconds (``time.time``).
        wall_sleep: Sleeps for a number of wall seconds (``time.sleep``).
    """

    def __init__(
        self,
        simulation: "Simulation",
        *,
        max_anchor_age_s: float = 10.0,
        report_timeout_s: float = 30.0,
        wall_clock: Callable[[], float] = time.time,
        wall_sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        max_age = _finite(max_anchor_age_s, "max_anchor_age_s")
        if max_age <= 0:
            raise CyberwaveValidationError(
                f"max_anchor_age_s must be greater than 0, got {max_anchor_age_s!r}."
            )
        report_timeout = _finite(report_timeout_s, "report_timeout_s")
        if report_timeout < 0:
            raise CyberwaveValidationError(
                f"report_timeout_s must not be negative, got {report_timeout_s!r}."
            )
        self._simulation = simulation
        self._max_anchor_age_s = max_age
        self._report_timeout_s = report_timeout
        self._wall_clock = wall_clock
        self._wall_sleep = wall_sleep
        self._lock = threading.Lock()
        self._anchor: Optional[SimulationClockAnchor] = None
        # The anchor of the last report read, to compare the next one with.
        self._last_report: Optional[SimulationClockAnchor] = None
        # The highest simulation time returned since the last reset.
        self._floor: Optional[float] = None
        # Wall time of the last successful read of the run.
        self._read_at: Optional[float] = None
        # Whether a thread is reading the run, and the signal that it is done.
        self._reading = False
        self._read_done = threading.Condition(self._lock)

    @property
    def anchor(self) -> SimulationClockAnchor:
        """The anchor in force; the run is read again first if it is too old."""
        return self._read()[0]

    @property
    def real_time_factor(self) -> float:
        """The run's measured pace, in simulated seconds per wall second."""
        return self._read()[0].real_time_factor

    @property
    def anchor_age_s(self) -> float:
        """Wall seconds since the run was at the anchor's simulation time."""
        anchor, wall = self._read()
        return wall - anchor.wall_time_s

    def now(self) -> float:
        """The run's current simulation time in seconds, estimated.

        The anchor's simulation time plus the wall time since then multiplied
        by the measured real-time factor. Never less than an earlier answer,
        unless the run was reset in between.
        """
        anchor, wall = self._read()
        return self._held(anchor._sim_time_at(wall))

    def from_wall(self, unix_seconds: float) -> float:
        """The simulation time the run is, was or will be at, at a wall time.

        ``unix_seconds`` is a Unix time; the answer is extrapolated from the
        anchor at the current real-time factor.
        """
        wall = _finite(unix_seconds, "unix_seconds")
        return self._read()[0]._sim_time_at(wall)

    def to_wall(self, sim_time_s: float) -> float:
        """The wall time at which the run is, was or will be at ``sim_time_s``.

        In Unix seconds, extrapolated from the anchor at the current real-time
        factor.

        Raises:
            SimulationClockUnavailableError: With ``reason="not_advancing"``
                while the real-time factor is 0.
        """
        target = _finite(sim_time_s, "sim_time_s")
        anchor = self._read()[0]
        if anchor.real_time_factor <= 0:
            raise self._unavailable(
                "not_advancing",
                f"Simulation {self._simulation.simulation_id} is not advancing "
                f"(real-time factor 0), so no wall time maps to simulation time "
                f"{target:g} s.",
            )
        return (
            anchor.wall_time_s + (target - anchor.sim_time_s) / anchor.real_time_factor
        )

    def sleep(self, sim_seconds: float) -> float:
        """Block until ``sim_seconds`` of simulation time have passed.

        Counted from the call; returns the simulation time reached. The wall
        time this takes is ``sim_seconds`` divided by the real-time factor:
        ``sleep(10)`` takes 20 s at 0.5 and 5 s at 2. It sleeps in wall-time
        chunks of at most ``max_anchor_age_s`` and reads the run again between
        them, so a change of pace is followed. Called before the run's first
        progress report, while it may still be starting up, it counts from
        the simulation time it was at then: the first report's time
        extrapolated back to the call, never below 0.

        Like :meth:`wait_until`, it confirms the run reached the target before
        it returns, and retries a read of the run that fails.
        """
        duration = _finite(sim_seconds, "sim_seconds")
        if duration < 0:
            raise CyberwaveValidationError(
                f"sim_seconds must not be negative, got {sim_seconds!r}."
            )
        started = self._wall_clock()
        return self._wait(lambda anchor: _sim_time_at_call(anchor, started) + duration)

    def wait_until(self, sim_time_s: float) -> float:
        """Block until the run's simulation time reaches ``sim_time_s``.

        Returns the simulation time reached, at once when the run is already
        past it. Like :meth:`sleep`, it reads the run again at least every
        ``max_anchor_age_s`` while it waits.

        Before it returns, a read of the run at most 2 s old confirms the run
        has not ended and has reached the target: a run that ended raises
        :class:`SimulationClockUnavailableError` with ``reason="ended"``, one
        whose reports stopped advancing short of the target
        ``reason="not_advancing"``. A run whose pace a routine read finds at
        0 gets ``report_timeout_s`` to move again before the wait raises
        ``reason="not_advancing"`` too. A read that fails (an API or network
        error) is retried until it has failed for ``report_timeout_s``.
        """
        target = _finite(sim_time_s, "sim_time_s")
        return self._wait(lambda anchor: target)

    def _wait(self, target_of: Callable[[SimulationClockAnchor], float]) -> float:
        """Sleep in wall-time chunks scaled by the pace until the target is reached.

        The target is fixed by the first anchor, so a later report that shows
        the run went slower or faster changes how long is left, not the goal.
        Once the estimate reaches it, a fresh read confirms it (see
        :meth:`wait_until`).
        """
        target: Optional[float] = None
        quiet_since: Optional[float] = None
        failing_since: Optional[float] = None
        stalled_since: Optional[float] = None
        confirming = False
        while True:
            try:
                anchor, wall = self._read(fresh=confirming)
            except SimulationClockUnavailableError as exc:
                failing_since = None
                if exc.reason != "no_report":
                    raise
                wall = self._wall_clock()
                if quiet_since is None:
                    quiet_since = wall
                left = self._report_timeout_s - (wall - quiet_since)
                if left <= 0:
                    if self._report_timeout_s > 0:
                        waited = f"Waited {self._report_timeout_s:g} s for one."
                        raise self._unavailable(
                            "no_report", f"{exc.message} {waited}"
                        ) from None
                    raise
                self._wall_sleep(min(_MIN_RESYNC_INTERVAL_S, left))
                continue
            except Exception:
                # The read failed (an API or network error): retry, so one
                # failed request does not end a long wait.
                wall = self._wall_clock()
                if failing_since is None:
                    failing_since = wall
                left = self._report_timeout_s - (wall - failing_since)
                if left <= 0:
                    raise
                self._wall_sleep(min(_MIN_RESYNC_INTERVAL_S, left))
                continue
            quiet_since = None
            failing_since = None
            if target is None:
                target = target_of(anchor)
            current = anchor._sim_time_at(wall)
            remaining = target - current
            rate = anchor.real_time_factor
            if remaining <= _TARGET_TOLERANCE_S:
                if confirming:
                    return self._held(current)
                # Reached by the estimate: confirm it with a fresh read.
                confirming = True
                continue
            # A pace of 0 seen on a routine re-read gives the run
            # ``report_timeout_s`` to move again; one seen when confirming ends
            # the wait at once.
            if rate > 0:
                stalled_since = None
            elif stalled_since is None:
                stalled_since = wall
            if stalled_since is not None and (
                confirming or wall - stalled_since >= self._report_timeout_s
            ):
                raise self._unavailable(
                    "not_advancing",
                    f"Simulation {self._simulation.simulation_id} stopped advancing "
                    f"at simulation time {current:g} s, short of {target:g} s.",
                )
            confirming = False
            wall_needed = remaining / rate if rate > 0 else math.inf
            # Never past the anchor's maximum age: the next pass reads the run again.
            self._wall_sleep(min(wall_needed, self._max_anchor_age_s))

    def _held(self, estimate: float) -> float:
        """``estimate``, or the highest simulation time returned before when that
        is higher: a newer report never moves the answers back (only a reset
        does, :meth:`_follow`)."""
        with self._lock:
            if self._floor is not None and estimate < self._floor:
                return self._floor
            self._floor = estimate
            return estimate

    def _read(self, *, fresh: bool = False) -> Tuple[SimulationClockAnchor, float]:
        """The anchor in force and the wall time now, reading the run again when due.

        Due once the anchor is older than ``max_anchor_age_s``; with ``fresh``,
        once the last read is older than the 2 s between two reads. The
        request runs without the lock, so a reader on another thread is not
        held for its round trip: it uses the anchor in force, and waits for
        the request only when there is none or it asked for a fresh one.
        """
        with self._lock:
            while self._reading and (fresh or self._anchor is None):
                self._read_done.wait()
            simulation = self._simulation
            if simulation.is_terminal:
                self._anchor = None
                raise self._unavailable(*self._why_unavailable())
            wall = self._wall_clock()
            anchor = self._anchor
            due = (
                fresh
                or anchor is None
                or wall - anchor.wall_time_s > self._max_anchor_age_s
            )
            if (
                not due
                or self._reading
                or (
                    self._read_at is not None
                    and wall - self._read_at < _MIN_RESYNC_INTERVAL_S
                )
            ):
                if anchor is None:
                    raise self._unavailable(*self._why_unavailable())
                return anchor, wall
            self._reading = True
        sent = self._wall_clock()
        try:
            simulation.refresh()
            received = self._wall_clock()
        except BaseException:
            with self._lock:
                self._reading = False
                self._read_done.notify_all()
            raise
        with self._lock:
            # Anchored before the waiters wake, so none of them reads again.
            self._reading = False
            self._read_done.notify_all()
            anchor = self._resync(sent, received)
            if anchor is None:
                raise self._unavailable(*self._why_unavailable())
            return anchor, self._wall_clock()

    def _resync(self, sent: float, received: float) -> Optional[SimulationClockAnchor]:
        """Anchor on the run's entry, read again between ``sent`` and
        ``received`` (lock held)."""
        simulation = self._simulation
        self._read_at = received
        report = (
            _anchor_from_report(simulation.raw, sent, received)
            if simulation.status == "running"
            else None
        )
        self._anchor = self._follow(report) if report is not None else None
        return self._anchor

    def _follow(self, report: SimulationClockAnchor) -> SimulationClockAnchor:
        """The anchor for a report, given the report before it (lock held).

        A report whose simulation time went back by more than :data:`_RESET_S`
        is a reset: the held estimate is dropped. One that did not advance
        while wall time went on (by more than both reports' uncertainty) shows
        the run stalled or finished, however fresh the platform stamped it:
        its pace is 0. The same report read again keeps the anchor it gave.
        """
        previous = self._last_report
        if previous is not None:
            if previous.sim_time_s - report.sim_time_s > _RESET_S:
                self._floor = None
            elif report.sim_time_s <= previous.sim_time_s:
                waited = report.wall_time_s - previous.wall_time_s
                if waited > report.uncertainty_s + previous.uncertainty_s:
                    report = replace(report, real_time_factor=0.0)
                else:
                    report = previous
        self._last_report = report
        return report

    def _why_unavailable(self) -> Tuple[str, str]:
        simulation = self._simulation
        run = f"Simulation {simulation.simulation_id}"
        if simulation.is_terminal:
            return (
                "ended",
                f"{run} has ended (status: {simulation.status}), so it has no "
                f"current simulation time.",
            )
        if simulation.status != "running":
            return (
                "not_running",
                f"{run} is not running yet (status: {simulation.status}); wait "
                f"for it with sim.wait_until_active().",
            )
        raw = simulation.raw or {}
        if (
            _reported(raw.get("real_time_factor")) is not None
            and _reported(raw.get("sim_time_s")) is None
        ):
            return (
                "no_report",
                f"{run} reports its pace but not its simulation time, so its "
                f"clock cannot be read.",
            )
        return (
            "no_report",
            f"{run} has no current progress report, so its simulation time is "
            f"unknown. The simulator reports about every 5 s: none has arrived "
            f"yet, or the simulator stopped reporting.",
        )

    def _unavailable(
        self, reason: str, message: str
    ) -> SimulationClockUnavailableError:
        return SimulationClockUnavailableError(
            message, reason=reason, simulation_id=self._simulation.simulation_id
        )


def _anchor_from_report(
    entry: Mapping[str, Any], sent: float, received: float
) -> Optional[SimulationClockAnchor]:
    """The anchor a listing entry's progress report gives, or ``None`` without one.

    ``pace_age_s`` is the report's age on the platform's clock when it answered,
    so on this host the report held at the receive time minus that age. The
    platform answered between ``sent`` and ``received``, which bounds the error.
    """
    sim_time = _reported(entry.get("sim_time_s"))
    rate = _reported(entry.get("real_time_factor"))
    age = _reported(entry.get("pace_age_s"))
    if sim_time is None or rate is None or age is None:
        return None
    return SimulationClockAnchor(
        sim_time_s=sim_time,
        wall_time_s=received - age,
        real_time_factor=rate,
        uncertainty_s=max(0.0, received - sent) + _PACE_AGE_RESOLUTION_S / 2,
        target_real_time_factor=_reported(entry.get("target_real_time_factor")),
    )


def _sim_time_at_call(anchor: SimulationClockAnchor, called_at: float) -> float:
    """The run's simulation time at ``called_at``, from an anchor.

    An anchor from before the call is extrapolated forward. One from a report
    after the call is extrapolated back at the measured pace, which assumes
    the run stepped all along; but a run still starting up had not stepped,
    so the time is never below 0.
    """
    return max(0.0, anchor._sim_time_at(called_at))


def _reported(value: Any) -> Optional[float]:
    """A finite, non-negative number from a report, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def _finite(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise CyberwaveValidationError(
            f"{name} must be a finite number of seconds, got {value!r}."
        )
    return float(value)
