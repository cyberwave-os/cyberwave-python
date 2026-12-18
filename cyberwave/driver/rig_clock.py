"""The rig clock: computers of one rig measured against the master's clock.

Processes on one computer share a ``clock_id`` and their stamps compare directly.
A rig spread over several computers needs each computer measured against the rig
master's. This module does that over Zenoh, one way, with no exchange back:

- The master's driver process publishes its clock on ``cw/{master}/data/rig_clock``
  at 100 Hz: ``{v, master_twin_uuid, clock_id, monotonic_ns, wall_ns, seq}``,
  its monotonic and wall clocks read together.
- A process on another computer (its ``clock_id`` differs from the master's)
  subscribes. For each sample, ``d = local receive time − monotonic_ns``: the
  clock offset plus that sample's one-way delay. Delay is never negative, so the
  smallest ``d`` over a sliding 10 s window is the offset estimate (the lower
  envelope). It is high by the shortest one-way delay, which one-way samples
  can't measure; :data:`RIG_OBSERVATION_FLOOR_NS` declares that allowance.
- A process on the master's clock does nothing: its stamps already compare.

The estimate is declared as ``rig_clock`` (:meth:`RigClockEstimator.declaration`):

``offset_ns``
    This clock minus the master's: ``master_ns = local_ns - offset_ns``.
``reference_epoch_offset_ns``
    The master's wall clock minus its monotonic clock, from its latest sample.
    A local stamp lands on the recording timeline at
    ``local_ns - offset_ns + reference_epoch_offset_ns`` (epoch ns).
``observed_at_ns`` / ``valid_until_ns``
    The local monotonic time the last master sample arrived, and 5 s after it.
    Each declaration carries its own observation time on the local clock, so a
    late delivery of the payload around it can't pass for a fresh observation.

Five seconds without a master sample expires the link: nothing is declared
until samples return. Expiry never stops a recording; a master that stops or
restarts just leaves a gap. A reboot mints a new ``clock_id``, and the estimate
starts over.
"""

from __future__ import annotations

import collections
import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..utils.source_time import (
    clock_epoch_offset_ns,
    set_rig_clock_provider,
)
from ..utils.time_reference import monotonic_ns

logger = logging.getLogger(__name__)

#: Zenoh channel of the master's clock stream: ``cw/{master}/data/rig_clock``.
RIG_CLOCK_CHANNEL = "rig_clock"
RIG_CLOCK_VERSION = 1
RIG_CLOCK_METHOD = "rig_observation"

#: The master publishes its clock this often.
RIG_CLOCK_RATE_HZ = 100.0
#: Sliding window of the lower envelope: 1,000 samples at 100 Hz.
RIG_CLOCK_WINDOW_NS = 10_000_000_000
#: A link expires this long after the last master sample.
RIG_CLOCK_VALIDITY_NS = 5_000_000_000
#: Allowance for the one-way delay the lower envelope can't remove. Provisional,
#: to be set from LAN measurements.
RIG_OBSERVATION_FLOOR_NS = 1_000_000
#: Oscillator drift allowance, as a fraction (50 ppm).
RIG_CLOCK_DRIFT = 50e-6


@dataclass(frozen=True)
class RigClockSample:
    """One sample of the master's clock stream."""

    master_twin_uuid: str
    clock_id: str
    monotonic_ns: int
    wall_ns: int
    seq: int = 0

    def to_wire(self) -> dict[str, Any]:
        return {
            "v": RIG_CLOCK_VERSION,
            "master_twin_uuid": self.master_twin_uuid,
            "clock_id": self.clock_id,
            "monotonic_ns": self.monotonic_ns,
            "wall_ns": self.wall_ns,
            "seq": self.seq,
        }

    @classmethod
    def from_wire(cls, data: Any) -> RigClockSample | None:
        """A sample from its wire form, or ``None`` when it is not a valid one."""
        if isinstance(data, (bytes, bytearray)):
            try:
                data = json.loads(data)
            except ValueError:
                return None
        if not isinstance(data, Mapping) or data.get("v") != RIG_CLOCK_VERSION:
            return None
        master, clock = data.get("master_twin_uuid"), data.get("clock_id")
        mono, wall, seq = (
            data.get("monotonic_ns"),
            data.get("wall_ns"),
            data.get("seq", 0),
        )
        if not (
            isinstance(master, str) and master and isinstance(clock, str) and clock
        ):
            return None
        if not all(
            isinstance(v, int) and not isinstance(v, bool) for v in (mono, wall, seq)
        ):
            return None
        return cls(master, clock, mono, wall, seq)


class RigClockEstimator:
    """Lower-envelope estimate of this clock's offset to the master's.

    Thread-safe: samples arrive on the transport's thread and declarations are
    read on publish paths.
    """

    def __init__(
        self,
        local_clock_id: str,
        *,
        window_ns: int = RIG_CLOCK_WINDOW_NS,
        validity_ns: int = RIG_CLOCK_VALIDITY_NS,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self.local_clock_id = local_clock_id
        self._window_ns = window_ns
        self._validity_ns = validity_ns
        self._clock = clock
        self._lock = threading.Lock()
        # (receive_ns, d) with d increasing from front to back: the front is
        # the window minimum (a monotonic deque).
        self._window: collections.deque[tuple[int, int]] = collections.deque()
        self._last: RigClockSample | None = None
        self._observed_at_ns: int | None = None

    def add(self, sample: RigClockSample, receive_ns: int | None = None) -> None:
        """Feed one master sample, received at *receive_ns* on the local clock."""
        received = self._clock() if receive_ns is None else receive_ns
        with self._lock:
            if self._last is not None and (
                sample.clock_id != self._last.clock_id
                or sample.master_twin_uuid != self._last.master_twin_uuid
            ):
                # The master rebooted (new clock_id) or the rig changed: an
                # old minimum says nothing about the new clock.
                self._window.clear()
            d = received - sample.monotonic_ns
            while self._window and self._window[-1][1] >= d:
                self._window.pop()
            self._window.append((received, d))
            while self._window and self._window[0][0] < received - self._window_ns:
                self._window.popleft()
            self._last = sample
            self._observed_at_ns = received

    @property
    def master_clock_id(self) -> str | None:
        with self._lock:
            return self._last.clock_id if self._last is not None else None

    def declaration(self, now_ns: int | None = None) -> dict[str, Any] | None:
        """The current ``rig_clock``, or ``None`` before a sample or after expiry.

        ``None`` too when the master is on this clock: stamps compare directly.
        """
        now = self._clock() if now_ns is None else now_ns
        with self._lock:
            last, observed = self._last, self._observed_at_ns
            if last is None or observed is None or not self._window:
                return None
            if last.clock_id == self.local_clock_id:
                return None
            if now - observed > self._validity_ns:
                return None
            min_received, offset = self._window[0]
        # The estimate ages from the sample it came from; the oscillators drift
        # apart meanwhile.
        drift_ns = int((now - min_received) * RIG_CLOCK_DRIFT)
        return {
            "v": RIG_CLOCK_VERSION,
            "method": RIG_CLOCK_METHOD,
            "master_twin_uuid": last.master_twin_uuid,
            "reference_clock_id": last.clock_id,
            "clock_id": self.local_clock_id,
            "offset_ns": offset,
            "uncertainty_ns": RIG_OBSERVATION_FLOOR_NS + drift_ns,
            "observed_at_ns": observed,
            "valid_until_ns": observed + self._validity_ns,
            "reference_epoch_offset_ns": last.wall_ns - last.monotonic_ns,
        }


class RigClockPublisher:
    """The master's clock stream: one sample every 10 ms on its own thread."""

    def __init__(
        self,
        publish: Callable[[bytes], None],
        master_twin_uuid: str,
        clock_id: str,
        *,
        rate_hz: float = RIG_CLOCK_RATE_HZ,
    ) -> None:
        self._publish = publish
        self._master = master_twin_uuid
        self._clock_id = clock_id
        self._period_s = 1.0 / rate_hz
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0

    def sample(self) -> RigClockSample:
        """Read the clocks together, as :func:`clock_epoch_offset_ns` does."""
        mono = monotonic_ns()
        offset = clock_epoch_offset_ns()
        self._seq += 1
        return RigClockSample(
            self._master, self._clock_id, mono, mono + offset, self._seq
        )

    def publish_once(self) -> None:
        self._publish(json.dumps(self.sample().to_wire()).encode())

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="cyberwave-rig-clock", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        next_at = time.monotonic()
        while not self._stop.is_set():
            try:
                self.publish_once()
            except Exception:
                logger.debug("Rig clock sample not published", exc_info=True)
            next_at += self._period_s
            delay = next_at - time.monotonic()
            if delay < 0:  # fell behind (suspend, load): resync, don't burst
                next_at = time.monotonic()
                delay = 0
            self._stop.wait(delay)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


_active_estimator: RigClockEstimator | None = None
_active_lock = threading.Lock()


def set_active_rig_clock(estimator: RigClockEstimator | None) -> None:
    """Make *estimator* the one this process's joint updates declare."""
    global _active_estimator
    with _active_lock:
        _active_estimator = estimator
    set_rig_clock_provider(active_rig_clock if estimator is not None else None)


def active_rig_clock(clock_id: str | None = None) -> dict[str, Any] | None:
    """This process's valid ``rig_clock`` for stamps on *clock_id*, or ``None``."""
    with _active_lock:
        estimator = _active_estimator
    if estimator is None:
        return None
    if clock_id is not None and clock_id != estimator.local_clock_id:
        return None
    return estimator.declaration()
