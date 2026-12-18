"""Speaker mixing sources: what a speaker's output pulls 20 ms chunks from (numpy only).

:class:`_MixingAudioSource` sum-mixes producers fed by :class:`~cyberwave.sensor.speaker.SpeakerAudioStreamer`
(WebRTC, Zenoh). :class:`PriorityMixer` builds on it for
:class:`~cyberwave.driver.SpeakerMixin`: every input is a named channel with a
priority; while a channel plays, every lower-priority channel is ducked, and
the mixer reports what is playing and until when (``played_until_ts``) so an
assistant can gate its microphone against its own voice.

``read()`` runs on the audio output's realtime thread: it never blocks.
"""

from __future__ import annotations

import collections
import contextlib
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


class _AudioSource:
    """Pulls 20 ms s16 chunks. ``read()`` runs on the PortAudio realtime thread
    and must be **non-blocking** (return ``None`` for "no data right now").

    :attr:`eof` is set permanently once the source is exhausted or closed.
    """

    def __init__(self) -> None:
        self.eof: threading.Event = threading.Event()

    def read(self) -> np.ndarray | None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        self.eof.set()


class _QueueAudioSource(_AudioSource):
    """Bounded-queue source fed by WebRTC or Zenoh subscribers. Non-blocking read."""

    def __init__(self, *, target_channels: int, max_chunks: int = 64) -> None:
        super().__init__()
        self._target_channels = target_channels
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max(1, max_chunks))

    def push(self, chunk: np.ndarray) -> None:
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Drop oldest to keep latency bounded.
            with contextlib.suppress(queue.Empty):
                self._queue.get_nowait()
            with contextlib.suppress(queue.Full):
                self._queue.put_nowait(chunk)

    def read(self) -> np.ndarray | None:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        with contextlib.suppress(queue.Empty):
            while True:
                self._queue.get_nowait()
        self.eof.set()


class _MixingAudioSource(_AudioSource):
    """Sum-mixing fan-in: each producer feeds an independent bounded queue;
    ``read()`` pops one chunk per producer, aligns lengths, and sums in int32
    before clipping back to int16.

    Producers with nothing ready in a slot contribute silence — no stalling.
    """

    def __init__(
        self,
        *,
        target_channels: int,
        frames_per_chunk: int,
        max_chunks_per_input: int = 32,
    ) -> None:
        super().__init__()
        self._target_channels = target_channels
        self._frames_per_chunk = frames_per_chunk
        self._max_chunks = max(1, max_chunks_per_input)
        self._inputs: dict[Any, queue.Queue[np.ndarray]] = {}
        self._lock = threading.Lock()

    def add_input(self, key: Any) -> Callable[[np.ndarray], None]:
        """Register a producer; returns a ``push(chunk)`` callable."""
        with self._lock:
            q: queue.Queue[np.ndarray] = queue.Queue(maxsize=self._max_chunks)
            self._inputs[key] = q

        def _push(chunk: np.ndarray) -> None:
            try:
                q.put_nowait(chunk)
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    q.get_nowait()
                with contextlib.suppress(queue.Full):
                    q.put_nowait(chunk)

        return _push

    def remove_input(self, key: Any) -> None:
        with self._lock:
            self._inputs.pop(key, None)

    def _fit(self, chunk: np.ndarray) -> np.ndarray:
        """Coerce *chunk* to ``(frames_per_chunk, target_channels)`` int16 (pad or cut)."""
        if chunk.ndim == 1:
            chunk = chunk.reshape(-1, self._target_channels)
        if chunk.shape[1] != self._target_channels:
            if chunk.shape[1] == 1 and self._target_channels > 1:
                chunk = np.repeat(chunk, self._target_channels, axis=1)
            elif chunk.shape[1] > 1 and self._target_channels == 1:
                chunk = np.rint(chunk.mean(axis=1, keepdims=True)).astype(np.int16)
            else:
                chunk = chunk[:, : self._target_channels]
        if chunk.shape[0] > self._frames_per_chunk:
            chunk = chunk[: self._frames_per_chunk]
        elif chunk.shape[0] < self._frames_per_chunk:
            pad = np.zeros(
                (self._frames_per_chunk - chunk.shape[0], self._target_channels),
                dtype=np.int16,
            )
            chunk = np.concatenate([chunk, pad], axis=0)
        return chunk

    def read(self) -> np.ndarray | None:
        with self._lock:
            queues = list(self._inputs.values())
        if not queues:
            return None
        acc: np.ndarray | None = None
        contributors = 0
        for q in queues:
            try:
                chunk = q.get_nowait()
            except queue.Empty:
                continue
            chunk = self._fit(chunk)
            if acc is None:
                acc = chunk.astype(np.int32, copy=True)
            else:
                acc += chunk.astype(np.int32, copy=False)
            contributors += 1
        if acc is None or contributors == 0:
            return None
        np.clip(acc, -32768, 32767, out=acc)
        return acc.astype(np.int16, copy=False)

    def close(self) -> None:
        with self._lock:
            self._inputs.clear()
        self.eof.set()


@dataclass(frozen=True)
class PlaybackState:
    """What a speaker is playing: published as ``playback/<speaker>``."""

    playing: bool
    #: The highest-priority channel playing, or ``None``.
    channel: str | None
    #: ``time.time()`` when the audio handed to the output so far ends.
    played_until_ts: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "playing": self.playing,
            "channel": self.channel,
            "played_until_ts": self.played_until_ts,
        }


class MixerInput:
    """One named input of a :class:`PriorityMixer`: buffered 20 ms chunks or a file source.

    Writes of any length are cut into whole chunks; a trailing partial chunk
    is played (padded) once nothing more has been written for two chunks.
    Bounded at *max_chunks*: the oldest audio is dropped beyond it.
    """

    def __init__(
        self,
        name: str,
        *,
        frames_per_chunk: int,
        channels: int,
        priority: int = 0,
        max_chunks: int = 32,
        clock: Callable[[], float] = time.monotonic,
        chunk_s: float = 0.02,
    ) -> None:
        self.name = name
        self.priority = priority
        self.gain = 1.0
        self.max_chunks = max(1, max_chunks)
        self.dropped_chunks = 0
        self.played_until: float | None = None
        self._frames = frames_per_chunk
        self._channels = channels
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._partial = np.empty((0, channels), dtype=np.int16)
        self._source: Any = None
        self._lock = threading.Lock()
        self._clock = clock
        self._flush_after = 2 * chunk_s
        self._last_write = 0.0

    @property
    def pending(self) -> bool:
        """Audio is queued (or a file source is still playing)."""
        with self._lock:
            source = self._source
            queued = bool(self._chunks) or self._partial.shape[0] > 0
        return queued or (source is not None and not source.eof.is_set())

    def push(self, pcm: np.ndarray) -> None:
        """Queue s16 PCM already in the mixer's format, any length."""
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1, self._channels)
        with self._lock:
            self._last_write = self._clock()
            buffer = np.concatenate([self._partial, pcm], axis=0) if self._partial.size else pcm
            whole = buffer.shape[0] // self._frames
            for index in range(whole):
                self._chunks.append(buffer[index * self._frames : (index + 1) * self._frames].copy())
            self._partial = buffer[whole * self._frames :].copy()
            while len(self._chunks) > self.max_chunks:
                self._chunks.popleft()
                self.dropped_chunks += 1

    def set_source(self, source: Any) -> None:
        """Play an ``_AudioSource`` (e.g. a decoded file) on this input, replacing the previous one."""
        with self._lock:
            previous, self._source = self._source, source
        if previous is not None and previous is not source:
            with contextlib.suppress(Exception):
                previous.close()

    def clear(self) -> None:
        """Drop everything not played yet (barge-in)."""
        with self._lock:
            self._chunks.clear()
            self._partial = np.empty((0, self._channels), dtype=np.int16)
            source, self._source = self._source, None
        if source is not None:
            with contextlib.suppress(Exception):
                source.close()

    def pop(self) -> np.ndarray | None:
        """The next chunk to play, or ``None``. Never blocks."""
        with self._lock:
            if self._chunks:
                return self._chunks.popleft()
            if self._partial.shape[0] and self._clock() - self._last_write >= self._flush_after:
                chunk, self._partial = self._partial, np.empty((0, self._channels), dtype=np.int16)
                return chunk
            source = self._source
        if source is None:
            return None
        try:
            read: np.ndarray | None = source.read()
        except Exception:
            read = None
        if read is None and source.eof.is_set():
            with self._lock:
                if self._source is source:
                    self._source = None
        return read


class PriorityMixer(_MixingAudioSource):
    """A speaker's mixer: named channels with priorities and ducking.

    Every input (a channel the driver opens, the platform's WebRTC audio, a
    Zenoh source, a file) is a :class:`MixerInput`. ``read()`` takes one chunk
    from every input that has one; inputs below the highest priority playing
    are scaled by *duck_gain*. Inputs registered through :meth:`add_input`
    (what :class:`~cyberwave.sensor.speaker.SpeakerAudioStreamer` calls) are
    named with :meth:`name_input` beforehand, or ``input-<n>``.

    :meth:`close` keeps the channels: a playback device swapping its source
    must not wipe them. :meth:`shutdown` really closes.
    """

    def __init__(
        self,
        *,
        target_channels: int,
        frames_per_chunk: int,
        sample_rate: int,
        duck_gain: float = 0.25,
        output_latency_s: float = 0.0,
        clock: Callable[[], float] = time.time,
        on_state: Callable[[PlaybackState], None] | None = None,
    ) -> None:
        super().__init__(target_channels=target_channels, frames_per_chunk=frames_per_chunk)
        self.sample_rate = sample_rate
        self.duck_gain = duck_gain
        self.output_latency_s = output_latency_s
        self.on_state = on_state
        self._clock = clock
        # Inputs by name; producers registered with add_input() map key -> name.
        self._mix_inputs: dict[str, MixerInput] = {}
        self._keys: dict[Any, str] = {}
        self._names: dict[Any, tuple[str, int]] = {}
        self._counter = 0
        self._state = PlaybackState(False, None, None)

    @property
    def chunk_s(self) -> float:
        return self._frames_per_chunk / self.sample_rate

    def _new_input(self, name: str, priority: int, max_chunks: int) -> MixerInput:
        return MixerInput(
            name,
            frames_per_chunk=self._frames_per_chunk,
            channels=self._target_channels,
            priority=priority,
            max_chunks=max_chunks,
            chunk_s=self.chunk_s,
        )

    def open_input(self, name: str, *, priority: int = 0, max_s: float = 60.0) -> MixerInput:
        """The input named *name* (created on first use; its priority updated after)."""
        with self._lock:
            existing = self._mix_inputs.get(name)
            if existing is not None:
                existing.priority = priority
                return existing
            max_chunks = max(1, int(max_s / self.chunk_s))
            created = self._mix_inputs[name] = self._new_input(name, priority, max_chunks)
            return created

    def input(self, name: str) -> MixerInput | None:
        with self._lock:
            return self._mix_inputs.get(name)

    @property
    def inputs(self) -> list[MixerInput]:
        with self._lock:
            return list(self._mix_inputs.values())

    def name_input(self, key: Any, name: str, *, priority: int = 0) -> None:
        """Name the input :meth:`add_input` will create for *key*."""
        with self._lock:
            self._names[key] = (name, priority)

    def add_input(self, key: Any) -> Callable[[np.ndarray], None]:
        """Register a producer (``SpeakerAudioStreamer``'s interface); returns its ``push``."""
        with self._lock:
            name, priority = self._names.get(key, (None, 0))
            if name is None:
                self._counter += 1
                name = f"input-{self._counter}"
            inp = self._mix_inputs.get(name)
            if inp is None:
                inp = self._mix_inputs[name] = self._new_input(name, priority, 32)
            self._keys[key] = name
        return inp.push

    def remove_input(self, key: Any) -> None:
        """Remove the input a producer registered (by its key) or a named channel."""
        with self._lock:
            name = self._keys.pop(key, key if isinstance(key, str) else None)
            inp = self._mix_inputs.pop(name, None) if name is not None else None
        if inp is not None:
            inp.clear()

    def read(self) -> np.ndarray | None:
        with self._lock:
            inputs = list(self._mix_inputs.values())
        ready: list[tuple[MixerInput, np.ndarray]] = []
        for inp in inputs:
            chunk = inp.pop()
            if chunk is not None and chunk.size:
                ready.append((inp, self._fit(chunk)))
        if not ready:
            self._update_state(PlaybackState(False, None, self._state.played_until_ts))
            return None
        top = max(inp.priority for inp, _ in ready)
        acc = np.zeros((self._frames_per_chunk, self._target_channels), dtype=np.float32)
        until = self._clock() + self.chunk_s + self.output_latency_s
        for inp, chunk in ready:
            gain = inp.gain * (1.0 if inp.priority >= top else self.duck_gain)
            acc += chunk.astype(np.float32) * gain
            inp.played_until = until
        np.clip(np.rint(acc), -32768, 32767, out=acc)
        leader = next(inp for inp, _ in ready if inp.priority == top)
        self._update_state(PlaybackState(True, leader.name, until))
        return acc.astype(np.int16)

    @property
    def state(self) -> PlaybackState:
        return self._state

    def _update_state(self, state: PlaybackState) -> None:
        previous = self._state
        self._state = state
        changed = state.playing != previous.playing or state.channel != previous.channel
        if self.on_state is not None and (changed or state.playing):
            try:
                self.on_state(state)
            except Exception:
                pass

    def close(self) -> None:
        """Kept open: a playback device detaching its source must not drop the channels."""

    def shutdown(self) -> None:
        with self._lock:
            inputs = list(self._mix_inputs.values())
            self._mix_inputs.clear()
            self._keys.clear()
        for inp in inputs:
            inp.clear()
        self.eof.set()


__all__ = ["MixerInput", "PlaybackState", "PriorityMixer"]
