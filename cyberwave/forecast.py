"""Forecast runs: a model's forecast of a sensor, stored next to it.

A forecast run is one reading on the channel ``<sensor>.forecast``
(:data:`FORECAST_SUFFIX`), for example ``inlet_temperature.forecast``. It is
stamped (``at``) with the run's issue time, the time the forecast starts from,
never a future time; it carries ``quality: "predicted"`` and the model that
made it; and its value is the whole run as one JSON object, kept whole like any
reading's value (up to ``MAX_CHANNEL_VALUE_BYTES``)::

    {"step_s": 20,
     "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95],
     "values": [[26.17, 26.4, 26.4, 26.4, 26.4], ...]}   # one row per step

The run format, version 1:

* ``step_s`` > 0. Step k (1-based) is at ``at + start_s + (k - 1) * step_s``;
  ``start_s`` is optional, at least 0, and defaults to ``step_s``.
* ``quantiles`` is optional: a strictly increasing list in (0, 1). With it,
  each row of ``values`` holds one number per quantile; without it,
  ``values`` is a flat list of point forecasts.
* ``unit`` is optional.
* The median is the 0.5 quantile when there is one, else the median of the
  quantiles given, or the point value. The band runs from the lowest to the
  highest quantile.

``X.forecast`` is a channel of its own, not the sensor ``X``: the platform
never judges it against X's operating range. Each run is its own row at its
own issue time, so the latest values return the newest run, a read at a time
returns the run in force then, and the history keeps every run. Cyberwave
draws the newest run as a dashed continuation of X's chart, with a band
between the outer quantiles.

Example::

    from cyberwave.forecast import forecast_reading, FORECAST_SUFFIX

    twin.publish_forecast(
        "inlet_temperature",
        [[26.1, 26.4, 26.8], [26.0, 26.5, 27.1]],
        step_s=20,
        quantiles=[0.05, 0.5, 0.95],
        model={"name": "thermal-gru", "version": "3"},
    )

    # Several sensors of one twin in one message:
    twin.publish({
        f"inlet_temperature{FORECAST_SUFFIX}": forecast_reading(inlet, step_s=20),
        f"outlet_temperature{FORECAST_SUFFIX}": forecast_reading(outlet, step_s=20),
    })
"""

from __future__ import annotations

import json
import math
import numbers
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .mqtt import (
    MAX_CHANNEL_VALUE_BYTES,
    _metric_timestamp,
    _plain_number,
    _reading_quality_fields,
)

__all__ = [
    "FORECAST_SUFFIX",
    "forecast_channel",
    "forecast_reading",
]

#: The channel of a sensor's forecast runs is the sensor's name with this suffix.
FORECAST_SUFFIX = ".forecast"

#: The quality every forecast run carries.
_PREDICTED = "predicted"


def forecast_channel(sensor: str) -> str:
    """The channel of ``sensor``'s forecast runs: ``inlet_temperature`` ->
    ``inlet_temperature.forecast``."""
    if not isinstance(sensor, str) or not sensor:
        raise ValueError(f"sensor must be a non-empty name, got {sensor!r}")
    if sensor.endswith(FORECAST_SUFFIX):
        raise ValueError(
            f"Give the sensor's name, not its forecast channel: {sensor!r} already "
            f"ends with {FORECAST_SUFFIX!r}"
        )
    return f"{sensor}{FORECAST_SUFFIX}"


def _number(value: Any, what: str) -> Union[int, float]:
    """``value`` as a finite builtin int or float (a numpy scalar converted),
    or ``ValueError``. A bool is no number here."""
    plain = _plain_number(value)
    if isinstance(plain, bool) or not isinstance(plain, (int, float)):
        raise ValueError(f"{what} must be a number, got {type(value).__name__} {value!r}")
    if isinstance(plain, float) and not math.isfinite(plain):
        raise ValueError(f"{what} must be finite, got {plain!r}")
    return plain


def _sequence(value: Any, what: str) -> List[Any]:
    """``value`` as a list: a list, a tuple or a numpy array (``tolist()``)."""
    if isinstance(value, (list, tuple)):
        return list(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and not isinstance(value, (str, bytes, Mapping)):
        listed = tolist()
        if isinstance(listed, list):
            return listed
    raise ValueError(
        f"{what} must be a list, a tuple or a numpy array, got {type(value).__name__}"
    )


def _step_seconds(value: Any, what: str, *, positive: bool) -> Union[int, float]:
    seconds = _number(value, what)
    if positive and seconds <= 0:
        raise ValueError(f"{what} must be greater than 0 seconds, got {seconds!r}")
    if not positive and seconds < 0:
        raise ValueError(f"{what} must be at least 0 seconds, got {seconds!r}")
    return seconds


def _quantile_levels(quantiles: Any) -> List[float]:
    levels = [
        float(_number(q, f"quantiles[{i}]"))
        for i, q in enumerate(_sequence(quantiles, "quantiles"))
    ]
    if not levels:
        raise ValueError("quantiles must hold at least one level; leave it out for point forecasts")
    for i, level in enumerate(levels):
        if not 0.0 < level < 1.0:
            raise ValueError(f"quantiles[{i}] must be between 0 and 1 (exclusive), got {level!r}")
        if i > 0 and level <= levels[i - 1]:
            raise ValueError(
                f"quantiles must be strictly increasing: quantiles[{i}] = {level!r} "
                f"follows {levels[i - 1]!r}"
            )
    return levels


def _rows(values: Any, width: int) -> List[List[Union[int, float]]]:
    rows = _sequence(values, "values")
    if not rows:
        raise ValueError("values must hold at least one step")
    checked: List[List[Union[int, float]]] = []
    for k, row in enumerate(rows):
        if isinstance(row, numbers.Number):
            raise ValueError(
                f"values[{k}] must be a row of {width} numbers, one per quantile, "
                f"got {row!r}"
            )
        items = _sequence(row, f"values[{k}]")
        if len(items) != width:
            raise ValueError(
                f"values[{k}] holds {len(items)} numbers, expected {width}: one per quantile"
            )
        checked.append([_number(item, f"values[{k}][{q}]") for q, item in enumerate(items)])
    return checked


def _points(values: Any) -> List[Union[int, float]]:
    points = _sequence(values, "values")
    if not points:
        raise ValueError("values must hold at least one step")
    checked: List[Union[int, float]] = []
    for k, point in enumerate(points):
        if isinstance(point, (list, tuple)) or (
            hasattr(point, "tolist") and isinstance(point.tolist(), list)
        ):
            raise ValueError(
                f"values[{k}] is a row: without quantiles, values is a flat list of "
                "point forecasts; give quantiles=[...] for one number per quantile"
            )
        checked.append(_number(point, f"values[{k}]"))
    return checked


def _issue_time(at: Any) -> float:
    if isinstance(at, datetime):
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        at = at.timestamp()
    else:
        at = _number(at, "at")
    try:
        return _metric_timestamp(at)
    except (TypeError, ValueError) as error:
        raise ValueError(f"at: {error}") from None


def forecast_reading(
    values: Any,
    *,
    step_s: Any,
    quantiles: Optional[Sequence[Any]] = None,
    start_s: Any = None,
    model: Any = None,
    at: Union[float, int, datetime, None] = None,
    unit: Optional[str] = None,
) -> Dict[str, Any]:
    """One forecast run as a reading of the channel ``<sensor>.forecast``.

    Returns ``{"value": run, "quality": "predicted", "model"?, "at"?,
    "unit"?}``, without the keys left as None, where ``run`` is
    ``{"step_s", "start_s"?, "quantiles"?, "values"}`` (the format in this
    module's docstring). Publish it under the sensor's forecast channel,
    ``twin.publish({f"{sensor}{FORECAST_SUFFIX}": reading})``, or let
    :meth:`cyberwave.twin.Twin.publish_forecast` do both. Several sensors of
    one twin go in one ``twin.publish({...})`` call.

    Args:
        values: With ``quantiles``, one row per step, each with one number per
            quantile (a list of lists or a 2-D numpy array); without, one
            point forecast per step (a flat list or a 1-D array). At least one
            step; every number finite. Numpy numbers become builtins.
        step_s: Seconds between two steps, greater than 0.
        quantiles: The quantile levels of each row, strictly increasing,
            each between 0 and 1 (exclusive), e.g. ``[0.05, 0.5, 0.95]``.
        start_s: Seconds from the issue time to the first step, at least 0;
            left out, the first step is ``step_s`` after it.
        model: The model that made the run: ``{"name": str, "version"?: str}``,
            or its name.
        at: The run's issue time: Unix seconds (not milliseconds) or a
            ``datetime`` (a naive one is UTC). Left out, the message's time,
            i.e. when it is sent. Never a future time: the steps are after it.
        unit: The unit of the values; left out, the sensor's.

    Raises:
        ValueError: A shape, a number, a level, a time, the model or the unit
            is not as above, or the run is over ``MAX_CHANNEL_VALUE_BYTES`` of
            compact JSON (send fewer steps or quantiles, or round the values).
    """
    run: Dict[str, Any] = {"step_s": _step_seconds(step_s, "step_s", positive=True)}
    if start_s is not None:
        run["start_s"] = _step_seconds(start_s, "start_s", positive=False)
    if quantiles is not None:
        levels = _quantile_levels(quantiles)
        run["quantiles"] = levels
        run["values"] = _rows(values, len(levels))
    else:
        run["values"] = _points(values)

    size = len(json.dumps(run, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    if size > MAX_CHANNEL_VALUE_BYTES:
        raise ValueError(
            f"The forecast run is {size} bytes of JSON, over the "
            f"{MAX_CHANNEL_VALUE_BYTES}-byte limit of a channel value: send fewer "
            "steps or quantiles, or round the values"
        )

    reading: Dict[str, Any] = {"value": run, "quality": _PREDICTED}
    if model is not None:
        # Checked as any published reading's model is, here before anything is sent.
        reading["model"] = _reading_quality_fields("forecast", {"model": model})["model"]
    if at is not None:
        reading["at"] = _issue_time(at)
    if unit is not None:
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError(f"unit must be a non-empty string, got {unit!r}")
        reading["unit"] = unit
    return reading
