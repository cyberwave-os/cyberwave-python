"""Forecast runs (CYB-5734): ``cyberwave.forecast`` and ``twin.publish_forecast``.

A run is one reading on the channel ``<sensor>.forecast``: its value the whole
run (``step_s``, ``start_s``?, ``quantiles``?, ``values``), ``quality:
"predicted"``, the model and the issue time. The helper checks the shape
before anything is sent, and the run goes through the twin's normal publish.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import paho.mqtt.client as mqtt
import pytest

from cyberwave.forecast import FORECAST_SUFFIX, forecast_channel, forecast_reading
from cyberwave.mqtt import MAX_CHANNEL_VALUE_BYTES, CyberwaveMQTTClient

TWIN = "8f1c2d3e-0000-4000-8000-000000000001"
ISSUED = 1788433200.0
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]
ROWS = [
    [26.17, 26.4, 26.4, 26.4, 26.4],
    [26.0, 26.3, 26.5, 26.7, 27.1],
]


def test_a_run_with_quantiles_is_one_predicted_reading() -> None:
    reading = forecast_reading(
        ROWS,
        step_s=20,
        quantiles=QUANTILES,
        model={"name": "thermal-gru", "version": "3"},
        at=ISSUED,
        unit="°C",
    )

    assert reading == {
        "value": {"step_s": 20, "quantiles": QUANTILES, "values": ROWS},
        "quality": "predicted",
        "model": {"name": "thermal-gru", "version": "3"},
        "at": ISSUED,
        "unit": "°C",
    }
    assert FORECAST_SUFFIX == ".forecast"


def test_point_forecasts_and_the_optional_keys() -> None:
    reading = forecast_reading([21.0, 21.5, 22], step_s=60.0, start_s=0)

    # None keys are left out: the message's time is the issue time.
    assert reading == {
        "value": {"step_s": 60.0, "start_s": 0, "values": [21.0, 21.5, 22]},
        "quality": "predicted",
    }
    # A model given by its name alone; any reading's model check applies.
    assert forecast_reading([1.0], step_s=1, model="naive")["model"] == {"name": "naive"}
    assert forecast_reading([1.0], step_s=1, model={"name": "m", "version": 3})["model"] == {
        "name": "m",
        "version": "3",
    }


def test_the_issue_time_is_seconds_or_a_datetime_naive_as_utc() -> None:
    aware = datetime(2026, 9, 3, 10, 0, tzinfo=timezone.utc)
    naive = datetime(2026, 9, 3, 10, 0)

    assert forecast_reading([1.0], step_s=1, at=aware)["at"] == aware.timestamp()
    assert forecast_reading([1.0], step_s=1, at=naive)["at"] == aware.timestamp()
    assert forecast_reading([1.0], step_s=1, at=int(ISSUED))["at"] == ISSUED
    with pytest.raises(ValueError, match="not milliseconds"):
        forecast_reading([1.0], step_s=1, at=ISSUED * 1000)
    with pytest.raises(ValueError, match="at must be a number"):
        forecast_reading([1.0], step_s=1, at="2026-09-03T10:00:00Z")


def test_numpy_arrays_and_scalars_become_builtins() -> None:
    reading = forecast_reading(
        np.array(ROWS, dtype=np.float64),
        step_s=np.int64(20),
        quantiles=np.array(QUANTILES),
        start_s=np.float32(5.0),
        at=np.float64(ISSUED),
    )

    run = reading["value"]
    assert run == {"step_s": 20, "start_s": 5.0, "quantiles": QUANTILES, "values": ROWS}
    assert type(run["step_s"]) is int
    assert type(run["start_s"]) is float
    assert all(type(x) is float for row in run["values"] for x in row)
    assert type(reading["at"]) is float
    # Rows given as a list of 1-D arrays, and point forecasts as a 1-D array.
    assert forecast_reading([np.array(row) for row in ROWS], step_s=20, quantiles=QUANTILES)[
        "value"
    ]["values"] == ROWS
    assert forecast_reading(np.array([1.5, 2.5]), step_s=1)["value"]["values"] == [1.5, 2.5]
    json.dumps(reading, allow_nan=False)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"values": ROWS, "step_s": 0, "quantiles": QUANTILES}, "step_s must be greater than 0", id="step-zero"),
        pytest.param({"values": [1.0], "step_s": -5}, "step_s must be greater than 0", id="step-negative"),
        pytest.param({"values": [1.0], "step_s": float("inf")}, "step_s must be finite", id="step-inf"),
        pytest.param({"values": [1.0], "step_s": True}, "step_s must be a number", id="step-bool"),
        pytest.param({"values": [1.0], "step_s": "20"}, "step_s must be a number", id="step-text"),
        pytest.param({"values": [1.0], "step_s": 1, "start_s": -1}, "start_s must be at least 0", id="start-negative"),
        pytest.param({"values": [], "step_s": 1}, "at least one step", id="no-steps"),
        pytest.param({"values": [1.0, float("nan")], "step_s": 1}, r"values\[1\] must be finite", id="nan"),
        pytest.param({"values": [1.0, None], "step_s": 1}, r"values\[1\] must be a number", id="none"),
        pytest.param({"values": [1.0, True], "step_s": 1}, r"values\[1\] must be a number", id="bool"),
        pytest.param({"values": ROWS, "step_s": 1}, "flat list of point forecasts", id="rows-without-quantiles"),
        pytest.param({"values": 21.5, "step_s": 1}, "values must be a list", id="scalar"),
        pytest.param({"values": [1.0, 2.0], "step_s": 1, "quantiles": [0.5]}, r"values\[0\] must be a row", id="flat-with-quantiles"),
        pytest.param({"values": [[1.0, 2.0]], "step_s": 1, "quantiles": [0.1, 0.5, 0.9]}, r"values\[0\] holds 2 numbers, expected 3", id="short-row"),
        pytest.param({"values": [[1.0, 2.0], [1.0]], "step_s": 1, "quantiles": [0.1, 0.9]}, r"values\[1\] holds 1 numbers", id="ragged"),
        pytest.param({"values": [[1.0, float("inf")]], "step_s": 1, "quantiles": [0.1, 0.9]}, r"values\[0\]\[1\] must be finite", id="row-inf"),
        pytest.param({"values": [[1.0]], "step_s": 1, "quantiles": []}, "at least one level", id="no-levels"),
        pytest.param({"values": [[1.0, 2.0]], "step_s": 1, "quantiles": [0.5, 0.5]}, "strictly increasing", id="repeated-level"),
        pytest.param({"values": [[1.0, 2.0]], "step_s": 1, "quantiles": [0.9, 0.1]}, "strictly increasing", id="unsorted"),
        pytest.param({"values": [[1.0, 2.0]], "step_s": 1, "quantiles": [0, 0.5]}, "between 0 and 1", id="level-zero"),
        pytest.param({"values": [[1.0, 2.0]], "step_s": 1, "quantiles": [0.5, 1.0]}, "between 0 and 1", id="level-one"),
        pytest.param({"values": [[1.0, 2.0]], "step_s": 1, "quantiles": [5, 95]}, "between 0 and 1", id="percent"),
        pytest.param({"values": [1.0], "step_s": 1, "model": {"version": "3"}}, "model must be", id="model-without-name"),
        pytest.param({"values": [1.0], "step_s": 1, "model": 3}, "model must be", id="model-number"),
        pytest.param({"values": [1.0], "step_s": 1, "unit": ""}, "unit must be a non-empty string", id="empty-unit"),
        pytest.param({"values": [1.0], "step_s": 1, "unit": 5}, "unit must be a non-empty string", id="unit-number"),
    ],
)
def test_a_bad_run_raises_a_clear_value_error(kwargs: dict[str, Any], message: str) -> None:
    values = kwargs.pop("values")
    with pytest.raises(ValueError, match=message):
        forecast_reading(values, **kwargs)


def test_the_run_is_capped_at_the_size_of_a_channel_value() -> None:
    """Counted as the platform counts a reading's value: the UTF-8 length of
    its compact JSON."""
    def run(steps: int) -> dict[str, Any]:
        return {"step_s": 1, "values": [1.5] * steps}

    def size(steps: int) -> int:
        return len(json.dumps(run(steps), separators=(",", ":")).encode("utf-8"))

    fits = max(n for n in range(1, 5000) if size(n) <= MAX_CHANNEL_VALUE_BYTES)
    assert forecast_reading([1.5] * fits, step_s=1)["value"] == run(fits)
    with pytest.raises(ValueError, match=f"{size(fits + 1)} bytes of JSON, over the {MAX_CHANNEL_VALUE_BYTES}-byte limit"):
        forecast_reading([1.5] * (fits + 1), step_s=1)


def test_the_forecast_channel_is_the_sensors_name_with_the_suffix() -> None:
    assert forecast_channel("inlet_temperature") == "inlet_temperature.forecast"
    with pytest.raises(ValueError, match="not its forecast channel"):
        forecast_channel("inlet_temperature.forecast")
    with pytest.raises(ValueError, match="non-empty name"):
        forecast_channel("")


def _twin() -> tuple[Any, MagicMock]:
    from cyberwave.twin import Twin

    client = MagicMock()
    client.mqtt.connected = True
    client.mqtt.publish_values.return_value = True
    twin_data = MagicMock()
    twin_data.uuid = TWIN
    return Twin(client, twin_data), client


def test_publish_forecast_publishes_the_run_on_the_sensors_forecast_channel() -> None:
    twin, client = _twin()

    assert twin.publish_forecast(
        "inlet_temperature",
        ROWS,
        step_s=20,
        quantiles=QUANTILES,
        model={"name": "thermal-gru", "version": "3"},
        at=ISSUED,
    )
    client.mqtt.publish_values.assert_called_once_with(
        TWIN,
        {
            "inlet_temperature.forecast": {
                "value": {"step_s": 20, "quantiles": QUANTILES, "values": ROWS},
                "quality": "predicted",
                "model": {"name": "thermal-gru", "version": "3"},
                "at": ISSUED,
            }
        },
        at=None,
        quality=None,
    )


def test_publish_forecast_checks_before_sending() -> None:
    twin, client = _twin()

    with pytest.raises(ValueError, match="strictly increasing"):
        twin.publish_forecast("inlet_temperature", ROWS, step_s=20, quantiles=QUANTILES[::-1])
    with pytest.raises(ValueError, match="not its forecast channel"):
        twin.publish_forecast("inlet_temperature.forecast", [1.0], step_s=20)
    client.mqtt.publish_values.assert_not_called()


def test_runs_of_several_sensors_go_out_as_one_message_on_the_wire() -> None:
    """``forecast_reading`` results are readings the bag takes as they are:
    each is one reading, its value kept whole, with its quality, model and
    issue time."""
    with patch("cyberwave.mqtt.mqtt.Client") as mqtt_client_cls:
        mqtt_client = mqtt_client_cls.return_value
        mqtt_client.publish.return_value = MagicMock(rc=mqtt.MQTT_ERR_SUCCESS)
        client = CyberwaveMQTTClient(
            mqtt_broker="localhost",
            mqtt_port=1883,
            mqtt_username="user",
            api_key="api_key_secret",
            auto_connect=False,
        )
        client.connected = True
        inlet = forecast_reading(ROWS, step_s=20, quantiles=QUANTILES, at=ISSUED, model="m")
        outlet = forecast_reading([31.0, 31.5], step_s=20, at=ISSUED, unit="°C")

        assert client.publish_values(
            TWIN,
            {
                f"inlet_temperature{FORECAST_SUFFIX}": inlet,
                f"outlet_temperature{FORECAST_SUFFIX}": outlet,
            },
        )

    [call] = mqtt_client.publish.call_args_list
    topic, payload = call.args[0], json.loads(call.args[1])
    assert topic.endswith(f"cyberwave/twin/{TWIN}/metrics")
    assert payload["metrics"] == {
        "inlet_temperature.forecast": {
            "value": {"step_s": 20, "quantiles": QUANTILES, "values": ROWS},
            "at": ISSUED,
            "quality": "predicted",
            "model": {"name": "m"},
        },
        "outlet_temperature.forecast": {
            "value": {"step_s": 20, "values": [31.0, 31.5]},
            "at": ISSUED,
            "unit": "°C",
            "quality": "predicted",
        },
    }
