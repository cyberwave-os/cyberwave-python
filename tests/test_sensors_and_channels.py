"""Sensors and channels: one publish call, two latest-value reads.

``publish_values`` (``twin.publish``) sends one ``metrics`` bag; the backend
reads a key that names a declared scalar sensor as a reading of it and keeps
every other key as a channel. ``publish_metrics`` is its alias. A channel
stores plain text up to 256 characters, and a reading's value whole: a number
or a bool as it is, a text, a list or an object up to 16 KB of JSON
(CYB-5149); a sensor's reading in the ``readings`` form is a number. What the
backend would leave out but the SDK always sent (longer plain text, a plain
object's leaves it cannot store) is sent with a ``ValueNotStoredWarning``;
what never worked raises. A message of any number of samples is sent as it
is: the platform has no per-message cap.
``cw.twins.latest_metrics`` and ``cw.environments.latest_metrics`` read the
latest values: each name's newest stored sample.
"""

from __future__ import annotations

import json
import math
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Iterator
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import urlencode

import paho.mqtt.client as mqtt
import pytest

from cyberwave import mqtt as cw_mqtt
from cyberwave.config import CyberwaveConfig
from cyberwave.mqtt import (
    MAX_CHANNEL_TEXT_LENGTH,
    MAX_CHANNEL_VALUE_BYTES,
    CyberwaveMQTTClient,
    ValueNotStoredWarning,
)
from cyberwave.mqtt_client import CyberwaveMQTTClient as WrapperMQTTClient
from cyberwave.resources import EnvironmentManager, TwinManager

TWIN = "8f1c2d3e-0000-4000-8000-000000000001"
OTHER_TWIN = "8f1c2d3e-0000-4000-8000-000000000002"
ENVIRONMENT = "ba7e2341-b3a9-4fdf-97e9-808a234443a2"
NOW = 1788433200.25


@pytest.fixture
def mqtt_client() -> Any:
    with patch("cyberwave.mqtt.mqtt.Client") as mqtt_client_cls:
        mqtt_client = mqtt_client_cls.return_value
        mqtt_client.publish.return_value = MagicMock(rc=mqtt.MQTT_ERR_SUCCESS)
        yield mqtt_client


@pytest.fixture(autouse=True)
def _fresh_warnings() -> Iterator[None]:
    """The SDK warns once per name and kind of problem in a process: each test
    starts with none given yet."""
    cw_mqtt._WARNED.clear()
    yield
    cw_mqtt._WARNED.clear()


@contextmanager
def _no_warning() -> Iterator[None]:
    """A block in which a ``ValueNotStoredWarning`` fails the test."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueNotStoredWarning)
        yield


def _client(**kwargs: Any) -> CyberwaveMQTTClient:
    client = CyberwaveMQTTClient(
        mqtt_broker="localhost",
        mqtt_port=1883,
        mqtt_username="user",
        api_key="api_key_secret",
        auto_connect=False,
        client_id="edge-driver-01",
        **kwargs,
    )
    client.connected = True
    return client


def _sent(mqtt_client: MagicMock) -> list[tuple[str, dict[str, Any]]]:
    return [
        (call.args[0], json.loads(call.args[1]))
        for call in mqtt_client.publish.call_args_list
    ]


# -- publish_values: the bag --------------------------------------------------------


def test_sensors_and_channels_go_in_one_flat_bag(mqtt_client: MagicMock) -> None:
    client = _client()

    assert client.publish_values(
        TWIN,
        {
            "inlet_temperature": 21.5,
            "fan_speed": 1200,
            "motor_on": True,
            "state": "cooling",
            "door": {"open": False, "angle_deg": 0},
            "phases": [1, 2, 3],
        },
        timestamp=NOW,
    )

    [(topic, message)] = _sent(mqtt_client)
    assert topic == f"cyberwave/twin/{TWIN}/metrics"
    assert message == {
        "source_type": "edge",
        "timestamp": NOW,
        "metrics": {
            "inlet_temperature": 21.5,
            "fan_speed": 1200,
            "motor_on": True,
            "state": "cooling",
            "door": {"open": False, "angle_deg": 0},
            "phases": [1, 2, 3],
        },
        "session_id": "edge-driver-01",
    }


def test_a_reading_dict_is_checked_and_sent_as_a_reading(
    mqtt_client: MagicMock,
) -> None:
    _client().publish_values(
        TWIN,
        {
            "power": {"value": 410, "unit": "W"},
            "inlet": {"value": 27.1, "at": NOW - 5, "quality": "predicted"},
            "spare": {"value": 1, "unit": " "},
        },
        timestamp=NOW,
    )

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {
        # No ``at``: the message's timestamp is the reading's time.
        "power": {"value": 410, "unit": "W"},
        "inlet": {"value": 27.1, "at": NOW - 5, "quality": "predicted"},
        # An empty unit is no unit: the sensor's declared one applies.
        "spare": {"value": 1},
    }


def test_a_readings_number_or_bool_goes_as_it_is(mqtt_client: MagicMock) -> None:
    """The backend stores a reading's value whole: an int exact, a bool a bool.
    Only the explicit ``readings`` form, a sensor's, sends a float (CYB-5149).
    Equality cannot tell 1 from 1.0 or True, so the types are checked."""
    exact = 2**53 + 1
    client = _client()

    client.publish_values(
        TWIN,
        {
            "door_open": {"value": True},
            "rows": {"value": exact, "unit": "rows"},
            "ratio": {"value": 0.5},
            "line_power": 41250,
            "readings": {"inlet": 21, "door": True},
        },
        quality="derived",
        timestamp=NOW,
    )
    client.publish_readings(TWIN, {"inlet": 21, "door": True}, timestamp=NOW)

    [(_, values), (_, readings)] = _sent(mqtt_client)
    sent = values["metrics"]
    assert type(sent["door_open"]["value"]) is bool and sent["door_open"]["value"]
    assert type(sent["rows"]["value"]) is int and sent["rows"]["value"] == exact
    assert type(sent["ratio"]["value"]) is float
    # A plain number made a reading by ``at`` or ``quality`` keeps its type too.
    assert sent["line_power"] == {"value": 41250, "quality": "derived"}
    assert type(sent["line_power"]["value"]) is int
    for form in (sent["readings"], readings["metrics"]["readings"]):
        assert type(form["inlet"]["value"]) is float
    # publish_readings sends a sensor's bool as 1.0, as it always did; the
    # ``readings`` key of publish_values passes a bool through, as it did
    # before it was checked.
    assert type(sent["readings"]["door"]["value"]) is bool
    door = readings["metrics"]["readings"]["door"]["value"]
    assert type(door) is float and door == 1.0


def test_at_and_quality_fold_into_plain_numbers_only(mqtt_client: MagicMock) -> None:
    _client().publish_values(
        TWIN,
        {
            "line_power": 41250,
            "motor_on": True,
            "state": "cooling",
            "inlet": {"value": 21.0},
        },
        at=NOW - 2,
        quality="derived",
    )

    [(_, message)] = _sent(mqtt_client)
    # The data time is also the message's timestamp.
    assert message["timestamp"] == NOW - 2
    assert message["metrics"] == {
        "line_power": {"value": 41250, "at": NOW - 2, "quality": "derived"},
        "motor_on": True,
        "state": "cooling",
        "inlet": {"value": 21.0},
    }
    assert type(message["metrics"]["line_power"]["value"]) is int


def test_at_alone_or_quality_alone_folds(mqtt_client: MagicMock) -> None:
    client = _client()
    with patch("cyberwave.mqtt.time.time", return_value=NOW):
        client.publish_values(TWIN, {"n": 1.5}, quality="interpolated")
    client.publish_values(TWIN, {"n": 1.5}, at=NOW - 1)

    [(_, first), (_, second)] = _sent(mqtt_client)
    assert first["timestamp"] == NOW
    assert first["metrics"] == {"n": {"value": 1.5, "quality": "interpolated"}}
    assert second["metrics"] == {"n": {"value": 1.5, "at": NOW - 1}}


def test_an_explicit_timestamp_wins_over_at(mqtt_client: MagicMock) -> None:
    _client().publish_values(TWIN, {"n": 1}, at=NOW - 5, timestamp=NOW)

    [(_, message)] = _sent(mqtt_client)
    assert message["timestamp"] == NOW
    assert message["metrics"]["n"]["at"] == NOW - 5


def test_source_type_follows_the_mode_and_can_be_overridden(
    mqtt_client: MagicMock,
) -> None:
    _client(source_type="sim").publish_values(TWIN, {"n": 1})
    _client(source_type="sim").publish_values(TWIN, {"n": 1}, source_type="edge")
    _client().publish_values(TWIN, {"n": 1})

    assert [message["source_type"] for _, message in _sent(mqtt_client)] == [
        "sim",
        "edge",
        "edge",
    ]


@pytest.mark.parametrize(
    ("values", "kwargs", "error"),
    [
        pytest.param({}, {}, ValueError, id="empty"),
        pytest.param({"arm/gripper": 1}, {}, ValueError, id="bad-name"),
        pytest.param({"source_type": 1}, {}, ValueError, id="reserved-name"),
        pytest.param({"n": None}, {}, TypeError, id="none"),
        pytest.param({"n": float("nan")}, {}, ValueError, id="nan"),
        pytest.param({"n": {"value": None}}, {}, TypeError, id="reading-null"),
        pytest.param({"n": {"value": {1, 2}}}, {}, TypeError, id="reading-set"),
        pytest.param({"n": {"value": [object()]}}, {}, TypeError, id="not-json"),
        pytest.param({"n": {"value": float("nan")}}, {}, ValueError, id="reading-nan"),
        pytest.param({"n\ud800": 1}, {}, ValueError, id="surrogate-name"),
        pytest.param({"n": {"value": ["a\x00b"]}}, {}, ValueError, id="nul-inside"),
        pytest.param({"n": {"value": {"\ud800": 1}}}, {}, ValueError, id="surrogate"),
        pytest.param(
            {"n": {"value": "x" * (16 * 1024 - 1)}}, {}, ValueError, id="over-16-kb"
        ),
        pytest.param({"n": {"value": 1, "qualty": "x"}}, {}, ValueError, id="typo"),
        pytest.param(
            {"n": {"value": 1, "quality": "guessed"}}, {}, ValueError, id="label"
        ),
        pytest.param({"n": {"value": 1, "unit": 5}}, {}, TypeError, id="unit"),
        pytest.param({"n": {"value": 1, "at": NOW * 1000}}, {}, ValueError, id="ms"),
        pytest.param({"n": 1}, {"quality": "guessed"}, ValueError, id="quality-arg"),
        pytest.param({"n": 1}, {"at": NOW * 1000}, ValueError, id="at-arg-ms"),
        pytest.param({"n": 1}, {"at": "now"}, TypeError, id="at-arg-text"),
    ],
)
def test_values_the_backend_would_drop_are_refused(
    mqtt_client: MagicMock, values: dict[str, Any], kwargs: dict[str, Any], error: type
) -> None:
    with pytest.raises(error):
        _client().publish_values(TWIN, values, **kwargs)
    assert not mqtt_client.publish.called


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(
            {"cyberwave.sensors_off": {"value": ["inlet"]}}, id="platform-channel"
        ),
        pytest.param({"cyberwave.anything": 1}, id="under-the-prefix"),
        pytest.param({"cyberwave": 1}, id="the-prefix"),
        pytest.param({"cyberwave": {"sensors_off": ["inlet"]}}, id="nested-object"),
        pytest.param({"cyberwave": {"a": {"b": 1}}}, id="deeper-object"),
        pytest.param({"cyberwave": [1, 2]}, id="nested-list"),
        pytest.param(
            {"n": 1, "readings": {"cyberwave.sensors_off": {"value": 1}}},
            id="readings-form",
        ),
        pytest.param({"readings": {"cyberwave": {"x": 1}}}, id="readings-prefix"),
    ],
)
def test_the_platform_names_are_refused(
    mqtt_client: MagicMock, values: dict[str, Any]
) -> None:
    """Names under ``cyberwave.`` are the platform's own channels
    (``cyberwave.sensors_off``); a plain object under ``cyberwave`` would be
    split into such names."""
    with pytest.raises(ValueError, match="'cyberwave' is reserved for the platform"):
        _client().publish_values(TWIN, values)
    assert not mqtt_client.publish.called


def test_a_name_that_only_starts_like_the_prefix_is_a_channel(
    mqtt_client: MagicMock,
) -> None:
    values = {
        "cyberwave_power": 1,
        "cyberwaves": {"x": 2},
        "arm.cyberwave": 3,
        "readings": {"cyberwave_slot": 4},
    }
    _client().publish_values(TWIN, values, timestamp=NOW)

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {
        **values,
        "readings": {"cyberwave_slot": {"value": 4.0}},
    }


def test_the_readings_key_sends_each_entry_as_a_sensors_reading(
    mqtt_client: MagicMock,
) -> None:
    """``readings`` is the explicit readings form (``publish_readings``): each
    entry a reading, ``at`` its time unless it carries its own."""
    _client().publish_values(
        TWIN,
        {
            "readings": {
                "inlet": 21,
                "fan": {"value": 1200, "unit": "rpm", "at": NOW - 9},
            },
            "state": "on",
        },
        at=NOW - 5,
        timestamp=NOW,
    )

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {
        "readings": {
            "inlet": {"value": 21.0, "at": NOW - 5},
            "fan": {"value": 1200.0, "unit": "rpm", "at": NOW - 9},
        },
        "state": "on",
    }


@pytest.mark.parametrize(
    ("readings", "error"),
    [
        pytest.param(5, TypeError, id="a-number"),
        pytest.param([21.5], TypeError, id="a-list"),
        # Stored as the channels ``value`` and ``unit`` when sent unchecked.
        pytest.param({"value": 5, "unit": "C"}, TypeError, id="one-reading"),
        pytest.param({"log": {"value": "x" * (16 * 1024)}}, ValueError, id="text-over-16kb"),
        pytest.param({"tasks": {"value": [{"id": "A"}] * 2000}}, TypeError, id="list"),
        pytest.param({"inlet": float("nan")}, ValueError, id="nan"),
        pytest.param({"inlet": {"value": float("inf")}}, ValueError, id="inf"),
        pytest.param({"source_type": 1}, ValueError, id="source-type"),
        pytest.param({"s" * 121: 1}, ValueError, id="121-characters"),
        pytest.param({" ": 1}, ValueError, id="blank"),
        pytest.param({"a\x00b": 1}, ValueError, id="nul"),
        pytest.param({"inlet": {"value": 1, "qualty": "x"}}, ValueError, id="typo"),
    ],
)
def test_the_readings_key_is_checked_as_publish_readings_checks_it(
    mqtt_client: MagicMock, readings: Any, error: type
) -> None:
    """The backend reads the keys of ``readings`` as sensor ids. Sent
    unchecked, these were dropped or misfiled; they never worked, so they
    raise."""
    with pytest.raises(error):
        _client().publish_values(TWIN, {"n": 1, "readings": readings})
    assert not mqtt_client.publish.called


def test_the_readings_key_keeps_a_text_or_a_bool_as_it_was_sent(
    mqtt_client: MagicMock,
) -> None:
    """A text or a bool under ``readings`` was sent unchecked before and
    stored; it keeps working, as a reading of its own type."""
    _client().publish_values(
        TWIN,
        {"readings": {"mode": "auto", "door": True, "note": {"value": "ok", "unit": "x"}}},
        at=NOW - 5,
        timestamp=NOW,
    )

    [(_, message)] = _sent(mqtt_client)
    readings = message["metrics"]["readings"]
    assert readings == {
        "mode": {"value": "auto", "at": NOW - 5},
        "door": {"value": True, "at": NOW - 5},
        "note": {"value": "ok", "unit": "x", "at": NOW - 5},
    }
    assert type(readings["door"]["value"]) is bool


def test_the_readings_key_keeps_a_numpy_bool_a_bool(mqtt_client: MagicMock) -> None:
    """A numpy bool, as a pandas column yields it, goes as a bool, like a
    builtin one, not as the number 1.0."""
    np = pytest.importorskip("numpy")
    _client().publish_values(
        TWIN,
        {"readings": {"door": np.bool_(True), "lid": {"value": np.bool_(False)}}},
        timestamp=NOW,
    )

    [(_, message)] = _sent(mqtt_client)
    readings = message["metrics"]["readings"]
    assert readings == {"door": {"value": True}, "lid": {"value": False}}
    assert type(readings["door"]["value"]) is bool
    assert type(readings["lid"]["value"]) is bool


def test_the_callers_values_are_not_modified(mqtt_client: MagicMock) -> None:
    values = {"n": 1, "door": {"open": True}, "power": {"value": 4}}
    _client().publish_values(TWIN, values, quality="derived")
    assert values == {"n": 1, "door": {"open": True}, "power": {"value": 4}}


def test_publish_metrics_is_an_alias_of_publish_values(mqtt_client: MagicMock) -> None:
    client = _client()
    client.publish_metrics(TWIN, {"n": 1, "state": "on"}, timestamp=NOW)
    client.publish_values(TWIN, {"n": 1, "state": "on"}, timestamp=NOW)

    [(_, alias), (_, call)] = _sent(mqtt_client)
    assert alias == call


def test_publish_readings_keeps_its_explicit_wire_form(mqtt_client: MagicMock) -> None:
    _client().publish_readings(TWIN, {"inlet": 21.5}, timestamp=NOW)

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {"readings": {"inlet": {"value": 21.5, "at": NOW}}}


# -- JSON values on channels (CYB-5149) ----------------------------------------------

TASKS = [{"id": "4711", "label": "pick"}, {"id": "4712", "label": "place"}]


def test_a_readings_text_list_or_object_is_sent_whole(mqtt_client: MagicMock) -> None:
    """The reading wrapper is what tells the backend to keep the value whole;
    a plain object or list still goes as it is, for the backend to split."""
    finished = {"id": "4711", "state": "FAILED", "start": NOW - 60, "end": NOW}

    _client().publish_values(
        TWIN,
        {
            "tasks": {"value": TASKS},
            "task_finished": {"value": finished, "at": NOW - 5, "quality": "observed"},
            "log": {"value": "x" * 1000},
            "idle": {"value": []},
            "health.cpu": "CRITICAL",
            "power": {"percent": 80, "voltage": 12},
            "motor_temps": [41, 42],
        },
        timestamp=NOW,
    )

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {
        "tasks": {"value": TASKS},
        "task_finished": {"value": finished, "at": NOW - 5, "quality": "observed"},
        "log": {"value": "x" * 1000},
        "idle": {"value": []},
        "health.cpu": "CRITICAL",
        "power": {"percent": 80, "voltage": 12},
        "motor_temps": [41, 42],
    }


def test_plain_text_over_256_characters_is_sent_with_a_warning(
    mqtt_client: MagicMock,
) -> None:
    """The platform stores plain text up to 256 characters. A longer one was
    always sent, and workflows get it, so it still goes, with a warning once
    per name that names the reading form; a reading keeps it whole."""
    client = _client()
    longer = "x" * (MAX_CHANNEL_TEXT_LENGTH + 1)

    with _no_warning():
        client.publish_values(TWIN, {"state": "x" * MAX_CHANNEL_TEXT_LENGTH})
        client.publish_values(TWIN, {"state": {"value": longer}})
    with pytest.warns(ValueNotStoredWarning, match="257 characters .* reading") as got:
        assert client.publish_values(TWIN, {"state": longer})
    assert got[0].filename == __file__  # the caller's line, not the SDK's
    with _no_warning():
        client.publish_values(TWIN, {"state": longer + "y"})  # once per name
    with pytest.warns(ValueNotStoredWarning, match="'log'"):
        client.publish_values(TWIN, {"log": longer})

    assert [message["metrics"] for _, message in _sent(mqtt_client)] == [
        {"state": "x" * 256},
        {"state": {"value": longer}},
        {"state": longer},
        {"state": longer + "y"},
        {"log": longer},
    ]


def test_plain_text_with_a_nul_is_sent_with_a_warning(mqtt_client: MagicMock) -> None:
    """Vector stores the text with U+FFFD in place of each NUL."""
    with pytest.warns(ValueNotStoredWarning, match="stored with U\\+FFFD"):
        assert _client().publish_values(TWIN, {"state": "a\x00b"})

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {"state": "a\x00b"}


@pytest.mark.parametrize(
    "values",
    [
        {"state": "a\ud800b"},
        {"status": {"message": "a\udc00"}},
        {"status": {"a\ud800": 1}},
        {"codes": ["ok", "\ud800"]},
    ],
    ids=["plain", "leaf", "leaf-key", "list"],
)
def test_a_lone_surrogate_in_a_text_or_a_path_is_refused(
    mqtt_client: MagicMock, values: dict[str, Any]
) -> None:
    """Vector drops the whole message that holds one, every value in it."""
    with pytest.raises(ValueError, match="drop the whole message"):
        _client().publish_values(TWIN, {"inlet": 21.5, **values})
    assert not mqtt_client.publish.called


def test_a_nul_in_a_plain_leaf_is_sent_with_a_warning(mqtt_client: MagicMock) -> None:
    values = {"status": {"message": "a\x00b", "code": 3}}
    with pytest.warns(ValueNotStoredWarning, match="'status.message' holds a NUL"):
        assert _client().publish_values(TWIN, values)

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == values


def test_plain_leaves_the_platform_cannot_store_are_sent_with_a_warning(
    mqtt_client: MagicMock,
) -> None:
    """A plain object or list is split into one channel per leaf, as before.
    A leaf the platform cannot store is warned about, once per name and
    problem, and everything goes as it is."""
    key = "k" * 120
    values = {
        "status": {"message": "x" * 300, "code": 3},
        "deep": {key: 1},  # the leaf deep.kkk... is 125 characters
        "deeper": {key: {"a": 1}},  # the platform splits no further
        "counters": [2**64, 1],
    }

    with pytest.warns(ValueNotStoredWarning) as got:
        assert _client().publish_values(TWIN, values)

    warned = sorted(str(item.message) for item in got)
    assert len(warned) == 4
    assert "Channel 'counters': the number at 'counters.0'" in warned[0]
    assert "Channel 'deep': the value at 'deep.kkk" in warned[1]
    assert "Channel 'deeper': the value at 'deeper.kkk" in warned[2]
    assert "Channel 'status': the text at 'status.message'" in warned[3]
    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == values


def test_numpy_leaves_of_a_plain_object_or_list_go_as_builtins(
    mqtt_client: MagicMock,
) -> None:
    """``list(array)`` and numpy fields are sent as JSON numbers and bools, as a
    bare numpy number is; the caller's value is left as it was."""
    np = pytest.importorskip("numpy")
    values = {
        "ok": 1.0,
        "j": [np.float32(1.5), np.float32(2.5)],
        "p": {"a": np.int64(3), "b": np.bool_(True)},
    }

    with _no_warning():
        assert _client().publish_values(TWIN, values)

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {"ok": 1.0, "j": [1.5, 2.5], "p": {"a": 3, "b": True}}
    assert type(message["metrics"]["p"]["a"]) is int
    assert type(values["p"]["a"]) is np.int64


def test_numpy_leaves_of_a_reading_value_go_as_builtins(
    mqtt_client: MagicMock,
) -> None:
    """A reading's list or object takes numpy numbers as a plain one does; a
    numpy NaN goes as null."""
    np = pytest.importorskip("numpy")
    values = {
        "j": {"value": [np.float32(1.5), np.float32("nan")]},
        "p": {"value": {"a": np.int64(3), "b": np.bool_(True)}},
    }

    with _no_warning():
        assert _client().publish_values(TWIN, values)

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {
        "j": {"value": [1.5, None]},
        "p": {"value": {"a": 3, "b": True}},
    }
    assert type(message["metrics"]["p"]["value"]["a"]) is int
    assert type(values["p"]["value"]["a"]) is np.int64


@pytest.mark.parametrize(
    "value", [[{1, 2}], {"when": datetime(2026, 1, 1)}, {(1, 2): 3}], ids=["set", "datetime", "tuple-key"]
)
def test_a_leaf_json_cannot_carry_is_refused_before_sending(
    mqtt_client: MagicMock, value: Any
) -> None:
    """Refused here, rather than failing the whole message when it is sent."""
    with pytest.raises(TypeError, match="value must be JSON"):
        _client().publish_values(TWIN, {"ok": 1.0, "x": value})
    assert not mqtt_client.publish.called


def _circular() -> dict[str, Any]:
    value: dict[str, Any] = {"a": 1}
    value["self"] = value
    return value


def _deep(levels: int) -> list[Any]:
    value: list[Any] = [1]
    for _ in range(levels):
        value = [value]
    return value


@pytest.mark.parametrize("wrap", [False, True], ids=["plain", "reading"])
@pytest.mark.parametrize("value", [_circular(), _deep(5000)], ids=["circular", "deep"])
def test_a_circular_or_too_deep_value_is_refused_with_a_value_error(
    mqtt_client: MagicMock, value: Any, wrap: bool
) -> None:
    """A plain object or list fails as a reading's value does, not with a RecursionError."""
    sent = {"value": value} if wrap else value
    with pytest.raises(ValueError, match="nested too deeply"):
        _client().publish_values(TWIN, {"ok": 1.0, "x": sent})
    assert not mqtt_client.publish.called


def test_nulls_and_nans_in_a_plain_object_are_no_values(mqtt_client: MagicMock) -> None:
    with _no_warning():
        _client().publish_values(TWIN, {"pose": {"x": 1.0, "y": None, "z": math.nan}})

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {"pose": {"x": 1.0, "y": None, "z": None}}


def test_a_message_of_more_than_256_samples_is_sent_without_a_warning(
    mqtt_client: MagicMock,
) -> None:
    """The platform stores every sample of a message, however many it holds:
    a large plain object or list, many readings, or many channels go out as
    they are, with no warning."""
    client = _client()
    many = {f"n{n}": n for n in range(300)}

    with _no_warning():
        client.publish_values(TWIN, {"temps": list(range(300))})
        client.publish_values(TWIN, many)
        client.publish_values(TWIN, {"readings": {f"s{n}": 1 for n in range(300)}})
        client.publish_readings(OTHER_TWIN, many)

    sent = _sent(mqtt_client)
    assert len(sent) == 4
    assert len(sent[0][1]["metrics"]["temps"]) == 300
    assert len(sent[1][1]["metrics"]) == 300
    assert len(sent[3][1]["metrics"]["readings"]) == 300


def test_a_readings_value_is_capped_at_16_kb_of_compact_json(
    mqtt_client: MagicMock,
) -> None:
    """Counted as the backend counts it: the UTF-8 length of the compact JSON,
    quotes and brackets included, an "é" two bytes. Refused before sending."""
    limit = MAX_CHANNEL_VALUE_BYTES
    at_limit = {
        "text": "x" * (limit - 2),
        "accents": "é" * ((limit - 2) // 2),
        "list": ["x" * (limit - 4)],
    }
    client = _client()

    assert limit == 16 * 1024
    for name, value in at_limit.items():
        assert client.publish_values(TWIN, {name: {"value": value}})
    for name, value in {
        "text": "x" * (limit - 1),
        "accents": "é" * ((limit - 2) // 2) + "x",
        "list": ["x" * (limit - 3)],
    }.items():
        with pytest.raises(ValueError, match=f"{limit + 1} bytes of JSON"):
            client.publish_values(TWIN, {name: {"value": value}})

    assert [message["metrics"] for _, message in _sent(mqtt_client)] == [
        {name: {"value": value}} for name, value in at_limit.items()
    ]


def test_a_whole_value_is_a_copy_with_non_finite_numbers_as_null(
    mqtt_client: MagicMock,
) -> None:
    state = {"setpoints": (21.5, float("nan")), "fans": [1, float("inf")]}

    _client().publish_values(TWIN, {"state": {"value": state}})

    [(_, message)] = _sent(mqtt_client)
    assert message["metrics"] == {
        "state": {"value": {"setpoints": [21.5, None], "fans": [1, None]}}
    }
    # The caller's value is left as it was.
    assert isinstance(state["setpoints"], tuple)
    assert math.isnan(state["setpoints"][1])
    assert state["fans"] == [1, float("inf")]


@pytest.mark.parametrize(
    "reading",
    [
        pytest.param("21.5", id="text"),
        pytest.param([21.5], id="list"),
        pytest.param({"value": [21.5]}, id="reading-of-a-list"),
        pytest.param({"value": "21.5"}, id="reading-of-a-text"),
    ],
)
def test_a_sensors_reading_stays_a_number(mqtt_client: MagicMock, reading: Any) -> None:
    with pytest.raises(TypeError, match="sensor's reading is a number"):
        _client().publish_readings(TWIN, {"inlet": reading})
    assert not mqtt_client.publish.called


# -- the compatibility wrapper and the twin -----------------------------------------


def _wrapper() -> tuple[WrapperMQTTClient, MagicMock]:
    config = CyberwaveConfig(api_key="api_key_secret", mqtt_username="user")
    with patch("cyberwave.mqtt_client.BaseMQTTClient") as base_cls:
        wrapper = WrapperMQTTClient(config=config)
    return wrapper, base_cls.return_value


def test_the_wrapper_forwards_publish_values() -> None:
    wrapper, base = _wrapper()
    base.publish_values.return_value = True

    assert wrapper.publish_values(TWIN, {"n": 1}, at=NOW, quality="derived") is True
    base.publish_values.assert_called_once_with(
        TWIN, {"n": 1}, at=NOW, quality="derived", timestamp=None, source_type=None
    )


def _twin() -> tuple[Any, MagicMock]:
    from cyberwave.twin import Twin

    client = MagicMock()
    client.mqtt.connected = True
    client.mqtt.publish_values.return_value = True
    client.mqtt.publish_readings.return_value = True
    twin_data = MagicMock()
    twin_data.uuid = TWIN
    return Twin(client, twin_data), client


def test_twin_publish_sends_the_bag_for_this_twin() -> None:
    twin, client = _twin()

    assert twin.publish({"inlet_temperature": 21.5}, at=NOW, quality="observed")
    client.mqtt.publish_values.assert_called_once_with(
        TWIN, {"inlet_temperature": 21.5}, at=NOW, quality="observed"
    )


def test_twin_publish_metrics_is_an_alias_of_publish() -> None:
    twin, client = _twin()

    assert twin.publish_metrics({"cycle_count": 3})
    client.mqtt.publish_values.assert_called_once_with(
        TWIN, {"cycle_count": 3}, at=None, quality=None
    )


def test_twin_publish_connects_first() -> None:
    twin, client = _twin()
    client.mqtt.connected = False

    twin.publish({"n": 1})
    client.mqtt.connect.assert_called_once_with()


def test_twin_publish_reading_uses_the_readings_bag() -> None:
    twin, client = _twin()

    twin.publish_reading("line_power", 41250.0, unit="W", quality="derived")
    client.mqtt.publish_readings.assert_called_once_with(
        TWIN,
        {"line_power": {"value": 41250.0, "unit": "W", "quality": "derived"}},
        timestamp=None,
    )


def test_twin_sensor_helpers_call_the_twins_manager() -> None:
    twin, client = _twin()

    twin.add_sensor("probe", "temperature", unit="°C")
    twin.list_sensors()
    twin.remove_sensor("probe")

    client.twins.add_sensor.assert_called_once_with(
        TWIN, "probe", "temperature", unit="°C"
    )
    client.twins.list_sensors.assert_called_once_with(TWIN)
    client.twins.remove_sensor.assert_called_once_with(TWIN, "probe")


# -- latest values ------------------------------------------------------------------


def _transport(result: Any) -> Mock:
    api_client = Mock()
    api_client.param_serialize.return_value = ("serialized",)
    api_client.response_deserialize.return_value = SimpleNamespace(data=result)
    return api_client


def _request(api_client: Mock) -> dict[str, Any]:
    return api_client.param_serialize.call_args.kwargs


LATEST_VALUE = {
    "value": 21.5,
    "unit": "°C",
    "quality": "observed",
    "at": "2026-09-02T10:00:00Z",
    "out_of_range": False,
    "kind": "sensor",
}


def test_twin_latest_metrics_reads_the_twin_route() -> None:
    payload = {
        "twin_uuid": TWIN,
        "mode": "live",
        "values": {"inlet_temperature": LATEST_VALUE},
        "metrics": {"battery": 80},
        "channels": {},
        "last_update": None,
    }
    api_client = _transport(payload)
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    assert manager.latest_metrics(TWIN) is payload
    request = _request(api_client)
    assert (request["method"], request["resource_path"]) == (
        "GET",
        "/api/v1/twins/{uuid}/metrics/latest",
    )
    assert request["path_params"] == {"uuid": TWIN}
    assert request["query_params"] == [("mode", "live")]
    assert request["auth_settings"] == ["CustomTokenAuthentication"]


def test_twin_latest_metrics_takes_a_mode_and_a_twin_object() -> None:
    api_client = _transport({})
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    manager.latest_metrics(SimpleNamespace(uuid=TWIN), mode="simulation")
    request = _request(api_client)
    assert request["path_params"] == {"uuid": TWIN}
    assert request["query_params"] == [("mode", "simulation")]

    with pytest.raises(ValueError, match="mode must be one of live, simulation"):
        manager.latest_metrics(TWIN, mode="replay")


def test_environment_latest_metrics_reads_the_room_in_one_call() -> None:
    payload = {
        "environment_uuid": ENVIRONMENT,
        "mode": "live",
        "twins": {TWIN: {"inlet_temperature": LATEST_VALUE}},
    }
    api_client = _transport(payload)
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    assert manager.latest_metrics(ENVIRONMENT) is payload
    request = _request(api_client)
    assert (request["method"], request["resource_path"]) == (
        "GET",
        "/api/v1/environments/{uuid}/metrics/latest",
    )
    assert request["path_params"] == {"uuid": ENVIRONMENT}
    assert request["query_params"] == [("mode", "live")]


def test_environment_latest_metrics_sends_its_filters() -> None:
    api_client = _transport({})
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    manager.latest_metrics(
        ENVIRONMENT,
        mode="simulation",
        twins=[TWIN, SimpleNamespace(uuid=OTHER_TWIN)],
        names=["inlet_temperature", "fan_speed"],
        kind="sensor",
    )
    assert _request(api_client)["query_params"] == [
        ("mode", "simulation"),
        ("twin_uuid", TWIN),
        ("twin_uuid", OTHER_TWIN),
        ("name", "inlet_temperature"),
        ("name", "fan_speed"),
        ("kind", "sensor"),
    ]

    # One twin and one name need no list.
    manager.latest_metrics(ENVIRONMENT, twins=TWIN, names="fan_speed", kind="channel")
    assert _request(api_client)["query_params"] == [
        ("mode", "live"),
        ("twin_uuid", TWIN),
        ("name", "fan_speed"),
        ("kind", "channel"),
    ]


def _answer_each_request(api_client: Mock, answer: Callable[[list], Any]) -> None:
    """Answer every request with ``answer(its query parameters)``."""

    def deserialize(**_: Any) -> SimpleNamespace:
        query = api_client.param_serialize.call_args.kwargs["query_params"]
        return SimpleNamespace(data=answer(query))

    api_client.response_deserialize.side_effect = deserialize


def _requests(api_client: Mock) -> list[dict[str, Any]]:
    return [call.kwargs for call in api_client.param_serialize.call_args_list]


def _request_line_bytes(request: dict[str, Any]) -> int:
    path = request["resource_path"].replace("{uuid}", request["path_params"]["uuid"])
    return len(f"GET {path}?{urlencode(request['query_params'])} HTTP/1.1")


#: The platform refuses a longer request line (HTTP 400).
MAX_REQUEST_LINE = 4094


def test_environment_latest_metrics_asks_for_50_twins_at_a_time() -> None:
    twins = [f"8f1c2d3e-0000-4000-8000-{i:012d}" for i in range(120)]
    api_client = _transport(None)
    _answer_each_request(
        api_client,
        lambda query: {
            "environment_uuid": ENVIRONMENT,
            "mode": "live",
            "twins": {
                uuid: {"inlet_temperature": LATEST_VALUE}
                for key, uuid in query
                if key == "twin_uuid"
            },
        },
    )
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    # A twin named twice is asked for once.
    result = manager.latest_metrics(ENVIRONMENT, twins=twins + twins[:3], kind="sensor")

    asked = [
        [value for key, value in request["query_params"] if key == "twin_uuid"]
        for request in _requests(api_client)
    ]
    assert [len(run) for run in asked] == [50, 50, 20]
    assert [uuid for run in asked for uuid in run] == twins
    for request in _requests(api_client):
        assert request["query_params"][0] == ("mode", "live")
        assert request["query_params"][-1] == ("kind", "sensor")
        assert _request_line_bytes(request) <= MAX_REQUEST_LINE
    assert result["environment_uuid"] == ENVIRONMENT
    assert result["mode"] == "live"
    assert list(result["twins"]) == twins


def test_environment_latest_metrics_splits_long_name_lists_and_merges_each_twin() -> (
    None
):
    twins = [f"8f1c2d3e-0000-4000-8000-{i:012d}" for i in range(50)]
    sensors = [f"sensor_{i:02d}_inlet_temperature_c" for i in range(70)]
    channels = [f"channel_{i:02d}_fan_state_label" for i in range(10)]
    api_client = _transport(None)

    def answer(query: list) -> dict[str, Any]:
        names = [value for key, value in query if key == "name"]
        values = {
            name: {**LATEST_VALUE, "kind": "sensor" if name in sensors else "channel"}
            for name in names
        }
        return {
            "environment_uuid": ENVIRONMENT,
            "mode": "live",
            "twins": {TWIN: values} if names else {},
        }

    _answer_each_request(api_client, answer)
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    result = manager.latest_metrics(ENVIRONMENT, twins=twins, names=channels + sensors)

    assert len(_requests(api_client)) > 1
    for request in _requests(api_client):
        assert _request_line_bytes(request) <= MAX_REQUEST_LINE
    # Every name asked for once; the twin's values merged, sensors first.
    asked = [
        value
        for request in _requests(api_client)
        for key, value in request["query_params"]
        if key == "name"
    ]
    assert sorted(asked) == sorted(channels + sensors)
    assert list(result["twins"][TWIN]) == sorted(sensors) + sorted(channels)


@pytest.mark.parametrize("kwargs", [{"twins": []}, {"names": []}])
def test_environment_latest_metrics_asks_nothing_for_an_empty_list(
    kwargs: dict[str, Any],
) -> None:
    api_client = _transport({"twins": {TWIN: {"n": LATEST_VALUE}}})
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    assert manager.latest_metrics(ENVIRONMENT, **kwargs) == {
        "environment_uuid": ENVIRONMENT,
        "mode": "live",
        "twins": {},
    }
    assert not api_client.param_serialize.called


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "replay"}, "mode must be one of"),
        ({"kind": "metric"}, "kind must be one of sensor, channel"),
    ],
)
def test_environment_latest_metrics_refuses_unknown_options(
    kwargs: dict[str, Any], match: str
) -> None:
    api_client = _transport({})
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    with pytest.raises(ValueError, match=match):
        manager.latest_metrics(ENVIRONMENT, **kwargs)
    assert not api_client.param_serialize.called


# -- values at a time, and the history (CYB-5376) ---------------------------------


@pytest.mark.parametrize(
    ("at", "sent"),
    [
        (datetime(2026, 11, 3, 14, 0, tzinfo=timezone.utc), "2026-11-03T14:00:00Z"),
        # A naive time is UTC; another offset is turned into UTC.
        (datetime(2026, 11, 3, 14, 0, 0, 250000), "2026-11-03T14:00:00.250000Z"),
        (
            datetime(2026, 11, 3, 15, 0, tzinfo=timezone(timedelta(hours=1))),
            "2026-11-03T14:00:00Z",
        ),
        # Text is sent as it is.
        ("2026-11-03T15:00:00+01:00", "2026-11-03T15:00:00+01:00"),
    ],
)
def test_latest_metrics_at_a_time_sends_it_as_iso_8601(at: Any, sent: str) -> None:
    api_client = _transport({})
    environments = EnvironmentManager(SimpleNamespace(api_client=api_client))
    twins = TwinManager(SimpleNamespace(api_client=api_client))

    environments.latest_metrics(ENVIRONMENT, names="tasks", at=at)
    assert _request(api_client)["query_params"] == [
        ("mode", "live"),
        ("name", "tasks"),
        ("at", sent),
    ]
    twins.latest_metrics(TWIN, "simulation", at=at)
    assert _request(api_client)["query_params"] == [
        ("mode", "simulation"),
        ("at", sent),
    ]


def _value(name: str, value: Any, at: str) -> dict[str, Any]:
    return {
        "name": name,
        "value": value,
        "unit": "",
        "quality": "",
        "at": at,
        "kind": "channel",
    }


def _history_answers(api_client: Mock, pages: dict[Any, dict[str, Any]]) -> None:
    """Answer each history request with ``pages[its cursor]`` (None first)."""

    def answer(query: list) -> dict[str, Any]:
        cursor = dict(query).get("cursor")
        return {"twin_uuid": TWIN, "mode": "live", "previous": {}, **pages[cursor]}

    _answer_each_request(api_client, answer)


def test_metrics_history_follows_the_cursor_page_after_page() -> None:
    api_client = _transport(None)
    first = [_value("tasks", [], "2026-11-03T14:00:00Z")]
    second = [_value("tasks", [{"id": "A"}], "2026-11-03T15:00:00Z")]
    _history_answers(
        api_client,
        {
            None: {
                "items": first,
                "previous": {
                    "tasks": _value("tasks", [{"id": "Z"}], "2026-11-02T09:00:00Z")
                },
                "next_cursor": "c1",
                "has_more": True,
            },
            "c1": {"items": second, "next_cursor": None, "has_more": False},
        },
    )
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    values = manager.metrics_history(
        SimpleNamespace(uuid=TWIN),
        ["tasks", "door"],
        datetime(2026, 11, 3, tzinfo=timezone.utc),
        "2026-11-04T00:00:00Z",
        include_previous=True,
        page_size=500,
    )

    # Nothing is asked for before the values are read.
    assert not api_client.param_serialize.called
    assert [value["value"] for value in values] == [[{"id": "Z"}], [], [{"id": "A"}]]
    requests = _requests(api_client)
    assert [
        (request["method"], request["resource_path"], request["path_params"])
        for request in requests
    ] == [("GET", "/api/v1/twins/{uuid}/metrics/history", {"uuid": TWIN})] * 2
    # The previous values are asked for once, with the first page.
    assert [request["query_params"] for request in requests] == [
        [
            ("names", "tasks,door"),
            ("start", "2026-11-03T00:00:00Z"),
            ("end", "2026-11-04T00:00:00Z"),
            ("mode", "live"),
            ("limit", 500),
            ("include_previous", "true"),
        ],
        [
            ("names", "tasks,door"),
            ("start", "2026-11-03T00:00:00Z"),
            ("end", "2026-11-04T00:00:00Z"),
            ("mode", "live"),
            ("limit", 500),
            ("cursor", "c1"),
        ],
    ]


def test_metrics_history_reads_in_the_clients_mode_unless_told() -> None:
    api_client = _transport(
        {"items": [], "previous": {}, "next_cursor": None, "has_more": False}
    )
    client = SimpleNamespace(config=SimpleNamespace(runtime_mode="simulation"))
    manager = TwinManager(SimpleNamespace(api_client=api_client), client)

    list(manager.metrics_history(TWIN, "tasks", "2026-11-03", "2026-11-04"))
    assert ("mode", "simulation") in _request(api_client)["query_params"]
    assert ("limit", 1000) in _request(api_client)["query_params"]
    list(manager.metrics_history(TWIN, "tasks", "2026-11-03", "2026-11-04", mode="live"))
    assert ("mode", "live") in _request(api_client)["query_params"]


def test_metrics_history_merges_the_requests_of_many_names_by_time() -> None:
    names = [f"health.check_{index:02d}" for index in range(60)]
    api_client = _transport(None)

    def answer(query: list) -> dict[str, Any]:
        asked = dict(query)["names"].split(",")
        # Each name has one value; later names are older.
        items = [
            _value(name, "OK", f"2026-11-03T{23 - names.index(name) // 3:02d}:00:00Z")
            for name in asked
        ]
        items.sort(key=lambda item: item["at"])
        return {"items": items, "previous": {}, "next_cursor": None, "has_more": False}

    _answer_each_request(api_client, answer)
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    values = list(manager.metrics_history(TWIN, names, "2026-11-03", "2026-11-04"))

    asked = [
        dict(request["query_params"])["names"] for request in _requests(api_client)
    ]
    assert [len(run.split(",")) for run in asked] == [50, 10]
    for request in _requests(api_client):
        assert _request_line_bytes(request) <= MAX_REQUEST_LINE
    assert sorted(value["name"] for value in values) == sorted(names)
    times = [value["at"] for value in values]
    assert times == sorted(times)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"names": "a,b"}, "no comma"),
        ({"names": ["tasks", ""]}, "non-empty"),
        ({"mode": "replay"}, "mode must be one of"),
        ({"page_size": 0}, "page_size must be"),
        ({"page_size": 1001}, "page_size must be"),
        ({"page_size": True}, "page_size must be"),
    ],
)
def test_metrics_history_refuses_what_the_platform_would(
    kwargs: dict[str, Any], match: str
) -> None:
    api_client = _transport({})
    manager = TwinManager(SimpleNamespace(api_client=api_client))
    options = {"names": "tasks", **kwargs}
    names = options.pop("names")

    with pytest.raises(ValueError, match=match):
        manager.metrics_history(TWIN, names, "2026-11-03", "2026-11-04", **options)
    assert not api_client.param_serialize.called


def test_metrics_history_of_no_names_asks_nothing() -> None:
    api_client = _transport({})
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    assert list(manager.metrics_history(TWIN, [], "2026-11-03", "2026-11-04")) == []
    assert not api_client.param_serialize.called


def test_twin_metrics_history_calls_the_twins_manager() -> None:
    twin, client = _twin()
    client.twins.metrics_history.return_value = iter([])

    assert (
        twin.metrics_history("tasks", "2026-11-03", "2026-11-04", include_previous=True)
        is client.twins.metrics_history.return_value
    )
    client.twins.metrics_history.assert_called_once_with(
        TWIN,
        "tasks",
        "2026-11-03",
        "2026-11-04",
        mode=None,
        include_previous=True,
        page_size=1000,
    )
