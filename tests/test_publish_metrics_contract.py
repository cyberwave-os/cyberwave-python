"""``publish_metric``, ``publish_metrics`` and ``publish_readings`` against their contracts.

The golden fixtures ``twin/metrics/v1/channel.json`` and ``twin/v1/metrics.json``
in ``common/protobuf/fixtures/mqtt/`` are the contracts' payloads, so the SDK
has to put the same topic and the same field names and types on the wire.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from _wire_contract import (
    assert_matches,
    assert_same_shape,
    load,
    make_client,
    needs,
    sent,
)

CHANNEL = "twin/metrics/v1/channel.json"
BAG = "twin/v1/metrics.json"
pytestmark = needs(CHANNEL, BAG)


def _twin(fixture: dict[str, Any]) -> str:
    return fixture["topic"].split("/")[2]


def test_publish_metric_sends_one_channel(paho: MagicMock) -> None:
    fixture = load(CHANNEL)
    payload = fixture["payload"]
    make_client(client_id=payload["session_id"]).publish_metric(
        _twin(fixture),
        "arm.gripper",
        payload["value"],
        timestamp=payload["timestamp"],
        source_type=payload["source_type"],
    )

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload)


def test_publish_metrics_sends_the_bag(paho: MagicMock) -> None:
    fixture = load(BAG)
    payload = fixture["payload"]
    # ``readings`` is publish_readings' key, sent in a message of its own.
    channels = {k: v for k, v in payload["metrics"].items() if k != "readings"}
    make_client(client_id=payload["session_id"]).publish_metrics(
        _twin(fixture),
        channels,
        timestamp=payload["timestamp"],
        source_type=payload["source_type"],
    )

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, {**payload, "metrics": channels})


def _published_readings(paho: MagicMock) -> tuple[str, dict[str, Any]]:
    fixture = load(BAG)
    payload = fixture["payload"]
    make_client(client_id=payload["session_id"]).publish_readings(
        _twin(fixture),
        payload["metrics"]["readings"],
        timestamp=payload["timestamp"],
        source_type=payload["source_type"],
    )
    return sent(paho)


def test_publish_readings_sends_the_readings_bag(paho: MagicMock) -> None:
    fixture = load(BAG)
    payload = fixture["payload"]
    readings = payload["metrics"]["readings"]
    topic, message = _published_readings(paho)

    assert topic == fixture["topic"]
    assert set(message) == set(payload)
    assert message["source_type"] == payload["source_type"]
    assert message["timestamp"] == payload["timestamp"]
    assert message["session_id"] == payload["session_id"]
    assert set(message["metrics"]) == {"readings"}
    assert set(message["metrics"]["readings"]) == set(readings)
    # The {value, unit, at} slot goes out as given.
    assert message["metrics"]["readings"]["temp_probe"] == readings["temp_probe"]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "publish_readings never sends a bare-number slot: the fixture's "
        "metrics.readings.value is the number 21.5, the SDK sends "
        '{"value": 21.5, "at": 1788433200.25} (the message timestamp as at)'
    ),
)
def test_a_bare_number_reading_stays_a_number(paho: MagicMock) -> None:
    payload = load(BAG)["payload"]
    _, message = _published_readings(paho)
    assert_same_shape(message["metrics"]["readings"], payload["metrics"]["readings"])
