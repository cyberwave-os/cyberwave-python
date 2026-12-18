"""Shared checks against the golden MQTT payloads.

``common/protobuf/fixtures/mqtt/`` holds one payload per contracted topic, the
JSON the protos beside it describe. A publisher matches its fixture when it
sends the fixture's topic and the fixture's keys, each with the same JSON type.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from cyberwave.mqtt import CyberwaveMQTTClient

FIXTURES = Path(__file__).resolve().parents[3] / "common/protobuf/fixtures/mqtt"


def needs(*names: str) -> pytest.MarkDecorator:
    """Skip outside the monorepo, where ``common/protobuf`` is absent."""
    return pytest.mark.skipif(
        not all((FIXTURES / name).is_file() for name in names),
        reason="the MQTT contract lives in the monorepo's common/protobuf",
    )


def make_client(**overrides: Any) -> CyberwaveMQTTClient:
    """A connected client on a mocked broker; ``overrides`` go to its constructor."""
    client = CyberwaveMQTTClient(
        mqtt_broker="localhost",
        mqtt_port=1883,
        mqtt_username="user",
        api_key="api_key_secret",
        auto_connect=False,
        **overrides,
    )
    client.connected = True
    return client


def load(name: str) -> dict[str, Any]:
    """The fixture file: ``topic``, ``message`` and ``payload``."""
    return json.loads((FIXTURES / name).read_text())


def sent_all(paho: MagicMock) -> list[tuple[str, dict[str, Any]]]:
    """Every ``(topic, payload)`` the mocked paho client published, in order."""
    return [(c.args[0], json.loads(c.args[1])) for c in paho.publish.call_args_list]


def sent(paho: MagicMock) -> tuple[str, dict[str, Any]]:
    """The one ``(topic, payload)`` the mocked paho client published."""
    (message,) = sent_all(paho)
    return message


def json_type(value: Any) -> str:
    """The JSON type a decoded value had on the wire."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    raise TypeError(f"not a JSON value: {value!r}")


def assert_same_shape(sent: Any, golden: Any, where: str = "payload") -> None:
    """Every key sent is in ``golden``, with the same JSON type, at every depth."""
    assert json_type(sent) == json_type(golden), (
        f"{where}: sent {json_type(sent)}, the fixture has {json_type(golden)}"
    )
    if isinstance(sent, dict):
        extra = set(sent) - set(golden)
        assert not extra, f"{where}: keys not in the fixture: {sorted(extra)}"
        for key, value in sent.items():
            assert_same_shape(value, golden[key], f"{where}.{key}")
    elif isinstance(sent, list) and sent and golden:
        for index, value in enumerate(sent):
            assert_same_shape(value, golden[min(index, len(golden) - 1)], where)


def assert_matches(
    sent: dict[str, Any],
    golden: dict[str, Any],
    *,
    unsent: frozenset[str] | set[str] = frozenset(),
    stamped: frozenset[str] | set[str] = frozenset(),
) -> None:
    """``sent`` is the fixture minus the keys this publisher never sends.

    ``unsent`` are fixture keys the publisher has no argument for. ``stamped``
    are keys the publisher fills itself (the clock), so only their type is
    compared; every other value is the one the test passed in.
    """
    assert set(sent) == set(golden) - set(unsent)
    assert_same_shape(sent, golden)
    for key in set(sent) - set(stamped):
        assert sent[key] == golden[key], key


def through(model: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` through ``model``'s from_json and back through its to_json,
    without what a publisher stamps itself: the header's stamp and twin_uuid
    (optional on the wire, always sent) and the session."""
    return model.model_validate(payload).model_dump(
        mode="json",
        exclude_none=True,
        exclude={"session_id": True, "header": {"stamp", "twin_uuid"}},
    )
