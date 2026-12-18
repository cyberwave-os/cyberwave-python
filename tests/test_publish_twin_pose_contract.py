"""Twin position, rotation and scale publishers against their contracts.

The golden fixtures ``twin/v1/{position,rotation,scale}.json`` in
``common/protobuf/fixtures/mqtt/`` are the contract's payloads, so the SDK has
to put the same topic and the same field names and types on the wire.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from _wire_contract import assert_matches, load, make_client, needs, sent_all

from cyberwave.edge.base import BaseEdgeNode
from cyberwave.edge.config import EdgeNodeConfig
from cyberwave.mqtt import CyberwaveMQTTClient

POSITION = "twin/v1/position.json"
ROTATION = "twin/v1/rotation.json"
SCALE = "twin/v1/scale.json"
pytestmark = needs(POSITION, ROTATION, SCALE)

# Vector reads these when present; update_twin_position/rotation take no
# argument for them (the sim's state egress sends them).
_SIM_ENVELOPE = {
    "source_subtype",
    "simulation_time_s",
    "workload_uuid",
    "stream_instance_id",
}


def _client(payload: dict[str, Any]) -> CyberwaveMQTTClient:
    return make_client(
        source_type=payload["source_type"],
        client_id=payload["session_id"],
        announce_twin_sessions=False,
    )


def _twin(fixture: dict[str, Any]) -> str:
    return fixture["topic"].split("/")[2]


def test_update_twin_position(paho: MagicMock) -> None:
    fixture = load(POSITION)
    payload = fixture["payload"]
    _client(payload).update_twin_position(_twin(fixture), payload["position"])

    ((topic, message),) = sent_all(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, unsent=_SIM_ENVELOPE, stamped={"timestamp"})


def test_update_twin_rotation(paho: MagicMock) -> None:
    fixture = load(ROTATION)
    payload = fixture["payload"]
    _client(payload).update_twin_rotation(_twin(fixture), payload["rotation"])

    ((topic, message),) = sent_all(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, unsent=_SIM_ENVELOPE, stamped={"timestamp"})


def test_update_twin_scale(paho: MagicMock) -> None:
    fixture = load(SCALE)
    payload = fixture["payload"]
    _client(payload).update_twin_scale(_twin(fixture), payload["scale"])

    ((topic, message),) = sent_all(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, stamped={"timestamp"})


class _Node(BaseEdgeNode):
    async def _setup(self) -> None: ...

    async def _subscribe_to_commands(self) -> None: ...

    async def _cleanup(self) -> None: ...

    def _build_health_status(self) -> dict[str, Any]:
        return {}


def test_edge_node_publish_position(paho: MagicMock) -> None:
    position = load(POSITION)
    rotation = load(ROTATION)
    payload = position["payload"]
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type="sim"))
    node.client = SimpleNamespace(mqtt=_client(payload))

    node.publish_position(
        _twin(position), payload["position"], rotation["payload"]["rotation"]
    )

    # No ``type`` either: the edge node's copy predates it.
    unsent = _SIM_ENVELOPE | {"type"}
    (sent_position, sent_rotation) = sent_all(paho)
    assert sent_position[0] == position["topic"]
    assert_matches(sent_position[1], payload, unsent=unsent, stamped={"timestamp"})
    assert sent_rotation[0] == rotation["topic"]
    assert_matches(
        sent_rotation[1], rotation["payload"], unsent=unsent, stamped={"timestamp"}
    )


def test_edge_node_publishes_with_an_unknown_configured_source_type(
    paho: MagicMock,
) -> None:
    # SOURCE_TYPE comes straight from the environment; a value outside the
    # vocabulary is stamped "edge" (as on the node's heartbeat) instead of
    # failing model validation and silencing every pose and joint publish.
    position = load(POSITION)
    payload = position["payload"]
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type="edge-node"))
    node.client = SimpleNamespace(mqtt=_client(payload))

    node.publish_position(_twin(position), payload["position"])
    node.publish_joint_states(_twin(position), {"joint_1": 0.5})

    sent = sent_all(paho)
    assert [message["source_type"] for _topic, message in sent] == ["edge", "edge"]


@pytest.mark.parametrize("publish", ["position", "joint_states"])
def test_edge_node_rejects_an_unknown_explicit_source_type(
    paho: MagicMock, publish: str
) -> None:
    # An explicit argument is code, not configuration: a typo there raises
    # instead of being relabelled "edge" the way the env value is.
    position = load(POSITION)
    payload = position["payload"]
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type="edge"))
    node.client = SimpleNamespace(mqtt=_client(payload))
    twin = _twin(position)

    with pytest.raises(ValidationError):
        if publish == "position":
            node.publish_position(twin, payload["position"], source_type="simm")
        else:
            node.publish_joint_states(twin, {"joint_1": 0.5}, source_type="simm")
    assert sent_all(paho) == []
