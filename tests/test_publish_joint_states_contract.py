"""``BaseEdgeNode.publish_joint_states`` against the joint_states contract.

The golden fixture ``twin/v1/joint_states.json`` in
``common/protobuf/fixtures/mqtt/`` is the contract's payload, so the SDK has to
put the same topic and the same field names and types on the wire.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from _wire_contract import assert_matches, load, needs, sent

from cyberwave.edge.base import BaseEdgeNode
from cyberwave.edge.config import EdgeNodeConfig
from cyberwave.mqtt import CyberwaveMQTTClient

JOINT_STATES = "twin/v1/joint_states.json"


class _Node(BaseEdgeNode):
    async def _setup(self) -> None: ...

    async def _subscribe_to_commands(self) -> None: ...

    async def _cleanup(self) -> None: ...

    def _build_health_status(self) -> dict[str, Any]:
        return {}


@needs(JOINT_STATES)
def test_publish_joint_states(paho: MagicMock) -> None:
    fixture = load(JOINT_STATES)
    payload = fixture["payload"]
    client = CyberwaveMQTTClient(
        mqtt_broker="localhost",
        mqtt_port=1883,
        mqtt_username="user",
        api_key="api_key_secret",
        auto_connect=False,
        client_id=payload["session_id"],
    )
    client.connected = True
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type=payload["source_type"]))
    node.client = SimpleNamespace(mqtt=client)

    node.publish_joint_states(fixture["topic"].split("/")[2], payload["joint_states"])

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, stamped={"timestamp"})
