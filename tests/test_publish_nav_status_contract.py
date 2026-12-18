"""``BaseEdgeNode.publish_nav_status`` against the navigation status contract.

The golden fixture ``twin/navigate/v1/status.json`` in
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

STATUS = "twin/navigate/v1/status.json"

# The sim's path counts and subtype; an edge node has neither.
_UNSENT = {"reached_waypoint_count", "path_waypoint_count", "source_subtype"}


class _Node(BaseEdgeNode):
    async def _setup(self) -> None: ...

    async def _subscribe_to_commands(self) -> None: ...

    async def _cleanup(self) -> None: ...

    def _build_health_status(self) -> dict[str, Any]:
        return {}


@needs(STATUS)
def test_publish_nav_status(paho: MagicMock) -> None:
    fixture = load(STATUS)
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

    node.publish_nav_status(
        fixture["topic"].split("/")[2],
        payload["action_id"],
        payload["status"],
        progress=payload["progress"],
    )

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, unsent=_UNSENT, stamped={"timestamp"})
