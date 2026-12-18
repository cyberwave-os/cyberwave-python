"""The edge heartbeat publishers against the edge_health contract.

The golden fixture ``twin/v1/edge_health.json`` in
``common/protobuf/fixtures/mqtt/`` is the contract's payload, so the SDK has to
put the same topic and the same field names and types on the wire.
``test_edge_health_wire_fixtures.py`` pins the SDK's own copies of the stream
fields; this checks the whole message against the contract.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from _wire_contract import (
    assert_matches,
    assert_same_shape,
    load,
    make_client,
    needs,
    sent,
)

from cyberwave.edge.base import BaseEdgeNode
from cyberwave.edge.config import EdgeNodeConfig
from cyberwave.edge.health import EdgeHealthCheck

EDGE_HEALTH = "twin/v1/edge_health.json"
pytestmark = needs(EDGE_HEALTH)

# What the edge-core bootstrap publisher adds through host_metrics_provider.
_HOST_METRICS = {
    "host_memory_percent",
    "host_memory_available_mb",
    "cpu_temp_c",
    "host_cpu_percent",
    "host_disk_percent",
    "consecutive_critical",
    "watchdog_layers",
}
# What a driver reports about its streams.
_DRIVER_HEALTH = {"streams", "stream_count", "healthy_streams", "camera_config"}


def test_edge_health_check_heartbeat(paho: MagicMock) -> None:
    fixture = load(EDGE_HEALTH)
    payload = fixture["payload"]
    ((stream_id, stream),) = payload["streams"].items()
    checker = EdgeHealthCheck(
        mqtt_client=make_client(client_id=payload["session_id"]),
        twin_uuids=[payload["twin_uuid"]],
        edge_id=payload["edge_id"],
        host_metrics_provider=lambda: {k: payload[k] for k in _HOST_METRICS},
        source_type=payload["source_type"],
    )
    checker.register_stream_config(stream_id, stream["stream_config"])
    checker.update_frame_count()

    checker._publish_once()

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, stamped={"timestamp", "uptime_seconds", "streams"})
    # Live counters differ in value; the keys and types may not.
    assert set(message["streams"]) == {stream_id}
    sent_stream = message["streams"][stream_id]
    assert set(sent_stream) == set(stream)
    assert_same_shape(sent_stream, stream, f"payload.streams.{stream_id}")
    assert sent_stream["camera_id"] == stream["camera_id"]
    assert sent_stream["stream_config"] == stream["stream_config"]


class _Node(BaseEdgeNode):
    async def _setup(self) -> None: ...

    async def _subscribe_to_commands(self) -> None: ...

    async def _cleanup(self) -> None: ...

    def _build_health_status(self) -> dict[str, Any]:
        return {}


def test_edge_node_publish_health(paho: MagicMock) -> None:
    fixture = load(EDGE_HEALTH)
    payload = fixture["payload"]
    node = _Node(
        EdgeNodeConfig(edge_uuid=payload["edge_id"], source_type=payload["source_type"])
    )
    node.client = SimpleNamespace(mqtt=make_client(client_id=payload["session_id"]))

    node.publish_health(payload["twin_uuid"], {k: payload[k] for k in _DRIVER_HEALTH})

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(
        message,
        payload,
        unsent=_HOST_METRICS,
        stamped={"timestamp", "uptime_seconds"},
    )
