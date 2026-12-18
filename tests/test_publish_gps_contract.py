"""``update_twin_gps`` and ``BaseEdgeNode.publish_gps`` against the gps contract.

The golden fixture ``twin/v1/gps.json`` in ``common/protobuf/fixtures/mqtt/``
is the contract's payload, so the SDK has to put the same topic and the same
field names and types on the wire.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from _wire_contract import assert_matches, load, make_client, needs, sent

from cyberwave.edge.base import BaseEdgeNode
from cyberwave.edge.config import EdgeNodeConfig

GPS = "twin/v1/gps.json"
pytestmark = needs(GPS)

# A gimballed-camera driver adds it; the SDK has no argument for it.
_UNSENT = {"camera_pose"}
_OPTIONAL = (
    "satellite_count",
    "signal_level",
    "compass_heading",
    "horizontal_accuracy",
    "vertical_accuracy",
    "fix_type",
)


def test_update_twin_gps(paho: MagicMock) -> None:
    fixture = load(GPS)
    payload = fixture["payload"]
    make_client(client_id=payload["session_id"]).update_twin_gps(
        fixture["topic"].split("/")[2],
        payload["latitude"],
        payload["longitude"],
        payload["altitude"],
        source_type=payload["source_type"],
        **{key: payload[key] for key in _OPTIONAL},
    )

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, unsent=_UNSENT, stamped={"timestamp"})


class _Node(BaseEdgeNode):
    async def _setup(self) -> None: ...

    async def _subscribe_to_commands(self) -> None: ...

    async def _cleanup(self) -> None: ...

    def _build_health_status(self) -> dict[str, Any]:
        return {}


def test_edge_node_publish_gps(paho: MagicMock) -> None:
    fixture = load(GPS)
    payload = fixture["payload"]
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type=payload["source_type"]))
    # The base client: ``Cyberwave.mqtt`` does not re-export update_twin_gps
    # yet (see _WRAPPER_PASSTHROUGH_EXEMPT in test_mqtt_wrapper_passthrough.py).
    node.client = SimpleNamespace(mqtt=make_client(client_id=payload["session_id"]))

    node.publish_gps(
        fixture["topic"].split("/")[2],
        payload["latitude"],
        payload["longitude"],
        payload["altitude"],
        **{key: payload[key] for key in _OPTIONAL},
    )

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload, unsent=_UNSENT, stamped={"timestamp"})


def test_update_twin_gps_leaves_out_a_missing_altitude(paho: MagicMock) -> None:
    # The contract's "absent is not zero": a fix without an altitude must not
    # be sent as 0.0.
    make_client().update_twin_gps(
        "8f1c2d3e-0000-4000-8000-000000000001", 45.07, 7.68, fix_type="3d"
    )

    _topic, message = sent(paho)
    assert "altitude" not in message


def test_edge_node_publish_gps_leaves_out_a_missing_altitude(paho: MagicMock) -> None:
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type="edge"))
    node.client = SimpleNamespace(mqtt=make_client())

    node.publish_gps("8f1c2d3e-0000-4000-8000-000000000001", 45.07, 7.68)

    _topic, message = sent(paho)
    assert "altitude" not in message


def test_edge_node_publish_gps_with_an_unknown_configured_source_type(
    paho: MagicMock,
) -> None:
    # SOURCE_TYPE comes straight from the environment; a value outside the
    # vocabulary is stamped "edge", as on the pose and heartbeat publishes.
    fixture = load(GPS)
    payload = fixture["payload"]
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type="simm"))
    node.client = SimpleNamespace(mqtt=make_client(client_id=payload["session_id"]))

    node.publish_gps(
        fixture["topic"].split("/")[2], payload["latitude"], payload["longitude"]
    )

    _topic, message = sent(paho)
    assert message["source_type"] == "edge"
