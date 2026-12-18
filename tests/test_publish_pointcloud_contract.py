"""``publish_pointcloud`` against the colored point-cloud contract.

The golden fixture ``twin/v1/pointcloud_colored.json`` in
``common/protobuf/fixtures/mqtt/`` is ``PointCloudPayload``'s payload, so the
SDK has to put the same topic and the same field names and types on the wire.
"""

from __future__ import annotations

import base64
from unittest.mock import MagicMock

import numpy as np
from _wire_contract import assert_matches, load, needs, sent_all

from cyberwave.mqtt import CyberwaveMQTTClient

COLORED = "twin/v1/pointcloud_colored.json"
pytestmark = needs(COLORED)

# The backend's fusion names the environment, the day and the optical frame;
# the SDK does not.
_BACKEND_ONLY = {"environment_uuid", "date", "frame"}


def test_publish_pointcloud_sends_the_colored_cloud(paho: MagicMock) -> None:
    fixture = load(COLORED)
    payload = fixture["payload"]
    client = CyberwaveMQTTClient(
        mqtt_broker="localhost",
        mqtt_port=1883,
        mqtt_username="user",
        api_key="api_key_secret",
        auto_connect=False,
        client_id=payload["session_id"],
        source_type=payload["source_type"],
    )
    client.connected = True
    points = np.frombuffer(base64.b64decode(payload["data"]), dtype="<f4").reshape(
        payload["rows"], payload["cols"]
    )

    client.publish_pointcloud(
        payload["twin_uuid"],
        points,
        payload["timestamp"],
        sensor_id=payload["sensor_id"],
        camera_pose=payload["camera_pose"],
    )

    # The first publish for a twin also announces it on its telemetry topic.
    (message,) = [m for topic, m in sent_all(paho) if topic == fixture["topic"]]
    assert_matches(message, payload, unsent=_BACKEND_ONLY)
