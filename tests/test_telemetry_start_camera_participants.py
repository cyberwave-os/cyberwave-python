"""``telemetry_start`` carries the SO101 teleoperation tool's camera records.

``publish_initial_observations`` in
``cyberwave-edge-nodes/cyberwave-edge-so101/utils/cw_teleoperate_helpers.py``
sends one ``{"twin_uuid", "sensor_id"}`` record per camera through
``publish_telemetry_start_message``. The backend reads those records by key
(``hls_sync``, ``recording_tasks``). The publisher must accept that shape and
send it unchanged; it used to reject it and the session never started.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from _wire_contract import make_client, sent_all

from cyberwave.encoding_contracts import to_json
from cyberwave.telemetry_payloads_contracts import TwinTelemetrySessionPayload

TWIN = "8f1c2d3e-0000-4000-8000-000000000001"

# What the SO101 helper builds for a wrist and a scene camera; a camera with no
# configured sensor id resolves to "default".
PARTICIPANTS = [
    {"twin_uuid": "8f1c2d3e-0000-4000-8000-0000000000c1", "sensor_id": "wrist"},
    {"twin_uuid": "8f1c2d3e-0000-4000-8000-0000000000c2", "sensor_id": "default"},
]


def test_publish_telemetry_start_message_sends_the_helper_camera_records() -> None:
    metadata = {
        "fps": 30,
        "observations": {"edge_leader": {"_1": 0.5}},
        "camera_participants": PARTICIPANTS,
    }
    with patch("cyberwave.mqtt.mqtt.Client") as client_cls:
        paho: MagicMock = client_cls.return_value
        paho.publish.return_value = MagicMock(rc=0)
        make_client().publish_telemetry_start_message(TWIN, metadata)
        messages = [payload for _topic, payload in sent_all(paho)]

    (start,) = [m for m in messages if m.get("type") == "telemetry_start"]
    assert start["camera_participants"] == PARTICIPANTS


def test_camera_records_keep_the_keys_the_backend_reads() -> None:
    payload = TwinTelemetrySessionPayload.model_validate(
        {
            "type": "telemetry_start",
            "timestamp": 1788433200.25,
            "camera_participants": [
                *PARTICIPANTS,
                {"track_id": "trk-1", "twin_uuid": "cam-3", "label": "top"},
            ],
        }
    )
    wire = to_json(payload)
    assert wire["camera_participants"] == [
        *PARTICIPANTS,
        {"track_id": "trk-1", "twin_uuid": "cam-3", "label": "top"},
    ]
