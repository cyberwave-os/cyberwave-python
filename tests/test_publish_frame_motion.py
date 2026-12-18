"""``publish_frame_twists`` and ``publish_frame_accelerations`` against their
contracts.

They share ``publish_frame_poses``' envelope checks, which
test_publish_frame_poses.py covers; these cases cover the frame entries, the
topics and the provenance field each one names. The golden fixtures in
``common/protobuf/fixtures/mqtt/twin/v1/`` are the contracts' payloads.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from _wire_contract import load, make_client, needs, sent, through

from cyberwave.frame_states_contracts import (
    TwinFrameAccelerationsPayload,
    TwinFrameTwistsPayload,
)
from cyberwave.manifest.driver_config import (
    TWIN_FRAME_ACCELERATIONS_TOPIC_SLUG,
    TWIN_FRAME_TWISTS_TOPIC_SLUG,
)
from cyberwave.mqtt import CyberwaveMQTTClient

TWIN = "8f1c2d3e-0000-4000-8000-000000000001"
LINEAR = {"x": 0.48, "y": 0.05, "z": 0.0}
ANGULAR = {"x": 0.0, "y": 0.0, "z": 0.35}
TWIST = {"child_frame_id": "base_link", "linear": LINEAR, "angular": ANGULAR}
ACCELERATION = {
    "child_frame_id": "base_link",
    "linear_acceleration": LINEAR,
    "angular_acceleration": ANGULAR,
}
COVARIANCE = [0.0] * 36
#: The envelope arguments the publishers take, as the fixtures spell them.
ENVELOPE = (
    "source_subtype",
    "producer_instance",
    "producer_sequence",
    "workload_uuid",
    "simulation_time_s",
)


def _client(source_type: str | None = "sim") -> CyberwaveMQTTClient:
    return make_client(source_type=source_type)


def test_twists_go_on_their_own_topic_nested_as_the_contract_has_them(
    paho: MagicMock,
) -> None:
    client = _client()
    assert client.publish_frame_twists(TWIN, [TWIST]) is True

    topic, message = sent(paho)
    assert topic == TWIN_FRAME_TWISTS_TOPIC_SLUG.format(twin_uuid=TWIN)
    assert topic == f"cyberwave/twin/{TWIN}/frame_twists"
    assert message["header"]["substrate"] == "SUBSTRATE_SIM"
    assert message["header"]["frame_id"] == "environment"
    assert message["frames"] == [
        {
            "child_frame_id": "base_link",
            "twist": {"linear": LINEAR, "angular": ANGULAR},
            "twist_provenance": "POSE_PROVENANCE_GROUND_TRUTH",
        }
    ]
    assert "source_type" not in message


def test_a_twist_may_already_be_nested(paho: MagicMock) -> None:
    _client().publish_frame_twists(
        TWIN,
        [{"frame_name": "base_link", "twist": {"linear": LINEAR, "angular": ANGULAR}}],
    )
    _, message = sent(paho)
    assert message["frames"][0]["twist"] == {"linear": LINEAR, "angular": ANGULAR}


def test_accelerations_go_on_their_own_topic(paho: MagicMock) -> None:
    _client().publish_frame_accelerations(TWIN, [ACCELERATION])

    topic, message = sent(paho)
    assert topic == TWIN_FRAME_ACCELERATIONS_TOPIC_SLUG.format(twin_uuid=TWIN)
    assert topic == f"cyberwave/twin/{TWIN}/frame_accelerations"
    assert message["frames"] == [
        {
            **ACCELERATION,
            "acceleration_provenance": "POSE_PROVENANCE_GROUND_TRUTH",
        }
    ]


def test_hardware_estimates_carry_their_provenance_and_covariance(
    paho: MagicMock,
) -> None:
    _client("edge").publish_frame_twists(
        TWIN,
        [
            {**TWIST, "twist_covariance": COVARIANCE},
            {**TWIST, "twist_provenance": "gps"},
        ],
        twist_provenance="odometry",
    )
    _, message = sent(paho)
    odometry, gps = message["frames"]
    assert message["header"]["substrate"] == "SUBSTRATE_HARDWARE"
    assert odometry["twist_provenance"] == "POSE_PROVENANCE_ODOMETRY"
    assert odometry["twist_covariance"] == {"data": COVARIANCE}
    assert gps["twist_provenance"] == "POSE_PROVENANCE_GPS"
    assert "twist_covariance" not in gps


@needs("twin/v1/frame_twists.json", "twin/v1/frame_accelerations.json")
@pytest.mark.parametrize(
    ("name", "source_type", "method", "model"),
    [
        ("frame_twists.json", "sim", "publish_frame_twists", TwinFrameTwistsPayload),
        (
            "frame_accelerations.json",
            "edge",
            "publish_frame_accelerations",
            TwinFrameAccelerationsPayload,
        ),
    ],
)
def test_reproduces_the_contract_fixture(
    paho: MagicMock, name: str, source_type: str, method: str, model: Any
) -> None:
    fixture = load(f"twin/v1/{name}")
    payload = fixture["payload"]
    twin = fixture["topic"].split("/")[2]
    envelope = {key: payload[key] for key in ENVELOPE if key in payload}
    getattr(_client(source_type), method)(twin, payload["frames"], **envelope)

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert through(model, message) == through(model, payload)


@pytest.mark.parametrize(
    ("method", "frame", "match"),
    [
        (
            "publish_frame_twists",
            {**TWIST, "angular": {"x": 0.0, "y": 0.0}},
            r"angular\.z",
        ),
        (
            "publish_frame_twists",
            {k: v for k, v in TWIST.items() if k != "linear"},
            "linear",
        ),
        (
            "publish_frame_twists",
            {**TWIST, "linear": {"x": float("nan"), "y": 0.0, "z": 0.0}},
            r"linear\.x",
        ),
        ("publish_frame_twists", {**TWIST, "twist": "zero"}, "twist"),
        (
            "publish_frame_twists",
            {**TWIST, "twist_provenance": "unspecified"},
            "twist_provenance",
        ),
        (
            "publish_frame_twists",
            {**TWIST, "twist_covariance": COVARIANCE[:35]},
            "twist_covariance",
        ),
        (
            "publish_frame_accelerations",
            {**ACCELERATION, "linear_acceleration": {"x": "0.1", "y": 0, "z": 0}},
            r"linear_acceleration\.x",
        ),
        (
            "publish_frame_accelerations",
            {k: v for k, v in ACCELERATION.items() if k != "angular_acceleration"},
            "angular_acceleration",
        ),
        (
            "publish_frame_accelerations",
            {**ACCELERATION, "acceleration_covariance": [True, *COVARIANCE[1:]]},
            r"acceleration_covariance\.data\.0",
        ),
        (
            "publish_frame_accelerations",
            {**ACCELERATION, "child_frame_id": ""},
            "child_frame_id",
        ),
    ],
)
def test_refuses_a_frame_vector_would_drop(
    paho: MagicMock, method: str, frame: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        getattr(_client(), method)(TWIN, [frame])
    paho.publish.assert_not_called()


@pytest.mark.parametrize(
    ("method", "frame", "field"),
    [
        ("publish_frame_twists", TWIST, "twist_provenance"),
        ("publish_frame_accelerations", ACCELERATION, "acceleration_provenance"),
    ],
)
def test_the_provenance_rules_are_frame_poses(
    paho: MagicMock, method: str, frame: dict[str, Any], field: str
) -> None:
    hardware = _client("edge")
    with pytest.raises(ValueError, match=f"no {field}"):
        getattr(hardware, method)(TWIN, [frame])
    with pytest.raises(ValueError, match="GROUND_TRUTH"):
        getattr(hardware, method)(TWIN, [{**frame, field: "ground_truth"}])
    with pytest.raises(ValueError, match="once per provenance"):
        getattr(_client(), method)(TWIN, [frame, frame])
    # A pose's provenance field names nothing on these topics.
    with pytest.raises(ValueError, match=f"no {field}"):
        getattr(hardware, method)(TWIN, [{**frame, "pose_provenance": "odometry"}])
    with pytest.raises(ValueError, match="environment"):
        getattr(_client(), method)(TWIN, [frame], frame_id="base_link")
    paho.publish.assert_not_called()
