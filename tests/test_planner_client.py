"""Catalog wire shapes and the typed caller's validation, without native solver I/O."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from cyberwave.planner import (
    JointConfiguration,
    PlannerClient,
    PlannerPose,
    PlannerQueryError,
    trajectory_from_payload,
)


@pytest.mark.parametrize(
    "value",
    [
        {"names": ["a", "a"], "positions": [0, 1]},
        {"names": ["a"], "positions": []},
        {"names": "a", "positions": [0]},
        {"names": ["a"], "positions": [float("nan")]},
        {"names": ["a"], "positions": [True]},
    ],
)
def test_joint_configuration_rejects_nonconforming_payload(value):
    with pytest.raises(ValueError):
        JointConfiguration.from_payload(value)


def test_pose_uses_catalog_units_and_quaternion():
    pose = PlannerPose((1, 2, 3), (0, 0, 0, 1))
    assert pose.to_payload() == {
        "position": {"x_m": 1, "y_m": 2, "z_m": 3},
        "orientation": {"x": 0, "y": 0, "z": 0, "w": 1},
    }
    assert PlannerPose.from_payload(pose.to_payload()) == pose
    with pytest.raises(ValueError, match="unit quaternion"):
        PlannerPose((1, 2, 3), (0, 0, 0, 2))


@pytest.mark.parametrize("times", [[-1], [True], [1], [0, 0], [0, 4, 2]])
def test_trajectory_rejects_nonmonotonic_or_invalid_time(times):
    payload = [
        {
            "time_from_start": {"nanos": t},
            "positions": {"names": ["a"], "positions": [0]},
        }
        for t in times
    ]
    with pytest.raises(ValueError):
        trajectory_from_payload(payload)


def test_caller_reuses_existing_mqtt_request_and_checks_identity():
    mqtt = NS(
        topic_prefix="dev/",
        client_id="caller",
        request=Mock(
            return_value={
                "capability": "motion.planner.v1",
                "block_uuid": "block",
                "frame": "left_tool",
                "function": "ik",
                "status": "succeeded",
                "result": {"names": ["left"], "positions": [0.2]},
            }
        ),
    )
    caller = PlannerClient(mqtt, "twin", "block", "left_tool")
    assert caller.ik(PlannerPose((0, 0, 0), (0, 0, 0, 1))) == JointConfiguration(
        ("left",), (0.2,)
    )
    assert (
        mqtt.request.call_args.args[0] == "dev/cyberwave/twin/twin/planner/block/query"
    )
    assert (
        mqtt.request.call_args.kwargs["response_topic"]
        == "dev/cyberwave/twin/twin/planner/caller/response"
    )
    mqtt.request.return_value["frame"] = "right_tool"
    with pytest.raises(PlannerQueryError, match="identity"):
        caller.ik(PlannerPose((0, 0, 0), (0, 0, 0, 1)))


def test_caller_rejects_wrong_request_type_before_publication():
    mqtt = NS(request=Mock())
    with pytest.raises(TypeError):
        PlannerClient(mqtt, "twin", "block", "tool").plan_joints(
            PlannerPose((0, 0, 0), (0, 0, 0, 1))
        )
    mqtt.request.assert_not_called()
