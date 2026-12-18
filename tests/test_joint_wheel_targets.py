"""``joints.set`` refuses a target angle for a wheel (``capabilities.wheel_joints``).

A wheel is driven by speed. The simulator ignores a position target on it, so a
wheel angle sent from the SDK used to do nothing and say nothing.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cyberwave.twin.capabilities import joints as _joints
from cyberwave.twin.classes import JointTwin, LocomoteJointTwin

_JOINTS = ["arm_joint", "left_wheel", "right_wheel"]
_LOCOMOTION_CATALOG = ["move_forward", "move_backward", "turn_left", "turn_right", "stop"]


def _wheeled_twin(
    capabilities: dict | None = None,
    commands: list[str] | None = None,
    twin_class: type[JointTwin] = LocomoteJointTwin,
) -> JointTwin:
    client = SimpleNamespace(
        mqtt=MagicMock(),
        assets=MagicMock(),
        config=SimpleNamespace(runtime_mode="live", topic_prefix="", source_type="tele"),
        twins=SimpleNamespace(api=None),
    )
    data = SimpleNamespace(
        uuid="base-1",
        name="Base",
        asset_uuid="asset-1",
        capabilities=(
            capabilities
            if capabilities is not None
            else {"has_joints": True, "wheel_joints": ["left_wheel", "right_wheel"]}
        ),
        mqtt_command_schema={
            "topics": {"cyberwave/joint/{twin_uuid}/update": {}},
            "commands": {
                "supported": commands if commands is not None else _LOCOMOTION_CATALOG
            },
        },
    )
    return twin_class(client, data)


def _set(twin: JointTwin, *args, **kwargs) -> None:
    with patch.object(_joints, "controllable_joint_names", return_value=_JOINTS):
        with patch.object(twin, "_prepare_outbound_command"):
            twin.joints.set(*args, **kwargs)


def test_wheel_only_target_angle_raises_and_publishes_nothing() -> None:
    twin = _wheeled_twin()
    with pytest.raises(ValueError, match=r"move_forward\(\) or turn_left\(\)"):
        _set(twin, {"left_wheel": 0.5})
    assert twin._outbound_log == []


def test_advice_names_the_catalog_drive_command() -> None:
    # The Husky A200's driver takes cmd_vel, not move_forward.
    twin = _wheeled_twin(commands=["cmd_vel", "get_status"])
    with pytest.raises(ValueError) as exc:
        _set(twin, {"left_wheel": 0.5})
    message = str(exc.value)
    assert "twin.commands.cmd_vel(...)" in message
    assert "move_forward" not in message
    assert "get_status" not in message


def test_advice_leaves_out_commands_that_do_not_drive_the_base() -> None:
    twin = _wheeled_twin(commands=["calibrate", "cmd_vel", "set_pose", "stop", "takeoff"])
    with pytest.raises(ValueError) as exc:
        _set(twin, {"left_wheel": 0.5})
    message = str(exc.value)
    assert message.endswith("Drive the base with its catalog command: twin.commands.cmd_vel(...).")


def test_advice_in_simulation_keeps_the_source_type() -> None:
    # The simulator drives any mobile base with the standard commands.
    twin = _wheeled_twin(commands=["cmd_vel", "get_status"])
    with pytest.raises(ValueError, match=r"move_forward\(source_type='sim'\)"):
        _set(twin, {"left_wheel": 0.5}, source_type="sim")


def test_advice_without_a_drive_command_points_to_simulation() -> None:
    twin = _wheeled_twin(commands=["get_status"])
    with pytest.raises(ValueError, match="no drive command"):
        _set(twin, {"left_wheel": 0.5})


def test_advice_on_a_twin_without_move_forward_offers_no_call() -> None:
    twin = _wheeled_twin(commands=["get_status"], twin_class=JointTwin)
    with pytest.raises(ValueError) as exc:
        _set(twin, {"left_wheel": 0.5})
    assert str(exc.value).endswith("Its command catalog has no drive command.")


def test_single_wheel_shortcut_raises() -> None:
    twin = _wheeled_twin()
    with pytest.raises(ValueError, match="right_wheel"):
        _set(twin, "right_wheel", 0.5)
    assert twin._outbound_log == []


def test_mixed_target_drops_the_wheels_with_a_warning() -> None:
    twin = _wheeled_twin(commands=["cmd_vel"])
    with pytest.warns(UserWarning, match=r"left_wheel.*twin\.commands\.cmd_vel\(\.\.\.\)"):
        _set(twin, {"arm_joint": 0.3, "left_wheel": 0.5})
    payload = twin._outbound_log[-1].payload
    assert payload["arm_joint"] == 0.3
    assert "left_wheel" not in payload


def test_mixed_target_warning_points_at_the_caller_through_set_joints() -> None:
    twin = _wheeled_twin(commands=["cmd_vel"])
    with patch.object(_joints, "controllable_joint_names", return_value=_JOINTS):
        with patch.object(twin, "_prepare_outbound_command"):
            with pytest.warns(UserWarning, match="Ignoring target angles") as record:
                twin.set_joints({"arm_joint": 0.3, "left_wheel": 0.5})
    assert [w.filename for w in record] == [__file__]


def test_wheel_speed_is_still_published() -> None:
    twin = _wheeled_twin()
    _set(twin, {"left_wheel": 2.0}, what_data="velocity", mode="relative")
    assert twin._outbound_log[-1].payload["velocities"] == {"left_wheel": 2.0}


def test_driver_reporting_wheel_angles_is_not_blocked() -> None:
    twin = _wheeled_twin()
    _set(twin, {"left_wheel": 1.2, "right_wheel": 1.3}, source_type="edge")
    payload = twin._outbound_log[-1].payload
    assert payload["left_wheel"] == 1.2
    assert payload["right_wheel"] == 1.3


def test_twin_without_wheel_joints_is_unchanged() -> None:
    twin = _wheeled_twin({"has_joints": True})
    _set(twin, {"left_wheel": 0.5})
    assert twin._outbound_log[-1].payload["left_wheel"] == 0.5
