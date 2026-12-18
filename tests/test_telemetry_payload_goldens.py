"""Golden wire payloads for the SDK's telemetry publishers.

Each expected payload below was captured from the hand-built dicts the
publishers sent before they were switched to the cyberwave-contracts models in
``cyberwave/telemetry_payloads_contracts.py``. The switch must not change the
wire: the same topics, keys and values, and the same JSON types (an ``int``
stays an ``int`` and a ``bool`` stays a ``bool``). The comparison re-encodes
both sides with sorted keys, so ``1`` against ``1.0`` fails. Key order is not
compared.

The one change the models make: an int given for a float field is sent as a
float (``2`` becomes ``2.0``). JSON readers treat the two as the same number;
the entries it touches say so.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from _wire_contract import make_client, sent_all

from cyberwave.edge.base import BaseEdgeNode
from cyberwave.edge.config import EdgeNodeConfig
from cyberwave.mqtt import CyberwaveMQTTClient

TWIN = "8f1c2d3e-0000-4000-8000-000000000001"
CAMERA = "8f1c2d3e-0000-4000-8000-0000000000c1"
NOW = 1788433200.25
SESSION = "cw-sdk-5f2a9c"


class _Node(BaseEdgeNode):
    async def _setup(self) -> None: ...

    async def _subscribe_to_commands(self) -> None: ...

    async def _cleanup(self) -> None: ...

    def _build_health_status(self) -> dict[str, Any]:
        return {}


def _node(client: CyberwaveMQTTClient, source_type: str = "edge") -> _Node:
    node = _Node(EdgeNodeConfig(edge_uuid="edge-1", source_type=source_type))
    node.client = SimpleNamespace(mqtt=client)  # type: ignore[assignment]
    node._start_time = NOW - 12.5
    return node


def _initial_observation(c: CyberwaveMQTTClient) -> None:
    c.twin_uuids_with_telemetry_start.append(TWIN)
    c.publish_initial_observation(TWIN, {"edge_leader": {"_1": 0.5}}, fps=15.0)


_CameraPose = {
    "position": [0.0, 0.0, 1.0],
    "rotation": [1.0, 0.0, 0.0, 0.0],
    "frame": "world",
}

# name -> the call under test. Every call gets a fresh client.
CALLS: dict[str, Callable[[CyberwaveMQTTClient], Any]] = {
    "connected": lambda c: c.publish_connected(TWIN),
    "disconnected": lambda c: c.publish_disconnected(TWIN),
    "telemetry_start": lambda c: c._publish_telemetry_start_message(
        TWIN,
        {
            "fps": 30,
            "observations": {"edge_leader": {"_1": 0.5}},
            "camera_participants": [{"twin_uuid": CAMERA, "sensor_id": "wrist"}],
        },
    ),
    "telemetry_start_bare": lambda c: c._publish_telemetry_start_message(TWIN),
    "telemetry_end_sensor": lambda c: c.publish_telemetry_end(
        TWIN, sensor="wrist", stream_source="sim", stream_instance_id="sim-7f3a"
    ),
    "telemetry_cut": lambda c: c.publish_telemetry_cut(TWIN, source_type="edge"),
    "recording_start": lambda c: c.publish_recording_boundary(
        TWIN,
        "start",
        stream_source="sim",
        stream_instance_id="sim-7f3a",
        observations={"sim": {"_1": 0.5}},
    ),
    "recording_end": lambda c: c.publish_recording_boundary(
        TWIN, "end", stream_source="sim", stream_instance_id="sim-7f3a"
    ),
    "position": lambda c: c.update_twin_position(
        TWIN, {"x": 1.25, "y": -0.5, "z": 0.0}
    ),
    "rotation": lambda c: c.update_twin_rotation(
        TWIN, {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}
    ),
    "scale": lambda c: c.update_twin_scale(TWIN, {"x": 1.0, "y": 2.0, "z": 1.0}),
    "metric": lambda c: c.publish_metric(TWIN, "arm.gripper", 0.42),
    "metric_int": lambda c: c.publish_metric(TWIN, "cycles", 1024),
    "metric_bool": lambda c: c.publish_metric(TWIN, "charging", False),
    "metric_str": lambda c: c.publish_metric(TWIN, "mode", "auto"),
    "metrics": lambda c: c.publish_metrics(
        TWIN, {"battery": 78.5, "cycles": 1024, "charging": False, "mode": "auto"}
    ),
    "readings": lambda c: c.publish_readings(
        TWIN,
        {
            "value": 21.5,
            "temp_probe": {"value": 36.6, "unit": "degC", "at": 1788433200.0},
            "blank_unit": {"value": 3, "unit": " "},
        },
    ),
    "gps": lambda c: c.update_twin_gps(
        TWIN,
        45.4642,
        9.19,
        132.5,
        satellite_count=14,
        signal_level=5,
        compass_heading=87.5,
        horizontal_accuracy=0.8,
        vertical_accuracy=1.4,
        fix_type="3d",
    ),
    "gps_bare": lambda c: c.update_twin_gps(TWIN, 45.4642, 9.19),
    "joint_state": lambda c: c.update_joint_state(
        TWIN, "shoulder_pan_joint", position=1.57, velocity=0.1, acceleration=0.0
    ),
    "joints_flat": lambda c: c.update_joints_state(TWIN, {"_1": 0.5, "_2": 0.3}),
    "joints_aggregated": lambda c: c.update_joints_state(
        TWIN,
        {"_1": 0.5, "_2": 0.3},
        source_type="sim",
        velocities={"_1": 0.0, "_2": 0.01},
        efforts={"_1": 1.2, "_2": 0.8},
        accelerations={"_1": 0.0, "_2": 0.0},
        timestamp=NOW,
        source_subtype="mujoco",
        workload_uuid="c25a1938-16fa-47e7-b941-5792d375bd3d",
        session_id="sim-7f3a",
        stream_instance_id="sim-7f3a",
        camera_frame_counters={
            "wrist-rgb": {"frame_count": 1234, "sensor_id": "wrist"}
        },
        applied_position_targets={"_1": 0.5, "_2": 0.31},
    ),
    "joints_targets": lambda c: c.update_joints_state(
        TWIN, {"_1": 0.5}, source_type="tele", velocities={"_1": 0.1}, as_targets=True
    ),
    "initial_observation": _initial_observation,
    "depth": lambda c: c.publish_depth_frame(
        TWIN, {"depth": "AAAA", "width": 2, "height": 1, "encoding": "16UC1"}
    ),
    "pointcloud": lambda c: c.publish_pointcloud(
        TWIN,
        np.array([[0.3, 0.1, 0.1], [1.3, -0.2, 0.2]], dtype=np.float32),
        NOW,
        sensor_id="front_depth",
        camera_pose=_CameraPose,
    ),
    "edge_position": lambda c: _node(c).publish_position(
        TWIN, {"x": 1.0, "y": 2, "z": 0.5}, rotation={"w": 1.0, "x": 0, "y": 0, "z": 0}
    ),
    "edge_joint_states": lambda c: _node(c, "sim").publish_joint_states(
        TWIN, {"_1": 0.5, "_2": 1}
    ),
    "edge_nav_status": lambda c: _node(c).publish_nav_status(
        TWIN, "act-1", "running", message="on the way", progress=42
    ),
    "edge_nav_status_tele": lambda c: _node(c, "tele").publish_nav_status(
        TWIN, "act-1", "completed"
    ),
    "edge_health": lambda c: _node(c, "edge_follower").publish_health(
        TWIN, {"streams": {"wrist": {"fps": 30}}, "stream_count": 1, "status": "ok"}
    ),
}


def capture(name: str) -> list[list[Any]]:
    """``[topic, payload]`` for every message ``CALLS[name]`` publishes."""
    with (
        patch("cyberwave.mqtt.mqtt.Client") as client_cls,
        patch("time.time", return_value=NOW),
        patch("cyberwave.utils.source_time.local_clock_id", return_value=None),
    ):
        paho: MagicMock = client_cls.return_value
        paho.publish.return_value = MagicMock(rc=0)
        CALLS[name](make_client(client_id=SESSION, announce_twin_sessions=False))
        return [[topic, payload] for topic, payload in sent_all(paho)]


def _canonical(messages: Any) -> str:
    return json.dumps(messages, sort_keys=True)


EXPECTED: dict[str, list[list[Any]]] = {
    "connected": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "connected",
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "disconnected": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "disconnected",
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "telemetry_start": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "telemetry_start",
                "timestamp": 1788433200.25,
                "fps": 30,
                "observations": {"edge_leader": {"_1": 0.5}},
                "camera_participants": [
                    {
                        "twin_uuid": "8f1c2d3e-0000-4000-8000-0000000000c1",
                        "sensor_id": "wrist",
                    }
                ],
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "telemetry_start_bare": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "telemetry_start",
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "telemetry_end_sensor": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "telemetry_end",
                "timestamp": 1788433200.25,
                "sensor": "wrist",
                "stream_source": "sim",
                "stream_instance_id": "sim-7f3a",
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "telemetry_cut": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "telemetry_end",
                "timestamp": 1788433200.25,
                "sender": "workflow",
                "source_subtype": "node_recorder",
                "recording_boundary": True,
                "source_type": "edge",
                "session_id": "cw-sdk-5f2a9c",
            },
        ],
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "telemetry_start",
                "timestamp": 1788433200.251,
                "sender": "workflow",
                "source_subtype": "node_recorder",
                "recording_boundary": True,
                "source_type": "edge",
                "session_id": "cw-sdk-5f2a9c",
            },
        ],
    ],
    "recording_start": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "telemetry_start",
                "timestamp": 1788433200.25,
                "recording_boundary": True,
                "stream_source": "sim",
                "stream_instance_id": "sim-7f3a",
                "source_type": "edge",
                "observations": {"sim": {"_1": 0.5}},
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "recording_end": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "telemetry_end",
                "timestamp": 1788433200.25,
                "recording_boundary": True,
                "stream_source": "sim",
                "stream_instance_id": "sim-7f3a",
                "source_type": "edge",
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "position": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/position",
            {
                "source_type": "edge",
                "type": "position",
                "position": {"x": 1.25, "y": -0.5, "z": 0.0},
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "rotation": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/rotation",
            {
                "source_type": "edge",
                "type": "rotation",
                "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "scale": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/scale",
            {
                "source_type": "edge",
                "type": "scale",
                "scale": {"x": 1.0, "y": 2.0, "z": 1.0},
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "metric": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/metrics/arm/gripper",
            {
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "value": 0.42,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "metric_int": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/metrics/cycles",
            {
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "value": 1024,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "metric_bool": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/metrics/charging",
            {
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "value": False,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "metric_str": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/metrics/mode",
            {
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "value": "auto",
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "metrics": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/metrics",
            {
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "metrics": {
                    "battery": 78.5,
                    "cycles": 1024,
                    "charging": False,
                    "mode": "auto",
                },
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "readings": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/metrics",
            {
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "metrics": {
                    "readings": {
                        "value": {"value": 21.5, "at": 1788433200.25},
                        "temp_probe": {
                            "value": 36.6,
                            "at": 1788433200.0,
                            "unit": "degC",
                        },
                        "blank_unit": {"value": 3.0, "at": 1788433200.25},
                    }
                },
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "gps": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/gps",
            {
                "source_type": "edge",
                "latitude": 45.4642,
                "longitude": 9.19,
                "altitude": 132.5,
                "timestamp": 1788433200.25,
                "satellite_count": 14,
                "signal_level": 5,
                "compass_heading": 87.5,
                "horizontal_accuracy": 0.8,
                "vertical_accuracy": 1.4,
                "fix_type": "3d",
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "gps_bare": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/gps",
            {
                "source_type": "edge",
                "latitude": 45.4642,
                "longitude": 9.19,
                # No altitude given, none sent: absent is not zero.
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "joint_state": [
        [
            "cyberwave/joint/8f1c2d3e-0000-4000-8000-000000000001/update",
            {
                "source_type": "edge",
                "type": "joint_state",
                "joint_name": "shoulder_pan_joint",
                "joint_state": {"position": 1.57, "velocity": 0.1, "acceleration": 0.0},
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "joints_flat": [
        [
            "cyberwave/joint/8f1c2d3e-0000-4000-8000-000000000001/update",
            {
                "source_type": "edge",
                "_1": 0.5,
                "_2": 0.3,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "joints_aggregated": [
        [
            "cyberwave/joint/8f1c2d3e-0000-4000-8000-000000000001/update",
            {
                "source_type": "sim",
                "timestamp": 1788433200.25,
                "positions": {"_1": 0.5, "_2": 0.3},
                "velocities": {"_1": 0.0, "_2": 0.01},
                "accelerations": {"_1": 0.0, "_2": 0.0},
                "efforts": {"_1": 1.2, "_2": 0.8},
                "source_subtype": "mujoco",
                "workload_uuid": "c25a1938-16fa-47e7-b941-5792d375bd3d",
                "session_id": "sim-7f3a",
                "stream_instance_id": "sim-7f3a",
                "camera_frame_counters": {
                    "wrist-rgb": {"frame_count": 1234, "sensor_id": "wrist"}
                },
                "applied_position_targets": {"_1": 0.5, "_2": 0.31},
            },
        ]
    ],
    "joints_targets": [
        [
            "cyberwave/joint/8f1c2d3e-0000-4000-8000-000000000001/update",
            {
                "source_type": "tele",
                "timestamp": 1788433200.25,
                "target_positions": {"_1": 0.5},
                "target_velocities": {"_1": 0.1},
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "initial_observation": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/telemetry",
            {
                "type": "initial_observation",
                "observations": {"edge_leader": {"_1": 0.5}},
                "fps": 15.0,
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "depth": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/depth",
            {
                "type": "depth_data",
                "data": {"depth": "AAAA", "width": 2, "height": 1, "encoding": "16UC1"},
                "timestamp": 1788433200.25,
                "source_type": "edge",
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "pointcloud": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/pointcloud",
            {
                "type": "pointcloud",
                "data": "mpmZPs3MzD3NzMw9ZmamP83MTL7NzEw+",
                "timestamp": 1788433200.25,
                "timestamp_us": 1788433200250000,
                "twin_uuid": "8f1c2d3e-0000-4000-8000-000000000001",
                "rows": 2,
                "cols": 3,
                "point_stride": 3,
                "source_type": "edge",
                "source_subtype": "edge",
                "sensor_id": "front_depth",
                "camera_pose": {
                    "position": [0.0, 0.0, 1.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "frame": "world",
                },
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "edge_position": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/position",
            {
                # An int sent for a float field goes out as a float (was "y": 2).
                "position": {"x": 1.0, "y": 2.0, "z": 0.5},
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ],
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/rotation",
            {
                # An int sent for a float field goes out as a float (was 0).
                "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "source_type": "edge",
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ],
    ],
    "edge_joint_states": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/joint_states",
            {
                # An int sent for a float field goes out as a float (was "_2": 1).
                "joint_states": {"_1": 0.5, "_2": 1.0},
                "source_type": "sim",
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "edge_nav_status": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/navigate/status",
            {
                "action_id": "act-1",
                "status": "running",
                "timestamp": 1788433200.25,
                "source_type": "edge",
                "message": "on the way",
                # An int sent for a float field goes out as a float (was 42).
                "progress": 42.0,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "edge_nav_status_tele": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/navigate/status",
            {
                "action_id": "act-1",
                "status": "completed",
                "timestamp": 1788433200.25,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
    "edge_health": [
        [
            "cyberwave/twin/8f1c2d3e-0000-4000-8000-000000000001/edge_health",
            {
                "streams": {"wrist": {"fps": 30}},
                "stream_count": 1,
                "status": "ok",
                "type": "edge_health",
                "source_type": "edge_follower",
                "edge_id": "edge-1",
                "twin_uuid": "8f1c2d3e-0000-4000-8000-000000000001",
                "timestamp": 1788433200.25,
                "uptime_seconds": 12.5,
                "session_id": "cw-sdk-5f2a9c",
            },
        ]
    ],
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_wire_payload_is_unchanged(name: str) -> None:
    assert _canonical(capture(name)) == _canonical(EXPECTED[name])
