"""Typed, motion-free ``motion.planner.v1`` MQTT queries.

Shapes follow catalog commit 7174cb9932 and the workflow value codec: positions
are metres, quaternions xyzw, joint positions radians/metres, durations nanos.
The route's block UUID and exact robot frame address one provider instance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

CAPABILITY = "motion.planner.v1"
FUNCTIONS = frozenset(
    {"ik", "plan_joints", "plan_ptp", "plan_lin", "plan_collision_free"}
)


def segment(value: str) -> str:
    if not isinstance(value, str) or not value or any(c in value for c in "/+#"):
        raise ValueError("address must be one nonempty MQTT topic segment")
    return value


def query_topic(twin_uuid: str, block_uuid: str, prefix: str = "") -> str:
    return f"{prefix}cyberwave/twin/{segment(twin_uuid)}/planner/{segment(block_uuid)}/query"


def finite(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("expected a finite number")
    return float(value)


@dataclass(frozen=True)
class PlannerPose:
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if len(self.position) != 3 or len(self.orientation) != 4:
            raise ValueError(
                "pose requires three position and four quaternion components"
            )
        object.__setattr__(self, "position", tuple(finite(v) for v in self.position))
        object.__setattr__(
            self, "orientation", tuple(finite(v) for v in self.orientation)
        )
        if not math.isclose(sum(v * v for v in self.orientation), 1.0, abs_tol=1e-6):
            raise ValueError("orientation must be a unit quaternion")

    def to_payload(self) -> dict:
        return {
            "position": dict(zip(("x_m", "y_m", "z_m"), self.position)),
            "orientation": dict(zip(("x", "y", "z", "w"), self.orientation)),
        }

    @classmethod
    def from_payload(cls, value: Any) -> PlannerPose:
        return cls(
            tuple(value["position"][k] for k in ("x_m", "y_m", "z_m")),
            tuple(value["orientation"][k] for k in ("x", "y", "z", "w")),
        )


@dataclass(frozen=True)
class JointConfiguration:
    names: tuple[str, ...]
    positions: tuple[float, ...]

    def __post_init__(self) -> None:
        names = tuple(self.names)
        if (
            not names
            or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("joint names must be nonempty and unique")
        if len(names) != len(self.positions):
            raise ValueError("joint names and positions must have equal lengths")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "positions", tuple(finite(v) for v in self.positions))

    def to_payload(self) -> dict:
        return {"names": list(self.names), "positions": list(self.positions)}

    @classmethod
    def from_payload(cls, value: Any) -> JointConfiguration:
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("names"), list)
            or not isinstance(value.get("positions"), list)
        ):
            raise ValueError("joint configuration requires names and positions lists")  # noqa: TRY004
        return cls(tuple(value["names"]), tuple(value["positions"]))

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.positions))


@dataclass(frozen=True)
class TrajectoryPoint:
    time_from_start_ns: int
    positions: JointConfiguration

    def __post_init__(self) -> None:
        if (
            type(self.time_from_start_ns) is not int
            or not 0 <= self.time_from_start_ns < 2**64
        ):
            raise ValueError(
                "trajectory duration must be nonnegative integer nanoseconds"
            )

    def to_payload(self) -> dict:
        return {
            "time_from_start": {"nanos": self.time_from_start_ns},
            "positions": self.positions.to_payload(),
        }


def trajectory_from_payload(value: Any) -> tuple[TrajectoryPoint, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("trajectory must contain points")
    points = tuple(
        TrajectoryPoint(
            p["time_from_start"]["nanos"],
            JointConfiguration.from_payload(p["positions"]),
        )
        for p in value
    )
    if points[0].time_from_start_ns != 0 or any(
        a.time_from_start_ns >= b.time_from_start_ns for a, b in pairwise(points)
    ):
        raise ValueError("trajectory times must start at zero and strictly increase")
    if any(p.positions.names != points[0].positions.names for p in points):
        raise ValueError("trajectory joint ordering must be consistent")
    return points


class PlannerQueryError(RuntimeError):
    """The addressed provider refused the query without moving anything."""


class PlannerClient:
    def __init__(
        self, mqtt: Any, twin_uuid: str, block_uuid: str, robot_frame: str
    ) -> None:
        self.mqtt, self.twin_uuid, self.block_uuid = (
            mqtt,
            segment(twin_uuid),
            segment(block_uuid),
        )
        if not isinstance(robot_frame, str) or not robot_frame:
            raise ValueError("exact planner route frame is required")
        self.robot_frame = robot_frame

    def query(
        self,
        function: str,
        request: PlannerPose | JointConfiguration,
        *,
        timeout_s: float = 30,
    ) -> JointConfiguration | tuple[TrajectoryPoint, ...]:
        if function not in FUNCTIONS:
            raise ValueError("unknown planner query")
        expected = JointConfiguration if function == "plan_joints" else PlannerPose
        if not isinstance(request, expected):
            raise TypeError(f"{function} requires {expected.__name__}")
        prefix = self.mqtt.topic_prefix or ""
        response = self.mqtt.request(
            query_topic(self.twin_uuid, self.block_uuid, prefix),
            {
                "capability": CAPABILITY,
                "block_uuid": self.block_uuid,
                "frame": self.robot_frame,
                "function": function,
                "request": request.to_payload(),
            },
            response_topic=f"{prefix}cyberwave/twin/{self.twin_uuid}/planner/{segment(self.mqtt.client_id)}/response",
            timeout_s=timeout_s,
        )
        if (
            not isinstance(response, dict)
            or response.get("capability") != CAPABILITY
            or response.get("block_uuid") != self.block_uuid
            or response.get("frame") != self.robot_frame
            or response.get("function") != function
        ):
            raise PlannerQueryError("invalid planner response identity")
        if response.get("status") != "succeeded":
            raise PlannerQueryError(str(response.get("error", "planner refused query")))
        return (
            JointConfiguration.from_payload(response["result"])
            if function == "ik"
            else trajectory_from_payload(response["result"])
        )

    def ik(self, pose: PlannerPose, **kwargs: Any) -> JointConfiguration:
        return self.query("ik", pose, **kwargs)  # type: ignore[return-value]

    def plan_joints(
        self, joints: JointConfiguration, **kwargs: Any
    ) -> tuple[TrajectoryPoint, ...]:
        return self.query("plan_joints", joints, **kwargs)  # type: ignore[return-value]

    def plan_ptp(self, pose: PlannerPose, **kwargs: Any) -> tuple[TrajectoryPoint, ...]:
        return self.query("plan_ptp", pose, **kwargs)  # type: ignore[return-value]

    def plan_lin(self, pose: PlannerPose, **kwargs: Any) -> tuple[TrajectoryPoint, ...]:
        return self.query("plan_lin", pose, **kwargs)  # type: ignore[return-value]

    def plan_collision_free(
        self, pose: PlannerPose, **kwargs: Any
    ) -> tuple[TrajectoryPoint, ...]:
        return self.query("plan_collision_free", pose, **kwargs)  # type: ignore[return-value]
