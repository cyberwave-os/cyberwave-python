# !! GENERATED — do not edit directly. Run python-sdk-gen.sh to regenerate.

"""Recorded twin-state MQTT payloads: frame poses, twists, accelerations and IMU
samples."""

from typing import Annotated, Any, ClassVar, Final, Generic, Literal, TypeVar

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

#: ``producer_sequence`` as a string: decimal digits only, as Vector records it.
_DecimalString = Annotated[str, StringConstraints(pattern=r"^-?[0-9]+$")]
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_FIXED64_MAX = 2**64 - 1


class _RecordedEnvelope(BaseModel):
    """The producer fields every recorded twin-state topic carries.

    frame_poses, frame_twists, frame_accelerations and imu put them at the top
    level of the message, and Vector reads them the same way on each: a
    message whose envelope it cannot read is dropped.
    """

    source_subtype: StrictStr | None = Field(
        default=None, description="Component that produced the message, e.g. 'mujoco'"
    )
    producer_instance: StrictStr | None = Field(
        default=None, description="Stable for one process boot; changes on restart"
    )
    producer_sequence: (
        Annotated[StrictInt, Field(ge=_INT64_MIN, le=_INT64_MAX)]
        | _DecimalString
        | None
    ) = Field(
        default=None,
        description=(
            "Monotonic counter within (producer_instance, topic), as a JSON "
            "number or a decimal string"
        ),
    )
    workload_uuid: StrictStr | None = Field(
        default=None, description="Simulation workload the message belongs to"
    )
    session_id: StrictStr | None = Field(
        default=None, description="MQTT client id of the publishing SDK session"
    )
    simulation_time_s: StrictFloat | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Simulation clock at the sample, in seconds",
    )

    @field_validator("producer_sequence")
    @classmethod
    def _int64_sequence(cls, value: int | str | None) -> int | str | None:
        if isinstance(value, str) and not _INT64_MIN <= int(value) <= _INT64_MAX:
            raise ValueError("producer_sequence must fit in an int64")
        return value


# --- frame_poses, frame_twists, frame_accelerations ---------------------------
#
# cyberwave.mqtt.twin.v1.TwinFramePosesPayload, TwinFrameTwistsPayload and
# TwinFrameAccelerationsPayload: one envelope (_FrameStatesPayload), three
# kinds of frame entry. Enum values travel as their full proto value names,
# the proto3 JSON mapping. No lowercase aliases: proto enum values are scoped
# to their package, so a `sim` alias on Substrate would collide with the one
# SourceType is planned to declare.

#: core.v1.ClockDomain.
ClockDomainName = Literal[
    "CLOCK_DOMAIN_UNSPECIFIED",
    "CLOCK_DOMAIN_REALTIME",
    "CLOCK_DOMAIN_MONOTONIC",
    "CLOCK_DOMAIN_DEVICE",
    "CLOCK_DOMAIN_FIXED_DT",
    "CLOCK_DOMAIN_DISCIPLINED",
]
#: The clock domains that count from the unix epoch (core/v1/time.proto).
EPOCH_CLOCK_DOMAINS = frozenset({"CLOCK_DOMAIN_REALTIME", "CLOCK_DOMAIN_DISCIPLINED"})

#: robot.v1.PoseProvenance, without UNSPECIFIED, which receivers reject. Adding
#: a value is a contract change: Vector's remap accepts it first.
PoseProvenanceName = Literal[
    "POSE_PROVENANCE_GROUND_TRUTH",
    "POSE_PROVENANCE_ODOMETRY",
    "POSE_PROVENANCE_VISUAL_ODOMETRY",
    "POSE_PROVENANCE_VIO",
    "POSE_PROVENANCE_SLAM",
    "POSE_PROVENANCE_LIDAR_LOCALIZATION",
    "POSE_PROVENANCE_GPS",
    "POSE_PROVENANCE_DEAD_RECKONING",
    "POSE_PROVENANCE_CHARUCO",
    "POSE_PROVENANCE_MOCAP",
    "POSE_PROVENANCE_FUSED",
]
POSE_PROVENANCE_GROUND_TRUTH: Final = "POSE_PROVENANCE_GROUND_TRUTH"

#: The substrates a frame_poses, frame_twists or frame_accelerations message
#: may report, and the legacy ``source_type`` Vector derives from each for the
#: stored row.
#: Spelled out rather than imported, because the SDK copy cannot import
#: cyberwave_contracts; the backend tests pin them to SOURCE_TYPE_SIM/_EDGE.
SOURCE_TYPE_BY_SUBSTRATE: dict[str, str] = {
    "SUBSTRATE_SIM": "sim",
    "SUBSTRATE_HARDWARE": "edge",
}

#: A fixed64 as a string: decimal digits only (range-checked below).
_Fixed64String = Annotated[str, StringConstraints(pattern=r"^[0-9]+$")]
#: A finite JSON number. StrictFloat takes an int and refuses bools and strings,
#: as Vector's ``is_float || is_integer`` does.
_Number = Annotated[StrictFloat, Field(allow_inf_nan=False)]


class FrameStatesStamp(BaseModel):
    """``core.v1.Timestamp``: when the frame states were true, and on which clock.

    Absent or null fields take their proto3 defaults (0, UNSPECIFIED, ""), as
    Vector reads them. A JSON integer past int64 is rejected, because Vector's
    JSON decoder turns it into a float; the decimal string spans fixed64.
    """

    value_nanos: (
        Annotated[StrictInt, Field(ge=0, le=_INT64_MAX)] | _Fixed64String | None
    ) = Field(
        default=None,
        description=(
            "Nanoseconds on `clock`, as a decimal string or a JSON integer. "
            "Counts from the unix epoch only for REALTIME and DISCIPLINED."
        ),
    )
    clock: ClockDomainName | None = Field(
        default=None, description="core.v1.ClockDomain value name"
    )
    clock_id: StrictStr | None = Field(
        default=None, description="Which clock: opaque, minted anew at a discontinuity"
    )

    @field_validator("value_nanos")
    @classmethod
    def _fixed64(cls, value: int | str | None) -> int | str | None:
        if isinstance(value, str) and int(value) > _FIXED64_MAX:
            raise ValueError("value_nanos must fit in a fixed64")
        return value

    @property
    def nanos(self) -> int:
        return int(self.value_nanos or 0)

    @property
    def counts_from_unix_epoch(self) -> bool:
        return self.clock in EPOCH_CLOCK_DOMAINS


class FrameStatesHeader(BaseModel):
    """``robot.v1.StateHeader`` as the frame_poses, frame_twists and
    frame_accelerations topics constrain it."""

    stamp: FrameStatesStamp | None = Field(
        default=None, description="When the frame states were true (RSC §5)"
    )
    frame_id: Literal["environment"] = Field(
        ...,
        description=(
            "Frame every pose, twist and acceleration is expressed in. Required "
            "and never defaulted (RSC §1); only 'environment' in v1."
        ),
    )
    twin_uuid: StrictStr | None = Field(
        default=None, description="When present, the twin in the topic"
    )
    substrate: Literal["SUBSTRATE_SIM", "SUBSTRATE_HARDWARE"] = Field(
        ..., description="Which plant reported the states; SCENE has none"
    )


class FrameVector3(BaseModel):
    """``geometry.v1.Vector3`` with every component required: Vector drops a
    message with a missing one rather than read it as zero."""

    x: _Number
    y: _Number
    z: _Number


class FrameOrientation(BaseModel):
    """Unit quaternion (x, y, z, w); every component is required.

    Unlike :class:`Quaternion` nothing defaults to identity: Vector drops a
    frame_poses message with a missing component, and so does this model.
    """

    x: _Number
    y: _Number
    z: _Number
    w: _Number


class FramePoseGeometry(BaseModel):
    """``geometry.v1.Pose``."""

    position: FrameVector3 = Field(..., description="Position in metres")
    orientation: FrameOrientation


class FrameCovariance6(BaseModel):
    """``geometry.v1.Covariance6``: 36 values, row-major, ordered as the field
    holding it says."""

    data: list[_Number] = Field(..., min_length=36, max_length=36)


class _FrameEntry(BaseModel):
    """What every frames entry has: the frame, and how its values were obtained."""

    child_frame_id: StrictStr = Field(
        ...,
        min_length=1,
        description="Frame name as it appears in the Universal Robot Schema",
    )

    @property
    def provenance(self) -> str:
        """The entry's provenance field, whatever the topic calls it."""
        raise NotImplementedError


class FramePose(_FrameEntry):
    """One frame's pose in the environment frame, and how it was obtained."""

    pose: FramePoseGeometry = Field(..., description="Pose in header.frame_id")
    pose_provenance: PoseProvenanceName = Field(
        ...,
        description="robot.v1.PoseProvenance value name; never UNSPECIFIED",
    )
    pose_covariance: FrameCovariance6 | None = Field(
        default=None,
        description=(
            "Uncertainty of `pose`, ordered [x, y, z, rx, ry, rz]; absent means "
            "unavailable, not certain"
        ),
    )

    @property
    def provenance(self) -> str:
        return self.pose_provenance


class FrameTwistGeometry(BaseModel):
    """``geometry.v1.Twist``: m/s and rad/s, every component required."""

    linear: FrameVector3
    angular: FrameVector3


class FrameTwist(_FrameEntry):
    """One frame's velocity, and how it was obtained.

    Expressed in the environment frame, at the origin of ``child_frame_id``,
    relative to the environment: ``twist.linear`` is the time derivative of
    the frame's frame_poses position. A body-frame twist is rotated into the
    environment frame before it is published.
    """

    twist: FrameTwistGeometry = Field(
        ..., description="Twist in header.frame_id, at the child frame's origin"
    )
    twist_provenance: PoseProvenanceName = Field(
        ...,
        description="robot.v1.PoseProvenance value name; never UNSPECIFIED",
    )
    twist_covariance: FrameCovariance6 | None = Field(
        default=None,
        description=(
            "Uncertainty of `twist`, ordered [vx, vy, vz, wx, wy, wz]; absent "
            "means unavailable, not certain"
        ),
    )

    @property
    def provenance(self) -> str:
        return self.twist_provenance


class FrameAcceleration(_FrameEntry):
    """One frame's acceleration, and how it was obtained.

    The componentwise time derivative of the frame's twist on frame_twists,
    gravity excluded: a frame at rest reports zero, unlike an accelerometer's
    specific force on the ``imu`` topic.
    """

    linear_acceleration: FrameVector3 = Field(
        ..., description="m/s² in header.frame_id, gravity excluded"
    )
    angular_acceleration: FrameVector3 = Field(
        ..., description="rad/s² in header.frame_id"
    )
    acceleration_provenance: PoseProvenanceName = Field(
        ...,
        description="robot.v1.PoseProvenance value name; never UNSPECIFIED",
    )
    acceleration_covariance: FrameCovariance6 | None = Field(
        default=None,
        description=(
            "Uncertainty of the pair, ordered [ax, ay, az, alpha_x, alpha_y, "
            "alpha_z]; absent means unavailable, not certain"
        ),
    )

    @property
    def provenance(self) -> str:
        return self.acceleration_provenance


_Frame = TypeVar("_Frame", FramePose, FrameTwist, FrameAcceleration)


class _FrameStatesPayload(_RecordedEnvelope, Generic[_Frame]):
    """The envelope frame_poses, frame_twists and frame_accelerations share.

    Each topic is recorded by Vector as one twin-telemetry row per message
    (``twin_frame_poses``, ``twin_frame_twists``, ``twin_frame_accelerations``);
    the Django consumer subscribes to none of them. The subclasses document
    the contracts (``cyberwave.mqtt.twin.v1.TwinFrame*Payload`` in
    ``common/protobuf``) and are what the contract manifest points at. The
    SDK publishers encode through them, so a message they send has passed
    these rules; the backend does not validate incoming messages with them
    (Vector records the topics). They enforce the same rules as the Vector
    remap, which drops the whole message on any violation:

    * ``header`` is required, with ``frame_id`` ``environment`` and
      ``substrate`` SIM or HARDWARE. ``header.twin_uuid``, when present, is
      the topic's twin: pass ``context={"twin_uuid": ...}`` to check it.
    * ``frames`` is non-empty; ``(child_frame_id, provenance)`` is unique;
      GROUND_TRUTH only with SUBSTRATE_SIM (RSC §4).

    The payload carries no ``source_type``. It is derived from the substrate
    (:attr:`source_type`), and a ``source_type`` key sent anyway is ignored,
    as Vector ignores it. So is any other undeclared key.

    One difference remains, in time. Vector stores a message whose stamp it
    cannot place in time (a clock that does not count from the unix epoch, or
    a wall stamp before 2001 or over ten years ahead) at ingest time; that is
    a property of the row, not of the payload, so these models accept all of
    them.
    """

    header: FrameStatesHeader
    frames: list[_Frame] = Field(
        ..., min_length=1, description="One entry per reported frame state"
    )

    @model_validator(mode="after")
    def _frames_fit_the_header(
        self, info: ValidationInfo
    ) -> "_FrameStatesPayload[_Frame]":
        seen: set[tuple[str, str]] = set()
        for frame in self.frames:
            provenance = frame.provenance
            key = (frame.child_frame_id, provenance)
            if key in seen:
                raise ValueError(
                    f"{frame.child_frame_id!r} is reported twice as {provenance}: "
                    "report a frame once per provenance"
                )
            seen.add(key)
            if (
                provenance == POSE_PROVENANCE_GROUND_TRUTH
                and self.header.substrate != "SUBSTRATE_SIM"
            ):
                raise ValueError(
                    "POSE_PROVENANCE_GROUND_TRUTH is only reported by a simulator"
                )
        topic_twin = (info.context or {}).get("twin_uuid")
        header_twin = self.header.twin_uuid
        if (
            topic_twin is not None
            and header_twin
            and header_twin.lower() != str(topic_twin).lower()
        ):
            raise ValueError("header.twin_uuid is not the twin in the topic")
        return self

    @property
    def source_type(self) -> str:
        """The legacy key Vector stores on the row, derived from the substrate."""
        return SOURCE_TYPE_BY_SUBSTRATE[self.header.substrate]


class TwinFramePosesPayload(_FrameStatesPayload[FramePose]):
    """Poses a driver or simulator reports for its robot's frames, on
    ``cyberwave/twin/{twin_uuid}/frame_poses``."""

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "header": {
                        "stamp": {
                            "value_nanos": "1788433200250000000",
                            "clock": "CLOCK_DOMAIN_REALTIME",
                            "clock_id": "sim-7f3a",
                        },
                        "frame_id": "environment",
                        "twin_uuid": "8f1c2d3e-0000-4000-8000-000000000001",
                        "substrate": "SUBSTRATE_SIM",
                    },
                    "frames": [
                        {
                            "child_frame_id": "base_link",
                            "pose": {
                                "position": {"x": 1.2, "y": 0.5, "z": 0.31},
                                "orientation": {
                                    "x": 0.0,
                                    "y": 0.0,
                                    "z": 0.04998,
                                    "w": 0.99875,
                                },
                            },
                            "pose_provenance": "POSE_PROVENANCE_GROUND_TRUTH",
                        },
                    ],
                    "source_subtype": "mujoco",
                    "producer_instance": "sim-7f3a",
                    "producer_sequence": "77190",
                    "simulation_time_s": 12.5,
                }
            ]
        }
    }


class TwinFrameTwistsPayload(_FrameStatesPayload[FrameTwist]):
    """Velocities a driver or simulator reports for its robot's frames, on
    ``cyberwave/twin/{twin_uuid}/frame_twists``."""

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "header": {"frame_id": "environment", "substrate": "SUBSTRATE_SIM"},
                    "frames": [
                        {
                            "child_frame_id": "base_link",
                            "twist": {
                                "linear": {"x": 0.48, "y": 0.05, "z": 0.0},
                                "angular": {"x": 0.0, "y": 0.0, "z": 0.35},
                            },
                            "twist_provenance": "POSE_PROVENANCE_GROUND_TRUTH",
                        },
                    ],
                    "source_subtype": "mujoco",
                }
            ]
        }
    }


class TwinFrameAccelerationsPayload(_FrameStatesPayload[FrameAcceleration]):
    """Accelerations a driver or simulator reports for its robot's frames, on
    ``cyberwave/twin/{twin_uuid}/frame_accelerations``."""

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "header": {
                        "frame_id": "environment",
                        "substrate": "SUBSTRATE_HARDWARE",
                    },
                    "frames": [
                        {
                            "child_frame_id": "base_link",
                            "linear_acceleration": {"x": 0.12, "y": -0.05, "z": 0.02},
                            "angular_acceleration": {"x": 0.0, "y": 0.0, "z": 0.4},
                            "acceleration_provenance": "POSE_PROVENANCE_FUSED",
                        },
                    ],
                    "source_subtype": "go2_driver",
                }
            ]
        }
    }


# --- imu ----------------------------------------------------------------------
#
# cyberwave.mqtt.twin.v1.TwinImuPayload. The topic predates the state-contract
# header, so its envelope is flat, like the frame-state topics' producer fields
# but with a ``source_type`` and a Unix-seconds ``timestamp`` in place of the
# header.

#: robot.v1 source types, spelled out rather than imported (the SDK copy cannot
#: import cyberwave_contracts); the backend tests pin them to SOURCE_TYPE_VALUES.
ImuSourceTypeName = Literal[
    "edge", "edge_leader", "edge_follower", "tele", "edit", "sim", "sim_tele"
]

#: A Unix-seconds ``timestamp`` as a string, which the proto JSON mapping allows.
_DecimalSecondsString = Annotated[
    str, StringConstraints(pattern=r"^-?[0-9]+(\.[0-9]+)?$")
]


class ImuVector(BaseModel):
    """One IMU vector in the sensor frame; every component is required."""

    x: _Number
    y: _Number
    z: _Number


def _is_imu_vector(value: Any) -> bool:
    try:
        ImuVector.model_validate(value)
    except ValidationError:
        return False
    return True


#: The contract's vector names, each with the alias older drivers send.
_IMU_VECTOR_ALIASES = {"angular_velocity": "gyro", "linear_acceleration": "accel"}


class TwinImuPayload(_RecordedEnvelope):
    """One sample from an IMU on the twin.

    Published on ``cyberwave/twin/{twin_uuid}/imu`` and recorded by Vector as
    one ``twin_imu_update`` twin-telemetry row per message (rows keep the
    vectors under ``gyro`` / ``accel``). This model is the contract's
    to_json / from_json (``cyberwave.mqtt.twin.v1.TwinImuPayload`` in
    ``common/protobuf``): the SDK and the MuJoCo sim encode through it. The
    backend does not validate incoming messages with it (Vector records the
    topic).

    ``gyro`` and ``accel`` (proto fields 23 and 24) are the names older drivers
    send. Each fills ``angular_velocity`` / ``linear_acceleration`` when that is
    absent, and is kept as sent, so a message that carries both (the sim's
    Zenoh stream) encodes back unchanged. An alias that is not a valid vector
    beside its contract name is dropped, as Vector ignores it. A vector may be an ``[x, y, z]``
    array. ``orientation`` is optional and in the environment frame.
    ``coordinate_frame`` must be ``environment`` or absent, which means
    environment: a value in a local or navigation frame would land in a
    visibly wrong world, so any other value is rejected rather than guessed.
    Null means absent. Undeclared keys (``ts``, ``stream_instance_id``, the
    Isaac clock fields) are kept as sent.

    Vector is more lenient than this model. It keeps a message whose
    ``timestamp`` it cannot read (another type, or a string without an
    offset) or place (before 2001 or over ten years ahead), storing the
    ingest time and a null ``source_timestamp``; this model rejects the
    unreadable ones and accepts any number. On the fields the topic had
    before the contract, Vector stores an unknown ``source_type`` as sent, a
    missing or non-numeric vector component as 0.0 and drops a partial
    ``orientation``, naming the bad ones in ``metadata.invalid_fields``. This
    model rejects all of those.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="allow",
        json_schema_extra={
            "examples": [
                {
                    "source_type": "sim",
                    "source_subtype": "mujoco",
                    "timestamp": 1788433200.25,
                    "simulation_time_s": 12.5,
                    "producer_sequence": "77190",
                    "producer_instance": "sim-7f3a",
                    "sensor_id": "imu",
                    "angular_velocity": {"x": 0.01, "y": -0.02, "z": 0.35},
                    "linear_acceleration": {"x": 0.12, "y": -0.05, "z": 9.79},
                    "coordinate_frame": "environment",
                    "orientation": {"w": 0.99875, "x": 0.0, "y": 0.0, "z": 0.04998},
                }
            ]
        },
    )

    source_type: ImuSourceTypeName = Field(
        default="edge",
        description="Origin of the sample; Vector records 'edge' when absent.",
    )
    timestamp: (
        Annotated[StrictFloat, Field(allow_inf_nan=False)]
        | _DecimalSecondsString
        | AwareDatetime
        | None
    ) = Field(
        default=None,
        description=(
            "Producer event time: Unix seconds as a number or decimal string, "
            "or an RFC 3339 string with an offset"
        ),
    )
    sensor_id: StrictStr | None = Field(
        default=None, description="IMU on the twin: the sensor id from its capabilities"
    )
    dof: StrictInt | None = Field(default=None, description="Degrees of freedom, 6")
    angular_velocity: ImuVector | None = Field(
        default=None, description="Angular velocity in the sensor frame, rad/s"
    )
    linear_acceleration: ImuVector | None = Field(
        default=None,
        description=(
            "Linear acceleration in the sensor frame, m/s^2, gravity included "
            "(about +9.81 on the up axis at rest)"
        ),
    )
    coordinate_frame: Literal["environment"] | None = Field(
        default=None,
        description=(
            "Frame `orientation` is expressed in; absent means environment, "
            "the only frame accepted in v1"
        ),
    )
    orientation: FrameOrientation | None = Field(
        default=None,
        description="Sensor orientation in the environment frame, {w, x, y, z}",
    )
    gyro: ImuVector | None = Field(
        default=None, description="Legacy name of angular_velocity, kept as sent"
    )
    accel: ImuVector | None = Field(
        default=None, description="Legacy name of linear_acceleration, kept as sent"
    )

    @model_validator(mode="before")
    @classmethod
    def _read_aliases_and_arrays(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for name in (*_IMU_VECTOR_ALIASES, *_IMU_VECTOR_ALIASES.values()):
            value = data.get(name)
            if isinstance(value, (list, tuple)) and len(value) == 3:
                data[name] = dict(zip("xyz", value))
        for name, alias in _IMU_VECTOR_ALIASES.items():
            if data.get(alias) is None:
                continue
            if data.get(name) is None:
                data[name] = data[alias]
            elif not _is_imu_vector(data[alias]):
                # Vector reads the alias only when the contract's name is
                # absent, so it stores this message; so does the model.
                del data[alias]
        return data

    @model_validator(mode="after")
    def _has_a_vector(self) -> "TwinImuPayload":
        if self.angular_velocity is None and self.linear_acceleration is None:
            raise ValueError("angular_velocity or linear_acceleration is required")
        return self
