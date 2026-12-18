# !! GENERATED — do not edit directly. Run python-sdk-gen.sh to regenerate.

"""Twin and joint telemetry MQTT payloads: pose, metrics, GPS, health, joints,
sensors and the telemetry session messages."""

import logging
import math
from typing import Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)

logger = logging.getLogger(__name__)


#: The ``source_type`` values, as ``cyberwave_contracts.SourceType`` lists them.
SourceTypeName = Literal[
    "edge", "edge_leader", "edge_follower", "tele", "edit", "sim", "sim_tele"
]


class SourceTypeEnvelope(BaseModel):
    """The ``source_type`` envelope, the same model as ``SourceTypeEnvelopeV1``.

    Spelled out because the SDK copy of this module cannot import the generated
    one; the backend checks the two stay identical.
    """

    model_config = ConfigDict(extra="allow")

    source_type: SourceTypeName = Field(
        ..., description="Origin and routing discriminator for the message."
    )


class Vector3(BaseModel):
    """3D vector representation."""

    x: float = Field(..., description="X coordinate")
    y: float = Field(..., description="Y coordinate")
    z: float = Field(..., description="Z coordinate")


class Quaternion(BaseModel):
    """Quaternion representation for rotation."""

    w: float = Field(default=1.0, description="W component (real part)")
    x: float = Field(default=0.0, description="X component")
    y: float = Field(default=0.0, description="Y component")
    z: float = Field(default=0.0, description="Z component")


class _Stamped(BaseModel):
    """The send time most payloads carry."""

    timestamp: float | None = Field(
        default=None, description="Unix timestamp of the update"
    )


class _SimRunStamped(_Stamped):
    """A send time and the sim run that produced the message."""

    stream_instance_id: str | None = Field(
        default=None, description="The producing sim run (sim_<env>_<pid>)."
    )


class _PoseStamp(_SimRunStamped):
    """The stamp of a twin's ``position`` and ``rotation``, which go out together."""

    simulation_time_s: float | None = Field(
        default=None, description="Simulation clock at the pose, in seconds (sim only)."
    )
    session_id: str | None = Field(
        default=None, description="Alias of stream_instance_id while readers migrate."
    )


# ===== Twin Messages =====


class TwinPositionPayload(SourceTypeEnvelope, _PoseStamp):
    """Payload for updating twin position."""

    type: Literal["position"] | None = Field(default=None, description="Message type")
    position: Vector3 = Field(..., description="3D position of the twin")

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "sim",
                    "position": {"x": 1.0, "y": 2.0, "z": 3.0},
                    "timestamp": 1700000000.0,
                }
            ]
        }
    }


class TwinRotationPayload(SourceTypeEnvelope, _PoseStamp):
    """Payload for updating twin rotation."""

    type: Literal["rotation"] | None = Field(default=None, description="Message type")
    rotation: Quaternion = Field(..., description="Rotation quaternion of the twin")

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "sim",
                    "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                    "timestamp": 1700000000.0,
                }
            ]
        }
    }


class TwinScalePayload(SourceTypeEnvelope, _Stamped):
    """Payload for updating twin scale."""

    type: Literal["scale"] | None = Field(default=None, description="Message type")
    scale: Vector3 = Field(..., description="3D scale factors of the twin")

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "edit",
                    "scale": {"x": 1.0, "y": 1.0, "z": 1.0},
                    "timestamp": 1700000000.0,
                }
            ]
        }
    }


class TwinVelocityPayload(SourceTypeEnvelope, _Stamped):
    """A body's world 6D twist, sent by the sim only.

    On ``cyberwave/twin/{twin_uuid}/base_velocity`` for a twin's base link, and
    on ``cyberwave/environment/{environment_uuid}/object/{object_id}/twist``
    (with ``object_id``) for a procedural primitive.
    """

    type: Literal["velocity"] = Field(default="velocity", description="Message type")
    object_id: str | None = Field(
        default=None, description="Primitive external_id; only on the object topic."
    )
    linear: Vector3 = Field(..., description="Linear velocity, m/s, world frame")
    angular: Vector3 = Field(..., description="Angular velocity, rad/s, world frame")


class LinkPose(BaseModel):
    """One link's world pose."""

    position: Vector3
    rotation: Quaternion


class LinkTwist(BaseModel):
    """One link's world twist, at the link frame's origin."""

    linear: Vector3
    angular: Vector3


class TwinLinkPosesPayload(SourceTypeEnvelope, _SimRunStamped):
    """Every link's world pose, on ``cyberwave/twin/{twin_uuid}/link_poses``.

    The sim's oracle channel, keyed by MJCF body name, root link first.
    """

    type: Literal["link_poses"] = Field(
        default="link_poses", description="Message type"
    )
    links: dict[str, LinkPose] = Field(..., description="Pose by MJCF body name")
    frame: str = Field(..., description="Frame the poses are in (world)")
    root_link: str = Field(..., description="MJCF name of the twin's root body")


class TwinLinkVelocitiesPayload(SourceTypeEnvelope, _Stamped):
    """Every link's world twist, on ``cyberwave/twin/{twin_uuid}/link_velocities``."""

    type: Literal["link_velocities"] = Field(
        default="link_velocities", description="Message type"
    )
    links: dict[str, LinkTwist] = Field(..., description="Twist by MJCF body name")


class TwinFreeJointStatePayload(SourceTypeEnvelope, _Stamped):
    """A free joint's raw MuJoCo state, on ``cyberwave/twin/{twin_uuid}/free_joint_state``.

    The slices ``data.qpos[adr:adr+7]`` and ``data.qvel[adr:adr+6]`` verbatim,
    so a mirror writes them straight back to the same addresses.
    """

    joint_name: str = Field(..., description="Raw MJCF joint name")
    qpos: list[float] = Field(
        ..., min_length=7, max_length=7, description="[px, py, pz, qw, qx, qy, qz]"
    )
    qvel: list[float] = Field(
        ..., min_length=6, max_length=6, description="[vx, vy, vz, wx, wy, wz]"
    )


# ===== Environment Object (procedural primitive) Messages =====

# Combined world-pose topic for non-twin environment objects (procedural
# primitives). Primitives have no ``twin_uuid``, so their MuJoCo body pose is
# streamed on this environment-scoped, object-id-keyed topic instead of the
# per-twin ``position``/``rotation`` topics. ``object_id`` is the primitive's
# ``external_id`` (``settings.procedural_primitives[i].id``).
OBJECT_POSE_TOPIC = "cyberwave/environment/{environment_uuid}/object/{object_id}/pose"


class ObjectPosePayload(SourceTypeEnvelope, _Stamped):
    """Payload for a non-twin environment object's world pose.

    Published by the simulator (``source_type="sim"``) on
    ``cyberwave/environment/{environment_uuid}/object/{object_id}/pose`` so the
    frontend can render procedural primitives (e.g. a dynamic coil) at their
    MuJoCo-computed pose. Position and rotation travel together because a
    primitive's pose is streamed as a single body transform.
    """

    object_id: str = Field(
        ...,
        description="Primitive external_id (settings.procedural_primitives[i].id)",
    )
    position: Vector3 = Field(..., description="World position of the object")
    rotation: Quaternion = Field(..., description="World rotation quaternion")

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "sim",
                    "object_id": "coil",
                    "position": {"x": 0.4, "y": 0.0, "z": 0.12},
                    "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                    "timestamp": 1700000000.0,
                }
            ]
        }
    }


# ===== Robot/AMR Metrics Messages =====


class TwinMetricsPayload(SourceTypeEnvelope):
    """
    Payload for robot/AMR metrics updates.

    Used for periodic metrics snapshots that track robot state over time
    (battery level, navigation status, load status, errors, etc.).
    """

    timestamp: float | None = Field(default=None, description="Unix timestamp, seconds")
    metrics: dict[str, Any] = Field(
        ...,
        description="Dictionary of metrics organized by category",
    )

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "edge",
                    "metrics": {
                        "power": {
                            "battery_percent": 78,
                            "charging": False,
                            "voltage": 48.2,
                            "estimated_runtime_minutes": 240,
                        },
                        "navigation": {
                            "status": "navigating",
                            "distance_remaining_m": 23.5,
                            "eta_seconds": 45,
                        },
                        "load": {
                            "loaded": True,
                            "weight_kg": 450,
                            "load_id": "PALLET_123",
                        },
                        "errors": [],
                    },
                }
            ]
        }
    }


class SensorReading(BaseModel):
    """One sensor slot's reading, an entry of ``metrics.readings``."""

    value: float = Field(..., description="The reading, in unit or the slot's unit")
    at: float = Field(..., description="Unix seconds the value was measured")
    unit: str | None = Field(
        default=None, description="Unit; absent means the slot's own"
    )


class TwinMetricPayload(SourceTypeEnvelope):
    """One sample of one metric channel, on ``cyberwave/twin/{twin_uuid}/metrics/{channel}``.

    ``value`` keeps the type it was sent with: an int stays an int and a bool a
    bool, because the backend stores each as its own kind of metric.
    """

    timestamp: float = Field(..., description="Unix seconds the value was measured")
    value: StrictBool | StrictInt | StrictFloat | StrictStr = Field(
        ..., description="The sample"
    )


# ===== Edge Health Messages =====


class TwinEdgeHealthPayload(BaseModel):
    """
    Payload published by edge devices on
    ``cyberwave/twin/{twin_uuid}/edge_health`` every few seconds.

    The full payload is kept in TwinTelemetry by Vector for analytics and the
    twin-level "live" indicator. The Django consumer additionally uses it to
    bump ``Edge.last_heartbeat`` so that the REST ``Edge.is_online`` flag
    matches the twin-level live signal.
    """

    type: Literal["edge_health"] = Field(
        default="edge_health", description="Message type (always ``edge_health``)."
    )
    edge_id: str | None = Field(
        default=None,
        description=(
            "Identifier supplied by the publisher. "
            "The bootstrap publisher in edge-core uses the edge fingerprint, "
            "individual sensor drivers use the twin UUID. The backend therefore "
            "looks up the edge via the twin's ``metadata.edge_fingerprint`` "
            "rather than trusting this field."
        ),
    )
    timestamp: float | None = Field(
        default=None, description="Unix timestamp (seconds) when the payload was built."
    )
    healthy_streams: int | None = Field(
        default=None, description="Number of streams the edge considers healthy."
    )
    stream_count: int | None = Field(
        default=None, description="Total number of streams reported."
    )

    # Optional host-pressure fields, populated by the bootstrap publisher in
    # ``cyberwave-edge-core`` which has access to the host ``/proc`` and
    # ``/sys``. Driver containers run inside Docker and intentionally leave
    # these absent — their ``/proc`` would describe the container, not the
    # host. Treat ``None`` as "metric absent" rather than "metric is zero".
    host_memory_percent: float | None = Field(
        default=None,
        description=(
            "Host memory utilisation in percent, 0-100. Absent for driver "
            "containers and on non-Linux hosts where ``/proc/meminfo`` is "
            "unavailable."
        ),
    )
    host_memory_available_mb: float | None = Field(
        default=None, description="Free host memory in MiB; absent when memory is None."
    )
    cpu_temp_c: float | None = Field(
        default=None,
        description=(
            "Hottest CPU thermal zone reading in degrees Celsius. Absent on "
            "hosts without a readable ``/sys/class/thermal`` zone."
        ),
    )
    consecutive_critical: int | None = Field(
        default=None,
        description=(
            "Number of consecutive reconcile cycles where the edge-core "
            "resource monitor judged host memory or CPU temperature to be "
            "critical. Resets to 0 once pressure drops back below the "
            "warning thresholds."
        ),
    )
    watchdog_layers: list[str] | None = Field(
        default=None,
        description=(
            "Active process-watchdog layers on the edge host, in protocol "
            'order. Typical values: ``[]`` (no watchdog), ``["systemd"]`` '
            "(developer laptop running under launchd/systemd), or "
            '``["systemd", "hardware"]`` (Raspberry Pi with ``/dev/watchdog``).'
        ),
    )

    # ``extra="allow"`` is load-bearing for additive evolution: the
    # publisher emits ``streams[id]`` (per-stream live metrics plus the
    # CYB-2004 ``stream_config`` discriminated union) and the deprecated
    # top-level ``camera_config`` shim, neither of which is declared
    # explicitly on this schema.  Declaring them would force a backend
    # release every time a new sensor kind ships from a driver — exactly
    # the coupling the per-stream schema was introduced to avoid.  The
    # example below carries the full post-CYB-2004 shape so the
    # auto-generated ``/api/docs`` page doesn't keep advertising the
    # pre-2004 minimum and mislead out-of-tree consumers.
    model_config = {
        "extra": "allow",
        "json_schema_extra": {
            "examples": [
                {
                    "type": "edge_health",
                    "timestamp": 1700000000.0,
                    "edge_id": "macbook-pro-a1b2c3d4e5f6",
                    "healthy_streams": 1,
                    "stream_count": 1,
                    "streams": {
                        "stream": {
                            "camera_id": "stream",
                            "fps": 14.8,
                            "frames_sent": 8880,
                            "is_stale": False,
                            "stream_config": {
                                "kind": "camera",
                                "source": "/dev/video0",
                                "resolution": "1280x720",
                                "fps": 15,
                                "camera_type": "cv2",
                            },
                        }
                    },
                    # Deprecated post-CYB-2004; kept populated for one
                    # release as a shim for out-of-tree consumers that
                    # still read the pre-2004 single-camera shape.  New
                    # code must read ``streams[id].stream_config``.
                    "camera_config": {
                        "camera_id": "stream",
                        "camera_type": "cv2",
                        "source": "/dev/video0",
                        "fps": 15,
                        "resolution": "1280x720",
                        "enabled": True,
                    },
                    "host_memory_percent": 64.2,
                    "host_memory_available_mb": 1432.0,
                    "cpu_temp_c": 58.7,
                    "consecutive_critical": 0,
                    "watchdog_layers": ["systemd", "hardware"],
                }
            ]
        },
    }


# ===== GPS Messages =====


class CameraGeodeticPosePayload(BaseModel):
    """Camera optical-centre pose derived by an edge driver.

    The aircraft's GNSS receiver reports the airframe reference point, not the
    camera.  A gimballed camera therefore cannot reuse that fix verbatim when a
    consumer needs to geolocate pixels.  The edge driver has the synchronized
    aircraft attitude, gimbal attitude, and calibrated lever arm, so it derives
    this WGS-84 position before publishing the accompanying GNSS heartbeat.

    ``rotation`` is the camera optical-frame orientation in the same world frame
    as the location.  It is intentionally carried with the position: the two
    values describe one camera exposure pose and must never be assembled from
    separate, differently-timestamped MQTT messages by a downstream consumer.
    """

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    altitude: float
    rotation: Quaternion

    @field_validator("altitude")
    @classmethod
    def _require_finite_altitude(cls, value: float) -> float:
        """Refuse a non-finite altitude.

        ``latitude``/``longitude`` are already refused by their bounds — every
        comparison against NaN is false — but ``altitude`` is deliberately
        unbounded, so nothing else stops one.  A NaN here would survive into the
        Redis pose cache and out through the Clarity telemetry response, where
        ``json.dumps`` renders it as the bare token ``NaN``: not valid JSON, and
        a parse error for a partner rather than a missing field.
        """
        if not math.isfinite(value):
            raise ValueError("altitude must be a finite number")
        return value

    @field_validator("rotation", mode="before")
    @classmethod
    def _require_complete_finite_rotation(cls, value: Any) -> Any:
        """Refuse a partial or non-finite rotation instead of defaulting it.

        Every ``Quaternion`` component has a default, so ``{}`` — or a publisher
        that renamed one component — would validate into the *identity* rotation.
        For this payload that is not a harmless default: a consumer uses this
        pose to geolocate pixels, and cannot tell an invented level-and-forward
        camera from a measured one.  Omitting the pose is honest; fabricating one
        is not.
        """
        if isinstance(value, Quaternion):
            components: dict[str, Any] = value.model_dump()
        elif isinstance(value, dict):
            components = value
        else:
            raise ValueError("rotation must be an object with w, x, y and z")

        for name in ("w", "x", "y", "z"):
            component = components.get(name)
            if component is None:
                raise ValueError(f"rotation is missing {name}")
            if isinstance(component, bool) or not isinstance(component, (int, float)):
                raise ValueError(f"rotation.{name} must be a number")
            if not math.isfinite(component):
                raise ValueError(f"rotation.{name} must be a finite number")
        return components


class TwinGpsPayload(SourceTypeEnvelope):
    """
    Payload for raw GNSS fix data.

    Published on ``cyberwave/twin/{twin_uuid}/gps`` by edge drivers that have
    access to a GPS receiver (e.g. DJI drones). Vector persists the full payload
    to ``TwinTelemetry`` as a ``twin_gps_update`` event so historical GPS tracks
    can be queried.

    The position topic (``cyberwave/twin/{twin_uuid}/position``) continues to
    carry the abstracted ``{x, y, z}`` envelope for live rendering; this topic
    captures the raw geodetic coordinates alongside optional satellite metadata.

    For a twin configured with ``metadata.gps.position_source == "gps"`` the
    backend ALSO consumes this topic: it converts the fix to environment
    coordinates against the environment's geo anchor and caches the derived pose
    for synchronous backend readers. That live path honours only ``edge`` source
    types, and GPS is inert there while the environment is being simulated. A
    simulated aircraft (``sim``) may also publish here: its fix is honoured only
    while its environment is simulating and is cached separately, as the
    aircraft's own belief, never as the live pose. See
    ``docs/TWIN_3D_POSITIONING.md`` and ``src/lib/gps_position.py``.

    Optional fields are genuinely optional. For a GPS-positioned twin an *absent*
    ``fix_type`` or ``horizontal_accuracy`` reads as "unknown" and skips the
    corresponding quality gate; an explicitly bad value is rejected. The DJI
    Android publisher sends neither, so treating absence as a rejection would
    ground it.
    """

    latitude: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="WGS-84 latitude in decimal degrees; null when no fix is available",
    )
    longitude: float | None = Field(
        default=None,
        ge=-180.0,
        le=180.0,
        description="WGS-84 longitude in decimal degrees; null when no fix is available",
    )
    altitude: float | None = Field(
        default=None,
        description=(
            "Altitude in metres (MSL or HAE depending on receiver). Optional, and "
            "ABSENT IS NOT ZERO: a fix with no altitude used to default to 0.0, "
            "which for a GPS-positioned twin with vertical_source 'gps_altitude' "
            "placed it anchor_altitude metres UNDER the anchor plane. Absent is "
            "now a rejection for that configuration and irrelevant for "
            "'anchor_plane'."
        ),
    )
    satellite_count: int | None = Field(
        default=None, description="Number of satellites used in fix"
    )
    signal_level: int | None = Field(
        default=None,
        description=(
            "GPS signal quality level (receiver-specific), as an integer rung on "
            "the receiver's own ladder. Publishers that name their levels (the DJI "
            "Android node sends MSDK's 'LEVEL_5') are accepted and normalised; see "
            "_normalise_signal_level."
        ),
    )

    compass_heading: float | None = Field(
        default=None,
        description=(
            "Heading in degrees clockwise from TRUE north (0-360). Publishers must "
            "apply magnetic declination themselves: most compasses and Android's "
            "rotation vector are magnetic-referenced by default. The correction "
            "belongs at the publisher, not in an anchor-side declination field, "
            "because declination changes over a site's lifetime."
        ),
    )
    horizontal_accuracy: float | None = Field(
        default=None,
        description="Horizontal accuracy estimate in meters (CEP or 1-sigma)",
    )
    vertical_accuracy: float | None = Field(
        default=None, description="Vertical accuracy estimate in meters"
    )
    fix_type: str | None = Field(
        default=None,
        description="Fix type string (e.g. 'none', '2d', '3d', 'dgps', 'rtk_float', 'rtk_fixed')",
    )
    camera_pose: CameraGeodeticPosePayload | None = Field(
        default=None,
        description=(
            "Geodetic pose of the active camera optical centre, derived at the "
            "edge from this airframe fix, its attitude, the gimbal attitude, "
            "and the calibrated camera lever arm."
        ),
    )
    timestamp: float | None = Field(
        default=None, description="Unix timestamp of the GPS fix"
    )

    @field_validator("camera_pose", mode="before")
    @classmethod
    def _drop_unusable_camera_pose(cls, value: Any) -> Any:
        """Degrade an unusable camera pose to ``None``; never fail the fix for it.

        Same rule, and the same hard-won reason, as ``_normalise_signal_level``
        below: strict MQTT boundary validation drops the **whole payload** when
        this model refuses to construct, so any strictly-validated optional field
        on it is a way to lose every position fix from a publisher. Losing the aircraft's
        position because its camera calibration produced one bad number is a far
        worse outcome than serving that fix without a camera pose -- the twin
        stops being drawn, ``live-position`` answers 404, and Clarity cannot
        resolve a mission target.

        This is not defence against a hypothetical: the on-edge derivation
        divides by ``cos(latitude)`` and by a quaternion norm, so a degenerate
        calibration or a fix near a pole yields NaN, and NaN fails every bound on
        ``CameraGeodeticPosePayload``. A future driver publishing ``rotation`` as
        a list rather than an object would do the same.

        The strictness stays where it belongs, on the nested model: a pose that
        gets through is fully measured and finite, so a consumer geolocating
        imagery never sees a fabricated one. It is only the *blast radius* that
        is contained here.
        """
        if value is None or isinstance(value, CameraGeodeticPosePayload):
            return value
        try:
            return CameraGeodeticPosePayload.model_validate(value)
        except Exception as exc:
            logger.warning(
                "Dropping unusable camera_pose from a GNSS fix, keeping the fix: %s",
                exc,
            )
            return None

    @field_validator("signal_level", mode="before")
    @classmethod
    def _normalise_signal_level(cls, value: Any) -> Any:
        """Accept a named signal level, and never let this field reject a fix.

        The DJI Android node publishes MSDK's ``GPSSignalLevel.name`` -- the
        string ``"LEVEL_5"``, not ``5``. Against the plain ``int | None``
        annotation that raised a ``ValidationError``, and because strict MQTT
        boundary validation drops the *whole payload* when the model fails to
        construct, a cosmetic quality annotation was silently discarding every
        DJI position fix: no cached live pose, ``live-position`` answering 404,
        and Clarity unable to resolve a mission target. Vector's own remap is
        tolerant (``to_int`` -> ``invalid_fields``), so the historical track kept
        filling and hid the failure.

        Three rules, in order of importance:

        1. An unparseable level degrades to ``None``, never to an exception. This
           field annotates a fix; it does not decide whether the fix is real, and
           nothing downstream should learn where a robot is from how its receiver
           spells a quality enum.
        2. ``"LEVEL_5"`` normalises to ``5`` so the stored value stays an integer
           rung and consumers need no per-publisher special-casing.
        3. Everything the plain ``int | None`` annotation used to ACCEPT is still
           accepted, identically. Widening a field must not narrow it somewhere
           else: JSON has one number type, so a publisher may well send ``5.0``,
           and Pydantic coerced that to ``5`` before this validator existed.
           Floats are truncated rather than refused, which is also what the
           Vector remap's ``to_int`` does -- the two paths describe the same fix
           and must not disagree about it.
        """
        if value is None or isinstance(value, bool):
            # bool is an int subclass; leave it to Pydantic, which yields 0/1
            # exactly as the bare annotation did.
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            # NaN/inf are not a rung on any ladder, and int() raises on them.
            return int(value) if math.isfinite(value) else None
        if isinstance(value, str):
            # Strip the one documented prefix, not "everything before the last
            # underscore". Vector's remap of this same field does exactly
            # ``replace(r'^LEVEL_', "")`` (compose/vector/vector.yaml), and both
            # sides carry a comment promising the live and historical paths will
            # not disagree about one fix. A looser rule here would have made
            # them disagree on anything else named.
            digits = value.removeprefix("LEVEL_").strip()
            try:
                return int(digits)
            except ValueError:
                return None
        return None

    model_config: ClassVar[ConfigDict] = {
        "extra": "allow",
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "edge",
                    "latitude": 37.7749,
                    "longitude": -122.4194,
                    "altitude": 10.5,
                    "satellite_count": 12,
                    "signal_level": 5,
                    "compass_heading": 270.0,
                    "timestamp": 1700000000.0,
                }
            ]
        },
    }


# ===== Navigation Messages =====


class NavigationStatusPayload(_Stamped):
    """Payload for navigation status updates."""

    action_id: str = Field(..., description="Action ID for the navigation command")
    status: Literal["queued", "running", "blocked", "completed", "failed", "cancelled"]
    message: str | None = Field(default=None, description="Optional status message")
    progress: float | None = Field(
        default=None, description="Optional progress percentage (0-100)"
    )
    reached_waypoint_count: int | None = Field(
        default=None, ge=0, description="Optional exact count of reached path waypoints"
    )
    path_waypoint_count: int | None = Field(
        default=None, ge=1, description="Optional total count of path waypoints"
    )
    source_type: SourceTypeName | None = Field(
        default=None,
        description="Source of the status update: 'edge', 'sim', 'sim_tele', etc.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "action_id": "d0b0e8a7-7d6e-4e73-bf2d-9c420ff14c75",
                    "status": "running",
                    "progress": 45.0,
                    "reached_waypoint_count": 2,
                    "path_waypoint_count": 5,
                    "source_type": "sim",
                    "timestamp": 1700000000.0,
                }
            ]
        }
    }


# ===== Joint State Messages =====
#
# Channel optionality contract for ``cyberwave/joint/{twin_uuid}/update``:
#
# ``position``, ``velocity``, ``effort`` and ``acceleration`` channels are
# independent. A missing or ``null`` map (or per-joint key) means "do not
# command / not measured" and downstream consumers MUST NOT fabricate a default.
# An explicitly supplied value, including ``0.0``, is a real command/measurement
# and MUST be honoured (e.g. an explicit twist with ``linear_x=0`` and
# ``angular_z=0`` is a stop command, not "ignored").
#
# Units: position rad (revolute/continuous) or m (prismatic); velocity rad/s or
# m/s; acceleration rad/s^2 or m/s^2. Effort is a force/torque and is never
# aliased onto acceleration (or vice versa).
#
# Measured state uses the bare names (``positions``/``velocities``/``efforts``/
# ``accelerations``; single-joint ``joint_state``). Commands bound for a
# simulator use the ``target_*`` names (``target_positions``/
# ``target_velocities``/``target_efforts``/``target_accelerations``; single-joint
# ``target_joint_state``) — a setpoint, never stored or rendered as measured.


class JointState(BaseModel):
    """State of a single joint."""

    position: float | None = Field(
        default=None, description="Joint position in radians or meters"
    )
    velocity: float | None = Field(
        default=None, description="Joint velocity in rad/s or m/s"
    )
    effort: float | None = Field(default=None, description="Joint effort/torque")
    acceleration: float | None = Field(
        default=None,
        description=(
            "Joint acceleration in rad/s^2 (revolute/continuous) or m/s^2 "
            "(prismatic). Omit (or null) when not commanded/measured; never "
            "derived from effort."
        ),
    )


_CONTROL_KIND_DESCRIPTION = (
    "Optional producer intent for a command. `teleop_stream` marks one tick of a "
    "continuous operator stream (a held keyboard key); `teleop_stop` marks the "
    "final hold-here target published on release. Absent means a standalone move. "
    "A driver deadman must arm only on `teleop_stream`: a Send Pose and a keyboard "
    "hold are otherwise byte-identical on this topic, so arming on message cadence "
    "would truncate a legitimate one-shot move."
)


class JointStatePayload(SourceTypeEnvelope):
    """Payload for single-joint state updates (legacy individual format).

    See the joint contract above: ``velocity``/``effort``/``acceleration`` are
    optional channels; omit them when not commanded/measured.
    """

    type: Literal["joint_state"] | None = Field(
        default=None, description="Message type"
    )
    joint_name: str = Field(..., description="Name of the joint being updated")
    joint_state: JointState = Field(..., description="State of the joint")
    timestamp: float | None = Field(default=None, description="Unix timestamp")
    control_kind: str | None = Field(
        default=None, description=_CONTROL_KIND_DESCRIPTION
    )

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "edge",
                    "joint_name": "shoulder_pan_joint",
                    "joint_state": {"position": 1.57},
                    "timestamp": 1700000000.0,
                }
            ]
        }
    }


class JointAggregatedPayload(SourceTypeEnvelope):
    """Payload for aggregated joint state updates.

    Wire format published by SDKs / drivers / cloud planners on
    ``cyberwave/joint/{twin_uuid}/update``, and by the MuJoCo sim on the
    same-host Zenoh ``joint_states`` feed. ``positions``/``velocities``/
    ``efforts``/``accelerations`` are independent maps keyed by joint name;
    absent maps mean the channel is not commanded/measured and must not be
    fabricated.
    """

    positions: dict[str, float] | None = Field(
        default=None,
        description="Commanded/measured joint positions (radians or meters).",
    )
    velocities: dict[str, float] | None = Field(
        default=None,
        description="Commanded/measured joint velocities. Omit (or null) when not commanded/measured.",
    )
    efforts: dict[str, float] | None = Field(
        default=None,
        description="Commanded/measured joint efforts/torques. Omit (or null) when not commanded/measured.",
    )
    accelerations: dict[str, float] | None = Field(
        default=None,
        description=(
            "Commanded/measured joint accelerations in rad/s^2 (revolute/continuous) "
            "or m/s^2 (prismatic). Omit (or null) when not commanded/measured; "
            "never derived from efforts."
        ),
    )
    target_positions: dict[str, float] | None = Field(
        default=None, description="Commanded position setpoints; never measured state."
    )
    target_velocities: dict[str, float] | None = Field(
        default=None, description="Commanded velocity setpoints; never measured state."
    )
    target_efforts: dict[str, float] | None = Field(
        default=None, description="Commanded effort setpoints; never measured state."
    )
    target_accelerations: dict[str, float] | None = Field(
        default=None,
        description="Commanded acceleration setpoints; never measured state.",
    )
    applied_position_targets: dict[str, float] | None = Field(
        default=None,
        description=(
            "Position-servo setpoints the plant reports beside measured state: "
            "recording evidence, never a command or a measured position."
        ),
    )
    timestamp: float | None = Field(default=None, description="Unix timestamp")
    control_kind: str | None = Field(
        default=None, description=_CONTROL_KIND_DESCRIPTION
    )
    source_subtype: str | None = Field(
        default=None, description="Optional source subtype"
    )
    workload_uuid: str | None = Field(
        default=None, description="Optional workload UUID"
    )
    session_id: str | None = Field(default=None, description="Optional session ID")
    stream_instance_id: str | None = Field(
        default=None,
        description=(
            "The producing sim/stream process, so a consumer can tell two "
            "producers of one twin's measured state apart."
        ),
    )
    camera_frame_counters: dict[str, dict[str, Any]] | None = Field(
        default=None,
        description="Optional per-track camera frame snapshot for robot-camera sync.",
    )

    model_config: ClassVar[ConfigDict] = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_type": "edge",
                    "positions": {"shoulder_pan_joint": 1.57, "elbow_joint": -0.4},
                    "timestamp": 1700000000.0,
                },
                {
                    "source_type": "edge_follower",
                    "positions": {"shoulder_pan_joint": 1.57},
                    "velocities": {"shoulder_pan_joint": 0.0},
                    "timestamp": 1700000000.0,
                },
            ]
        }
    }


class TwinJointStatesPayload(SourceTypeEnvelope):
    """Joint positions by name, on ``cyberwave/twin/{twin_uuid}/joint_states``.

    Sent by ``BaseEdgeNode.publish_joint_states``; the recorded joint state is
    the ``joint/{twin_uuid}/update`` topic.
    """

    joint_states: dict[str, float] = Field(..., description="Position by joint name")
    timestamp: float | None = Field(default=None, description="Unix timestamp")


# ===== Telemetry Session Messages =====


class CameraParticipant(BaseModel):
    """One camera of a recording, an entry of ``telemetry_start.camera_participants``.

    The SO101 teleoperation tool sends ``twin_uuid`` and ``sensor_id``; the
    backend stores the list on the recording start and matches a camera by
    ``twin_uuid`` (``hls_sync``, ``recording_tasks``) or by ``track_id``.
    """

    twin_uuid: str | None = Field(default=None, description="The camera's twin")
    sensor_id: str | None = Field(
        default=None, description="The camera's stream sensor key"
    )
    track_id: str | None = Field(default=None, description="The camera's media track")

    model_config = ConfigDict(extra="allow")


class TwinTelemetrySessionPayload(BaseModel):
    """A session message on ``cyberwave/twin/{twin_uuid}/telemetry``.

    ``connected``/``disconnected`` mark a publisher coming and going;
    ``telemetry_start``/``telemetry_end`` open and close a recording session
    (or, with ``recording_boundary``, one recording window inside a stream that
    keeps running); ``initial_observation`` gives a session's first state.
    """

    type: Literal[
        "connected",
        "disconnected",
        "telemetry_start",
        "telemetry_end",
        "initial_observation",
    ] = Field(..., description="Message type")
    timestamp: float = Field(..., description="Unix timestamp")
    source_type: SourceTypeName | None = Field(
        default=None, description="Sender's source type"
    )
    sender: str | None = Field(default=None, description="Who cut the recording window")
    source_subtype: str | None = Field(
        default=None, description="Component that cut it"
    )
    recording_boundary: bool | None = Field(
        default=None,
        description=(
            "A recording window cut, not the end of telemetry: media-service "
            "keeps the twin's streams up."
        ),
    )
    stream_source: str | None = Field(
        default=None, description="Stream the message is for"
    )
    stream_instance_id: str | None = Field(
        default=None, description="The producing stream process"
    )
    sensor: str | None = Field(
        default=None,
        description="The one stream a telemetry_end closes; absent for all",
    )
    observations: dict[str, Any] | None = Field(
        default=None, description="State at the session's start, by source type"
    )
    fps: StrictInt | StrictFloat | None = Field(
        default=None, description="Recording rate"
    )
    camera_participants: list[CameraParticipant] | None = Field(
        default=None, description="Cameras taking part in the recording"
    )

    model_config = ConfigDict(extra="allow")


# ===== Sensor Messages =====


class DepthDataPayload(BaseModel):
    """Payload for depth camera data.

    The SDK's ``publish_depth_frame`` sends the frame as an object (``depth``,
    ``width``, ``height``, ``encoding``) under ``data``; older producers sent a
    base64 string with the frame size beside it.
    """

    type: Literal["depth_data"] = Field(
        default="depth_data", description="Message type"
    )
    data: str | dict[str, Any] = Field(
        ..., description="The depth frame, or a base64-encoded depth array"
    )
    width: int | None = Field(default=None, description="Width of depth frame")
    height: int | None = Field(default=None, description="Height of depth frame")
    timestamp: float | None = Field(default=None, description="Unix timestamp")
    source_type: SourceTypeName | None = Field(default=None, description="Origin")

    model_config = {
        "extra": "allow",
        "json_schema_extra": {
            "examples": [
                {
                    "type": "depth_data",
                    "data": "base64EncodedData==",
                    "width": 640,
                    "height": 480,
                    "timestamp": 1700000000.0,
                }
            ]
        },
    }


class PointCloudPayload(BaseModel):
    """Payload for point cloud data.

    The colored cloud: ``rows`` points of ``point_stride`` float32 values
    (``[x, y, z]`` or ``[x, y, z, r, g, b]``), base64-encoded in ``data``.
    """

    type: Literal["pointcloud"] = Field(
        default="pointcloud", description="Message type"
    )
    data: str = Field(..., description="Base64-encoded point cloud array")
    timestamp: float | None = Field(default=None, description="Unix timestamp")
    timestamp_us: int | None = Field(
        default=None, description="Unix timestamp, microseconds"
    )
    twin_uuid: str | None = Field(default=None, description="Twin the cloud belongs to")
    rows: int | None = Field(default=None, description="Number of points")
    cols: int | None = Field(default=None, description="Values per point, 3 or 6")
    point_stride: int | None = Field(
        default=None, description="Values per point, as cols"
    )
    source_type: SourceTypeName | None = Field(
        default=None, description="Origin of the data"
    )
    source_subtype: str | None = Field(
        default=None, description="Who computed and sent it"
    )
    sensor_id: str | None = Field(default=None, description="The depth sensor")
    camera_pose: dict[str, Any] | None = Field(
        default=None, description="The optical camera's pose at capture"
    )

    model_config = {
        "extra": "allow",
        "json_schema_extra": {
            "examples": [
                {
                    "type": "pointcloud",
                    "data": "base64EncodedData==",
                    "timestamp": 1700000000.0,
                }
            ]
        },
    }
