"""Re-export of the canonical robot schema from ``cyberwave_robot_format``.

This module used to be an 831-line **copy** of
``cyberwave_robot_format/schema.py``. The copy had drifted, and every field it had
fallen behind on was silently dropped by ``CommonSchema.from_dict(...).to_dict()``::

    joints[].mimic              # every gripper coupling
    links[].inertial_orientation
    actuators[].control_range
    actuators[].force_range
    materials

cattrs does not error on unknown keys, so a round trip through the fork returned a
schema that looked complete and had quietly decoupled the robot's fingers. The fork's
``to_dict``/``from_dict`` already imported ``cyberwave_robot_format.serialization``
anyway — a converter whose hooks are registered against the *library's* classes, not
these — so the two type families were only ever compatible by duck-typing.

There is exactly one definition of the schema now, and it lives in the library.

``cyberwave-robot-format`` is an optional dependency (``pip install cyberwave[schema]``)
rather than a required one because of what it drags in: ``lxml``, ``trimesh``,
``pycollada``, ``resolve-robotics-uri-py`` and ``cattrs``. The SDK is installed on
Pi-class edge nodes as ``cyberwave[camera,zenoh]``, and a URDF/mesh toolchain has no
business in that image. Nothing in the SDK imports this module eagerly — ``Scene`` is
resolved lazily through ``cyberwave/__init__.py``'s ``__getattr__`` — so a user who
never touches the schema never pays for it.

The ``try``/``except ImportError`` below is the canonical shape for a genuinely
optional dependency in a library module: catch ``ImportError`` only, re-raise with
``from exc``, and name the exact install command. It is not a fallback — there is no
second definition of the schema to fall back to.
"""

from __future__ import annotations

try:
    from cyberwave_robot_format.schema import (  # noqa: F401
        Actuator,
        ActuatorType,
        Collision,
        CollisionConfig,
        CollisionExclude,
        CollisionGroup,
        CollisionPair,
        CommonSchema,
        Contact,
        ContactSurface,
        Geometry,
        GeometryType,
        Inertia,
        Joint,
        JointDynamics,
        JointLimits,
        JointType,
        Link,
        Material,
        Metadata,
        MimicJoint,
        Physics,
        PhysicsSolver,
        Pose,
        Quaternion,
        Scene,
        Sensor,
        Vector3,
        Visual,
    )
except ImportError as exc:  # pragma: no cover - depends on the install extras
    raise ImportError(
        "cyberwave.schema requires the cyberwave-robot-format package, which owns "
        "the canonical robot schema definition. Install it with:\n"
        "    pip install 'cyberwave[schema]'\n"
        "This module used to carry its own copy of the schema; that copy silently "
        "dropped mimic joints, materials and actuator ranges on every round trip, so "
        "it was removed rather than kept in sync."
    ) from exc

__all__ = [
    "Actuator",
    "ActuatorType",
    "Collision",
    "CollisionConfig",
    "CollisionExclude",
    "CollisionGroup",
    "CollisionPair",
    "CommonSchema",
    "Contact",
    "ContactSurface",
    "Geometry",
    "GeometryType",
    "Inertia",
    "Joint",
    "JointDynamics",
    "JointLimits",
    "JointType",
    "Link",
    "Material",
    "Metadata",
    "MimicJoint",
    "Physics",
    "PhysicsSolver",
    "Pose",
    "Quaternion",
    "Scene",
    "Sensor",
    "Vector3",
    "Visual",
]
