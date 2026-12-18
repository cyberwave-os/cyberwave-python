"""
MQTT Client for Cyberwave Platform

This module provides a high-level MQTT client for real-time communication with the Cyberwave platform.
It uses paho-mqtt (2.1.0+) for reliable MQTT connectivity.
"""

import functools
import json
import logging
import math
import numbers
import os
import queue
import threading
import time
import uuid
import re
import ssl
import sys
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
    get_args,
)

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion  # type: ignore
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.properties import Properties
from pydantic import BaseModel

from .. import _paho_compat  # also installs a paho fix on import
from .. import _payload_limit
from ..config import DEFAULT_MQTT_USERNAME, resolve_mqtt_credentials
from ..constants import (
    SOURCE_TYPE_EDGE,
    SOURCE_TYPE_EDIT,
    SOURCE_TYPE_SIM,
    SOURCE_TYPE_SIM_TELE,
    SOURCE_TYPE_TELE,
    SOURCE_TYPES,
)
from ..encoding_contracts import to_json
from ..frame_states_contracts import (
    POSE_PROVENANCE_GROUND_TRUTH,
    PoseProvenanceName,
    TwinFrameAccelerationsPayload,
    TwinFramePosesPayload,
    TwinFrameTwistsPayload,
    TwinImuPayload,
)
from ..telemetry_payloads_contracts import (
    DepthDataPayload,
    JointAggregatedPayload,
    JointState,
    JointStatePayload,
    PointCloudPayload,
    SensorReading,
    SourceTypeEnvelope,
    TwinGpsPayload,
    TwinMetricPayload,
    TwinMetricsPayload,
    TwinPositionPayload,
    TwinRotationPayload,
    TwinScalePayload,
    TwinTelemetrySessionPayload,
)
from ..exceptions import (
    CommandResponseTimeoutError,
    CyberwaveMQTTError,
    MQTTCredentialsRejectedError,
    RequestTimeoutError,
)
from ..utils.source_time import enrich_joint_update, validate_source_stamp
from ..utils.time_reference import monotonic_ns
from .command_response import command_topic, reply_inbox_topic
from .request_response import (
    message_property,
    new_correlation_id,
    request_properties,
)

logger = logging.getLogger(__name__)
SOURCE_TYPES_DISPLAY = ", ".join(SOURCE_TYPES)

# Sentinel distinguishing "remove every handler for the topic" (default) from
# an explicit ``subscriber_key=None`` (remove only the default slot).
_UNSET = object()

# The payload limit lives in one module that the raw paho paths (the Zenoh
# bridge, request_response.reply_to) share; these names stay importable here.
DEFAULT_MAX_PAYLOAD_BYTES = _payload_limit.DEFAULT_MAX_PAYLOAD_BYTES
MAX_PAYLOAD_BYTES_ENV = _payload_limit.MAX_PAYLOAD_BYTES_ENV
_max_payload_bytes = _payload_limit.resolve_max_payload_bytes
_payload_bytes = _payload_limit.payload_bytes

# Marks a handler that wants the paho message alongside the decoded payload.
_PASS_MESSAGE_ATTR = "__cyberwave_pass_message__"

# Subscriber key of the reply-inbox handler ``request`` owns.
_REPLY_INBOX_SUBSCRIBER = "cyberwave.request"
# How long ``request`` waits for the inbox SUBACK before publishing.
_REPLY_INBOX_SUBACK_TIMEOUT_S = 2.0

# CONNACK reason codes that blame the credentials: bad user name or password
# and not authorized. paho reports MQTT 3.1.1's return codes 4 and 5 as these.
_CREDENTIALS_REFUSALS = frozenset({0x86, 0x87})
# Reconnect waits after 1, 2 and 3+ credential refusals in a row. Never a stop:
# a broker misconfiguration refuses valid credentials too.
_CREDENTIALS_RETRY_DELAYS = (60, 300, 900)


def pass_message(handler: Callable) -> Callable:
    """Mark ``handler`` to be called as ``handler(data, message)``.

    ``message`` is the paho ``MQTTMessage``: its ``topic`` and, on an MQTT v5
    connection, its ``properties`` (Response Topic, Correlation Data, user
    properties). Unmarked handlers keep their ``(data)`` / ``(topic, data)``
    call shapes, so existing subscribers are unaffected::

        @pass_message
        def on_command(data, message):
            reply_to = message.properties.ResponseTopic  # v5 only

        client.subscribe(topic, on_command)

    Returns ``handler`` itself (the flag is set on it). Bound methods cannot
    take attributes, so they are wrapped instead.
    """
    try:
        setattr(handler, _PASS_MESSAGE_ATTR, True)
        return handler
    except (AttributeError, TypeError):

        def wrapper(data: Any, message: Any) -> Any:
            return handler(data, message)

        setattr(wrapper, _PASS_MESSAGE_ATTR, True)
        return wrapper


def wants_message(handler: Callable) -> bool:
    """Whether ``handler`` was marked with :func:`pass_message`."""
    return bool(getattr(handler, _PASS_MESSAGE_ATTR, False))

# ---------------------------------------------------------------------------
# Recording-boundary marker for ``telemetry_end`` / ``telemetry_start``
#
# ``telemetry_end`` is overloaded. Its original meaning is "the publisher that
# owns this twin's telemetry session is going away", and consumers act on it
# accordingly — the media-service SFU treats it exactly like a DTLS close or
# ICE disconnect and drops the twin's whole mediasoup room (producers,
# consumers, router).
#
# ``publish_telemetry_cut`` reuses the same topic for a completely different
# intent: bounding a *recording window* inside a session it does not own, while
# the WebRTC peer stays connected. These fields let a consumer tell the two
# apart. Consumers MUST key on ``RECORDING_BOUNDARY_KEY``; ``sender`` and
# ``source_subtype`` are free-form attribution for logs and must never drive
# behavior.
# ---------------------------------------------------------------------------
RECORDING_BOUNDARY_KEY = "recording_boundary"
TELEMETRY_CUT_SENDER = "workflow"
TELEMETRY_CUT_SOURCE_SUBTYPE = "node_recorder"

#: Longest channel name the backend accepts on ``metrics/{channel}``: the width
#: of the ``app_twinmetric.metric`` column.
MAX_METRIC_CHANNEL_LENGTH = 120
#: Longest plain text a channel keeps (``publish_values(twin, {"state": "on"})``).
#: A longer one is sent but not stored, with a :class:`ValueNotStoredWarning`:
#: send it as a reading, ``{"value": text}``, kept up to
#: :data:`MAX_CHANNEL_VALUE_BYTES`.
MAX_CHANNEL_TEXT_LENGTH = 256
#: Largest value a channel keeps whole: a reading's text, list or object
#: (``{"value": [...]}``), counted as the UTF-8 length of its compact JSON.
MAX_CHANNEL_VALUE_BYTES = 16 * 1024

#: The platform's own channels, such as the sensor switches
#: (``cyberwave.sensors_off``), are named under this prefix. The backend stores
#: no publisher's sample under one, so the SDK refuses the names
#: ``cyberwave`` (a plain object under it splits into ``cyberwave.*``) and
#: ``cyberwave.*`` before sending.
PLATFORM_CHANNEL_PREFIX = "cyberwave"

#: Longest string the backend stores as a metric value, in characters: a longer
#: one is dropped, so it is refused here instead.
MAX_METRIC_STRING_LENGTH = 256

#: Characters a metric channel segment may not contain: MQTT's wildcards and
#: level separator (a channel's levels are its ``.``-separated segments), and
#: NUL, which MQTT forbids in a topic.
_METRIC_SEGMENT_FORBIDDEN = frozenset("/+#\x00")

# Proto int64 bounds of a metric int.
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1

#: Range a metric ``timestamp`` must be in, in Unix seconds: from 2001 to ten
#: years ahead, the bounds the backend's history holds a producer time to.
#: Milliseconds (``time.time() * 1000``) fall past the upper one.
_METRIC_TIMESTAMP_MIN = 978307200.0
_METRIC_TIMESTAMP_AHEAD_SECONDS = 315360000.0


def _metric_topic_path(channel: str) -> str:
    """``arm.gripper`` -> ``arm/gripper``, or ``ValueError`` if it names no channel.

    The backend reads the topic ``metrics/arm/gripper`` as channel
    ``arm.gripper`` -- the channel the bag key ``arm.gripper`` names -- so the
    dots are the topic levels. An empty segment (``arm..gripper``, ``.arm``)
    would be an empty level, which the backend rejects. So is the channel
    ``source_type``, the name of the sample's source stamp, and a name of the
    platform's own (:func:`_refuse_platform_name`).
    """
    if not isinstance(channel, str) or not channel:
        raise ValueError(f"channel must be a non-empty string, got {channel!r}")
    if len(channel) > MAX_METRIC_CHANNEL_LENGTH:
        raise ValueError(
            f"Metric channel {channel[:40]!r}... is {len(channel)} characters; "
            f"the limit is {MAX_METRIC_CHANNEL_LENGTH}."
        )
    if channel == "source_type":
        raise ValueError(
            "Invalid metric channel 'source_type': it is the sample's source "
            "stamp, not a channel."
        )
    _refuse_platform_name(channel)
    if not _storable_text(channel):
        raise ValueError(
            f"Invalid metric channel {channel!r}: it holds a NUL or a lone "
            "surrogate, which the backend cannot store."
        )
    segments = channel.split(".")
    for segment in segments:
        if not segment or _METRIC_SEGMENT_FORBIDDEN.intersection(segment):
            raise ValueError(
                f"Invalid metric channel {channel!r}: every '.'-separated "
                "segment must be non-empty and contain no '/', '+', '#' or NUL."
            )
    return "/".join(segments)


def _refuse_platform_name(name: Any) -> None:
    """``ValueError`` for ``cyberwave`` and a name under ``cyberwave.``.

    Those are the platform's own channels (:data:`PLATFORM_CHANNEL_PREFIX`),
    such as ``cyberwave.sensors_off``, which the platform writes itself. The
    name ``cyberwave`` is refused too: a plain object or list under it would
    be split into ``cyberwave.*`` channels.
    """
    if isinstance(name, str) and (
        name == PLATFORM_CHANNEL_PREFIX
        or name.startswith(PLATFORM_CHANNEL_PREFIX + ".")
    ):
        raise ValueError(
            f"Invalid metric channel {name!r}: the prefix "
            f"'{PLATFORM_CHANNEL_PREFIX}' is reserved for the platform's own "
            "channels."
        )


def _check_slot(slot: Any) -> None:
    """``ValueError`` for a sensor id no reading can be stored under, in the
    explicit ``readings`` form: not a string with something besides blanks,
    longer than ``MAX_METRIC_CHANNEL_LENGTH``, ``source_type`` (the sample's
    source stamp), holding a NUL or a lone surrogate, or one of the platform's
    own names (:func:`_refuse_platform_name`)."""
    if not isinstance(slot, str) or not slot.strip():
        raise ValueError(f"Each reading needs a slot id, got {slot!r}")
    if len(slot) > MAX_METRIC_CHANNEL_LENGTH:
        raise ValueError(
            f"Reading slot {slot[:40]!r}... is {len(slot)} characters; the limit "
            f"is {MAX_METRIC_CHANNEL_LENGTH}."
        )
    if slot == "source_type":
        raise ValueError(
            "Invalid reading slot 'source_type': it is the sample's source "
            "stamp, not a sensor."
        )
    if not _storable_text(slot):
        raise ValueError(
            f"Invalid reading slot {slot!r}: it holds a NUL or a lone surrogate, "
            "which the backend cannot store."
        )
    _refuse_platform_name(slot)


class ValueNotStoredWarning(UserWarning):
    """A value :meth:`CyberwaveMQTTClient.publish_values` sends although the
    platform will not store it as sent: a plain text over
    ``MAX_CHANNEL_TEXT_LENGTH`` characters, a leaf of a plain object or list it
    cannot store, or a text it stores with U+FFFD in place of each NUL (also on
    :meth:`CyberwaveMQTTClient.publish_metric`).
    Workflows still receive the message, as they always did. Issued once per
    name and kind of problem in a process; ``warnings.simplefilter("error",
    ValueNotStoredWarning)`` turns it into an error."""


#: This package's folder, for :func:`_warn_once` to point at the caller's code.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
#: ``(kind, name)`` pairs :func:`_warn_once` has warned about in this process.
_WARNED: "set[Tuple[str, str]]" = set()
_WARNED_LOCK = threading.Lock()


def _warn_once(kind: str, name: str, message: str) -> None:
    """Issue a :class:`ValueNotStoredWarning`, once per ``kind`` of problem and
    ``name`` in this process, at the first frame outside this package: the
    code that called ``publish_values`` or ``twin.publish``."""
    with _WARNED_LOCK:
        if (kind, name) in _WARNED:
            return
        _WARNED.add((kind, name))
    level = 1
    frame: Any = sys._getframe(0)
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, ValueNotStoredWarning, stacklevel=level)


#: Keys a reading dict may carry in ``publish_values`` and ``publish_readings``.
_READING_KEYS = {"value", "unit", "at", "quality", "model", "uncertainty"}
#: How a reading was obtained (backend ``lib/reading_quality.py``).
READING_QUALITIES = ("observed", "derived", "predicted", "interpolated", "invalid")


def _reading_quality_fields(slot: str, reading: Dict[str, Any]) -> Dict[str, Any]:
    """``quality``, ``model`` and ``uncertainty`` of a reading dict, checked."""
    fields: Dict[str, Any] = {}
    quality = reading.get("quality")
    if quality is not None:
        if quality not in READING_QUALITIES:
            raise ValueError(
                f"Reading {slot!r}: quality must be one of "
                f"{', '.join(READING_QUALITIES)}, got {quality!r}"
            )
        fields["quality"] = quality
    model = reading.get("model")
    if model is not None:
        if isinstance(model, str):
            model = {"name": model}
        if not isinstance(model, dict) or not isinstance(model.get("name"), str):
            raise ValueError(
                f"Reading {slot!r}: model must be a name or {{'name', 'version'}}"
            )
        fields["model"] = {
            key: str(model[key]) for key in ("name", "version") if model.get(key) is not None
        }
    uncertainty = reading.get("uncertainty")
    if uncertainty is not None:
        if (
            isinstance(uncertainty, bool)
            or not isinstance(uncertainty, (int, float))
            or not math.isfinite(uncertainty)
            or uncertainty < 0
        ):
            raise ValueError(
                f"Reading {slot!r}: uncertainty must be a non-negative number"
            )
        fields["uncertainty"] = float(uncertainty)
    return fields


def _metric_timestamp(timestamp: Optional[float]) -> float:
    """*timestamp* in Unix seconds, ``time.time()`` if ``None``, or raise.

    The backend keeps a sample whose timestamp is out of range but stamps its
    history with the time it arrived, so a caller passing milliseconds would
    get no error and the wrong time; refuse it here instead.
    """
    if timestamp is None:
        return time.time()
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise TypeError(
            f"timestamp must be a number of Unix seconds, got "
            f"{type(timestamp).__name__}"
        )
    latest = time.time() + _METRIC_TIMESTAMP_AHEAD_SECONDS
    if not (math.isfinite(timestamp) and _METRIC_TIMESTAMP_MIN <= timestamp <= latest):
        raise ValueError(
            f"timestamp {timestamp!r} is not a plausible time in Unix seconds "
            "(seconds, not milliseconds: from 2001 to ten years from now)"
        )
    return float(timestamp)


#: What :func:`_metric_value` adds to its ``TypeError`` for each caller.
_METRIC_HINT = (
    " On its own topic a sample may also be a text of at most "
    f"{MAX_METRIC_STRING_LENGTH} characters; a list or an object goes in the "
    "bag: publish_values(twin_uuid, {channel: {'value': ...}}). Or publish each "
    "field of a structure as its own channel, e.g. 'arm.gripper.force_n'."
)
_SENSOR_HINT = (
    " A sensor's reading is a number; send a text or a JSON value to a channel "
    "with publish_values(twin_uuid, {name: {'value': ...}})."
)
_CHANNEL_HINT = (
    " A channel value is a number, a bool, a text, a list, an object, or a "
    "reading {'value': ...} of any of them."
)


def _metric_value(
    name: str, value: Any, hint: str = _METRIC_HINT
) -> bool | int | float:
    """The sample as a plain ``bool``, ``int`` or ``float``, or raise.

    Refuses anything the backend would drop: a metric is one float, int or
    bool. ``bool`` is kept as a bool (not 0/1), an int must fit in 64 bits, and
    a float must be finite (JSON has no NaN or infinity) and below ``2**63`` in
    magnitude, the range the backend's history can tell from an int. Other
    real numbers -- numpy scalars, ``fractions.Fraction`` -- are converted
    (``.item()`` where they have one), so ``np.float32(1.5)`` publishes as
    ``1.5`` and ``np.bool_(True)`` as ``true``. ``hint`` ends the
    ``TypeError``: where the value could go instead.
    """
    if type(value) not in (bool, int, float):
        value = _plain_number(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if not _INT64_MIN <= value <= _INT64_MAX:
            raise ValueError(f"Metric {name!r}: int {value} does not fit in 64 bits")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Metric {name!r}: value must be finite, got {value!r}")
        if abs(value) >= 2.0**63:
            raise ValueError(
                f"Metric {name!r}: float {value!r} is not below 2**63 in magnitude"
            )
        return value
    raise TypeError(
        f"Metric {name!r}: value must be a float, int or bool, got "
        f"{type(value).__name__}.{hint}"
    )


def _metric_text(name: str, value: str) -> str:
    """A text sample of the single-channel topic, checked as :func:`_channel_text`
    checks a text in the bag: at most ``MAX_METRIC_STRING_LENGTH`` characters
    and no lone surrogate (Vector would drop the message), or raise; a NUL is
    warned about, since Vector stores U+FFFD in its place."""
    if len(value) > MAX_METRIC_STRING_LENGTH:
        raise ValueError(
            f"Metric {name!r}: string of {len(value)} characters is over the "
            f"limit of {MAX_METRIC_STRING_LENGTH}. A longer text goes in the bag "
            "as a reading: publish_values(twin_uuid, {channel: {'value': text}})."
        )
    if _has_lone_surrogate(value):
        raise ValueError(
            f"Metric {name!r}: string holds a lone surrogate, which makes the "
            "platform drop the message."
        )
    if "\x00" in value:
        _warn_once(
            "nul-text",
            name,
            f"Metric {name!r}: a text holding a NUL is stored with U+FFFD in place "
            "of each NUL.",
        )
    return value


def _plain_number(value: Any) -> Any:
    """A numpy (or other ``numbers``) scalar as the builtin it stands for.

    Anything else is returned as is, for :func:`_metric_value` to refuse.
    """
    item = getattr(value, "item", None)
    numpy_bool = type(value).__module__ == "numpy" and type(value).__name__ in (
        "bool_",
        "bool",
    )
    if isinstance(value, bool) or numpy_bool:
        return bool(value)
    if isinstance(value, numbers.Integral):
        return item() if callable(item) else int(value)
    if isinstance(value, numbers.Real):
        return item() if callable(item) else float(value)
    return value


#: Leaf types :func:`_plain_tree` keeps as they are, without the slower
#: :func:`_plain_number` checks: the exact types, not subclasses.
_JSON_SCALARS = (str, int, float, bool, type(None))


def _plain_tree(value: Any) -> Any:
    """A plain object or list with each numpy (or other ``numbers``) leaf as
    the builtin it stands for (:func:`_plain_number`), as a new value: the
    caller's is never modified. Keys are kept as they are."""
    if type(value) in _JSON_SCALARS:
        return value
    if isinstance(value, dict):
        return {key: _plain_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_tree(item) for item in value]
    return _plain_number(value)


def _has_lone_surrogate(text: str) -> bool:
    """Whether ``text`` holds a lone surrogate, which no UTF-8 can carry: Vector
    drops a whole message that holds one."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _storable_text(text: str) -> bool:
    """Whether the backend can store ``text``: no NUL, no lone surrogate."""
    if "\x00" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _holds_nul(value: Any) -> bool:
    """Whether a string of ``value`` (object keys included) holds a NUL.
    Walked without recursion."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if "\x00" in item:
                return True
        elif isinstance(item, dict):
            for key, child in item.items():
                if isinstance(key, str) and "\x00" in key:
                    return True
                pending.append(child)
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _channel_text(name: str, text: str) -> str:
    """Plain text on a channel, sent as it is. The platform stores it up to
    ``MAX_CHANNEL_TEXT_LENGTH`` characters, with U+FFFD in place of each NUL; a
    longer one reaches workflows but is not stored as the channel's value. Both
    are warned about (:func:`_warn_once`), not refused: they were always sent.
    A lone surrogate raises: Vector drops the whole message that holds one, so
    none of its values would be stored."""
    if _has_lone_surrogate(text):
        raise ValueError(
            f"Channel {name!r}: the text holds a lone surrogate, which makes the "
            "platform drop the whole message: none of its values would be stored."
        )
    if len(text) > MAX_CHANNEL_TEXT_LENGTH:
        _warn_once(
            "long-text",
            name,
            f"Channel {name!r}: a plain text of {len(text)} characters is sent "
            "but not stored as the channel's value (workflows still receive "
            f"it): the platform stores plain text up to {MAX_CHANNEL_TEXT_LENGTH} "
            "characters. Send it as a reading, {'value': text}, kept whole up "
            f"to {MAX_CHANNEL_VALUE_BYTES} bytes of JSON.",
        )
    elif "\x00" in text:
        _warn_once(
            "nul-text",
            name,
            f"Channel {name!r}: a plain text holding a NUL is stored with U+FFFD "
            "in place of each NUL.",
        )
    return text


def _json_key(key: Any) -> str:
    """An object key as JSON writes it: ``True`` as ``true``, ``1`` as ``1``."""
    if isinstance(key, str):
        return key
    if key is None or isinstance(key, bool):
        return json.dumps(key)
    return str(key)


#: What :func:`_plain_leaves` yields for an object or a list the platform does
#: not split, its path being ``MAX_METRIC_CHANNEL_LENGTH`` long already: none
#: of its leaves is counted or stored.
_CUT = object()


def _plain_leaves(name: str, value: Any) -> Iterator[Tuple[str, Any]]:
    """``(dotted path, scalar)`` of each leaf of a plain object or list, as the
    platform splits it into samples (``power.percent``, ``motor_temps.0``),
    depth first: an object's keys and a list's indexes extend the path. The
    platform walks no further than a path ``MAX_METRIC_CHANNEL_LENGTH`` long,
    as none of the leaves below could be stored: a non-empty object or list
    there is yielded as :data:`_CUT`. A scalar is its own leaf."""
    if not isinstance(value, (dict, list, tuple)):
        yield name, value
    elif len(name) >= MAX_METRIC_CHANNEL_LENGTH:
        if value:
            yield name, _CUT
    else:
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from _plain_leaves(f"{name}.{_json_key(key)}", item)


def _number_out_of_range(value: Any) -> bool:
    """A finite int or float the platform cannot store: 2**63 or more in
    magnitude (below -2**63 for an int)."""
    if type(value) is int:
        return not _INT64_MIN <= value <= _INT64_MAX
    return (
        type(value) is float
        and math.isfinite(value)
        and not -(2.0**63) <= value < 2.0**63
    )


def _check_plain_leaves(name: str, value: Any) -> None:
    """Check the leaves of a plain object or list, which the platform splits
    into one sample each (:func:`_plain_leaves`). A leaf it will not store is warned about
    (:func:`_warn_once`) and sent all the same, as it always was: a path over
    ``MAX_METRIC_CHANNEL_LENGTH`` characters, a text over
    ``MAX_CHANNEL_TEXT_LENGTH`` characters, a number outside 64 bits; so is a
    path or a text holding a NUL, stored with U+FFFD in its place. A lone
    surrogate in a path or a text raises: Vector drops the whole message. A
    null, or a NaN sent as null, is no value and is left out without a
    warning."""
    long_path = long_text = big_number = nul_at = None
    for path, leaf in _plain_leaves(name, value):
        if leaf is _CUT:
            long_path = path if long_path is None else long_path
            continue
        text = leaf if isinstance(leaf, str) else ""
        if _has_lone_surrogate(path) or _has_lone_surrogate(text):
            raise ValueError(
                f"Channel {name!r}: the value at {_shortened(path)} holds a lone "
                "surrogate, which makes the platform drop the whole message: none "
                "of its values would be stored."
            )
        if long_path is None and len(path) > MAX_METRIC_CHANNEL_LENGTH:
            long_path = path
        if long_text is None and len(text) > MAX_CHANNEL_TEXT_LENGTH:
            long_text = path
        if nul_at is None and ("\x00" in path or "\x00" in text):
            nul_at = path
        if big_number is None and _number_out_of_range(leaf):
            big_number = path
    split = (
        "is sent but not stored (workflows still receive it): a plain object or "
        "list is split into one channel per leaf, named by its path, and"
    )
    whole = "Send the value whole as a reading, {'value': ...}."
    if long_path is not None:
        _warn_once(
            "leaf-name",
            name,
            f"Channel {name!r}: the value at {_shortened(long_path)} {split} a "
            f"name is at most {MAX_METRIC_CHANNEL_LENGTH} characters. {whole}",
        )
    if long_text is not None:
        _warn_once(
            "leaf-text",
            name,
            f"Channel {name!r}: the text at {_shortened(long_text)} {split} a "
            f"text is stored up to {MAX_CHANNEL_TEXT_LENGTH} characters. {whole}",
        )
    if nul_at is not None:
        _warn_once(
            "leaf-nul",
            name,
            f"Channel {name!r}: the value at {_shortened(nul_at)} holds a NUL; it "
            "is stored with U+FFFD in place of each NUL.",
        )
    if big_number is not None:
        _warn_once(
            "leaf-number",
            name,
            f"Channel {name!r}: the number at {_shortened(big_number)} {split} a "
            "number is stored below 2**63 in magnitude.",
        )


def _shortened(path: str) -> str:
    """``path`` quoted, its first 60 characters when longer."""
    return repr(path) if len(path) <= 60 else repr(path[:57]) + "..."


def _whole_value(name: str, value: Any) -> Any:
    """A channel reading's text, list or object as it goes on the wire, checked.

    The backend stores it whole, as one value, when its compact JSON is at
    most ``MAX_CHANNEL_VALUE_BYTES`` in UTF-8 and no string in it (keys
    included) holds a NUL or a lone surrogate; it would drop anything else, so
    that is refused here. A numpy number inside goes as the builtin it stands
    for (:func:`_plain_tree`), and a non-finite one as ``null``, as everywhere
    on the wire. Returns a copy (a tuple as a list): the caller's value is
    never modified.
    """
    try:
        sent = _replace_non_finite(_plain_tree(value))
        text = json.dumps(
            sent, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    except RecursionError:
        raise ValueError(f"Channel {name!r}: value is nested too deeply") from None
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"Channel {name!r}: value must be JSON (text, numbers, bools, null, "
            f"lists and objects with text keys): {error}"
        ) from None
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError(
            f"Channel {name!r}: value holds a lone surrogate, which the backend "
            "cannot store"
        ) from None
    if size > MAX_CHANNEL_VALUE_BYTES:
        raise ValueError(
            f"Channel {name!r}: value is {size} bytes of JSON, over the "
            f"{MAX_CHANNEL_VALUE_BYTES}-byte limit of a channel value"
        )
    if _holds_nul(sent):
        raise ValueError(
            f"Channel {name!r}: value holds a NUL character, which the backend "
            "cannot store"
        )
    return sent


def _reading_entry(
    slot: str, reading: Any, default_at: Optional[float] = None, *, whole: bool = False
) -> Dict[str, Any]:
    """A reading as it goes on the wire: ``{"value", "at"?, "unit"?, ...}``.

    *reading* is a number or a reading dict (keys in ``_READING_KEYS``, with a
    ``value``). Its ``at`` falls back to *default_at*; with neither, ``at`` is
    left out and the message's ``timestamp`` is the reading's time. An empty
    unit is no unit: the sensor's declared one applies.

    Without *whole* (the explicit ``readings`` form, a sensor's) the value is a
    number, sent as a float. With *whole* (a key of
    :meth:`CyberwaveMQTTClient.publish_values`) it is stored whole, as sent: a
    number or a bool as it is (an int stays exact, a bool a bool), or a text,
    a list or an object (:func:`_whole_value`).
    """
    unit: Any = None
    at: Any = None
    extras: Dict[str, Any] = {}
    if isinstance(reading, dict):
        unknown = set(reading) - _READING_KEYS
        if unknown:
            raise ValueError(
                f"Reading {slot!r}: unknown key(s) {sorted(unknown)}; "
                "a reading has value, unit, at, quality, model and uncertainty"
            )
        if "value" not in reading:
            raise ValueError(f"Reading {slot!r} needs a 'value'")
        value, unit, at = reading["value"], reading.get("unit"), reading.get("at")
        extras = _reading_quality_fields(slot, reading)
    else:
        value = reading
    entry: Dict[str, Any]
    if whole and isinstance(value, (str, list, tuple, dict)):
        entry = {"value": _whole_value(slot, value)}
    elif whole:
        entry = {"value": _metric_value(slot, value, _CHANNEL_HINT)}
    else:
        entry = {"value": float(_metric_value(slot, value, _SENSOR_HINT))}
    if at is None:
        at = default_at
    if at is not None:
        entry["at"] = _metric_timestamp(at)
    if unit is not None:
        if not isinstance(unit, str):
            raise TypeError(
                f"Reading {slot!r}: unit must be a string, got {type(unit).__name__}"
            )
        if unit.strip():
            entry["unit"] = unit
    entry.update(extras)
    return entry


def _published_value(
    name: str, value: Any, at: Optional[float], quality: Optional[str]
) -> Any:
    """One value of a :meth:`CyberwaveMQTTClient.publish_values` bag, checked.

    A dict with a ``value`` key is a reading and is checked as one: its value is a number or a bool, sent as it is, or a text, a list
    or an object the platform stores whole, up to ``MAX_CHANNEL_VALUE_BYTES``.
    A plain number becomes such a reading ``{"value", "at", "quality"}`` when
    *at* or *quality* is given; it is checked as :func:`_metric_value` checks
    it. A plain text and a bool go as they are (:func:`_channel_text`). Any
    other dict and a list go as they are too, numpy leaves as builtins
    (:func:`_plain_tree`): the platform splits them into one sample per leaf
    (:func:`_check_plain_leaves`). A leaf JSON cannot carry raises ``TypeError``;
    a circular or too deeply nested value raises ``ValueError``, as a reading's does.
    """
    if isinstance(value, dict):
        if "value" in value:
            return _reading_entry(name, value, whole=True)
    if isinstance(value, (dict, list, tuple)):
        # numpy leaves (``list(array)``) as builtins, as a bare number is
        # converted; anything else JSON cannot carry raises here, instead of
        # failing the whole message silently when it is sent.
        try:
            plain = _plain_tree(value)
            _check_plain_leaves(name, plain)
            try:
                json.dumps(plain)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"Channel {name!r}: value must be JSON (texts, numbers, bools, "
                    f"null, lists and objects with text keys): {error}"
                ) from None
        except RecursionError:
            raise ValueError(f"Channel {name!r}: value is nested too deeply") from None
        return plain
    if isinstance(value, str):
        return _channel_text(name, value)
    sample = _metric_value(name, value, _CHANNEL_HINT)
    if isinstance(sample, bool) or (at is None and quality is None):
        return sample
    reading: Dict[str, Any] = {"value": sample}
    if at is not None:
        reading["at"] = at
    if quality is not None:
        reading["quality"] = quality
    return _reading_entry(name, reading, whole=True)


#: The key of the explicit readings form in a ``metrics`` bag.
_READINGS = "readings"


def _readings_form(readings: Any, default_at: Optional[float]) -> Dict[str, Any]:
    """The explicit ``readings`` form of a bag, checked as
    :meth:`CyberwaveMQTTClient.publish_readings` checks a reading, except that
    a text or a bool is allowed: an object of
    sensor id (:func:`_check_slot`) -> a number, a text or a bool, plain or as
    a reading dict (:func:`_reading_entry`), each reading's ``at`` falling back
    to *default_at*. One sample per entry.

    A number goes as a float, as ``publish_readings`` sends it. A text or a
    bool goes as it is: such readings were sent unchecked before and stored
    (shown unjudged under a sensor's name), so they keep working; a text is
    now kept whole up to 16 KB. A list or an object was never a sensor's
    value and raises."""
    if not isinstance(readings, dict):
        raise TypeError(
            "'readings' is the explicit readings form: an object of sensor id "
            f"-> reading, got {type(readings).__name__}. To publish a channel, "
            "give it another name."
        )
    if "value" in readings and len(readings) > 1 and set(readings) <= _READING_KEYS:
        # One reading written straight under the key ({"value": 5, "unit": "C"}):
        # the platform would file its keys as the sensors "value" and "unit".
        # A lone "value" stays allowed: it is a Generic Sensor's slot id.
        raise TypeError(
            "'readings' holds sensor ids, but this looks like one reading "
            f"({sorted(readings)}); put it under its sensor id, e.g. "
            "{'readings': {'temperature': {'value': 21.5, 'unit': 'C'}}}"
        )
    entries: Dict[str, Any] = {}
    for slot, reading in readings.items():
        _check_slot(slot)
        value = reading.get("value") if isinstance(reading, dict) else reading
        # A numpy bool (a pandas column's) is a bool too, not the number 1.0.
        value = _plain_number(value)
        entries[slot] = _reading_entry(
            slot, reading, default_at, whole=isinstance(value, (str, bool))
        )
    return entries


def build_client_id(producer: str, runtime_mode: Optional[str]) -> str:
    """Build a self-describing MQTT client id: ``{producer}_{mode}_{uuid4hex}``.

    ``mode`` is the short runtime-mode token (``live``/``sim``). The id is a
    single MQTT topic level and, because ``producer`` uses a dash rather than
    an underscore, never splits on ``_`` into exactly two segments — the shape
    the backend's recording mirror reserves for ``{start_us}_{end_us}``
    windows. Every payload published by this client carries this id as its
    default ``session_id``.
    """
    mode = "sim" if (runtime_mode or "").startswith("sim") else "live"
    return f"{producer}_{mode}_{uuid.uuid4().hex}"


def _is_numpy(value: Any) -> bool:
    return type(value).__module__ == "numpy" and hasattr(value, "tolist")


def _json_default(value: Any) -> Any:
    """``json.dumps`` hook for numpy values, which ``json`` cannot encode.

    Callers often compute command arguments with numpy/OpenCV (e.g. a distance
    from detected image corners), so a ``numpy.float32`` easily reaches
    ``move_forward()``. Without this hook ``json.dumps`` raises ``TypeError``,
    ``publish()`` logs it and returns False, and the caller only sees "the MQTT
    client refused it". numpy scalars become Python numbers; arrays become lists.
    Detected by module rather than ``isinstance`` so this module never imports numpy.
    """
    if _is_numpy(value):
        return value.tolist()  # scalar -> Python number, array -> (nested) list
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _replace_non_finite(value: Any) -> Any:
    """Recursively replace non-finite floats (``NaN`` / ``inf``) with ``None``.

    ``json.dumps`` defaults to ``allow_nan=True`` and emits the bare tokens
    ``NaN`` / ``Infinity`` / ``-Infinity``, which are NOT valid JSON (RFC 8259).
    A strict consumer — the browser's ``JSON.parse``, the C++/other SDKs — then
    rejects the ENTIRE payload, silently dropping otherwise-valid joint / pose /
    telemetry messages. Producers legitimately end up with non-finite values
    (e.g. a driver forwarding an unmeasured ``NaN`` joint effort), so the MQTT
    wire boundary maps them to ``null`` (a valid JSON marker for "no value")
    rather than letting an invalid document reach subscribers.
    """
    if _is_numpy(value):
        value = value.tolist()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _replace_non_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_replace_non_finite(v) for v in value]
    return value


#: robot.v1.PoseProvenance values a receiver accepts (common/protobuf). On the
#: wire a value is its full name; the SDK also takes the lowercase word after
#: the prefix (``"odometry"``) as input and maps it.
POSE_PROVENANCES: Tuple[str, ...] = get_args(PoseProvenanceName)
_POSE_PROVENANCE_INPUTS = {
    name[len("POSE_PROVENANCE_") :].lower(): name for name in POSE_PROVENANCES
}

SUBSTRATE_SIM = "SUBSTRATE_SIM"
SUBSTRATE_HARDWARE = "SUBSTRATE_HARDWARE"
_SUBSTRATE_INPUTS = {"sim": SUBSTRATE_SIM, "hardware": SUBSTRATE_HARDWARE}


class _FrameTopic(NamedTuple):
    """One frame-state topic: its contract model (the to_json / from_json),
    the ``<quantity>_provenance`` / ``<quantity>_covariance`` prefix, where
    the contract nests the frame's vectors (``nest``, with the input names
    that go there), and what to say about a frame_id other than environment.
    """

    model: Any
    quantity: str
    nest: Optional[str]
    nested: Tuple[str, ...]
    frame_id_hint: str


_FRAME_TOPICS: Dict[str, _FrameTopic] = {
    "frame_poses": _FrameTopic(
        TwinFramePosesPayload,
        "pose",
        "pose",
        ("position", "orientation", "quaternion"),
        "Convert local or navigation-frame poses before publishing, or use the "
        "position/rotation topics and let the backend apply the environment's "
        "own transform.",
    ),
    "frame_twists": _FrameTopic(
        TwinFrameTwistsPayload,
        "twist",
        "twist",
        ("linear", "angular"),
        "Rotate body-frame velocities into the environment frame by the "
        "frame's orientation before publishing.",
    ),
    "frame_accelerations": _FrameTopic(
        TwinFrameAccelerationsPayload,
        "acceleration",
        None,
        (),
        "Rotate body-frame accelerations into the environment frame by the "
        "frame's orientation before publishing.",
    ),
}


def _frame_input(
    index: int, frame: Any, topic: _FrameTopic, default_provenance: Optional[str]
) -> Any:
    """One caller frame in the contract's JSON shape; the model checks it.

    Only the SDK's input conveniences are handled here: ``frame_name`` for
    ``child_frame_id``, vectors at the top level instead of under
    ``topic.nest``, ``quaternion`` for ``orientation``, a bare list of 36
    numbers for the covariance, lowercase provenance words and the default
    provenance.
    """
    if not isinstance(frame, dict):
        return frame
    out = dict(frame)
    if "child_frame_id" not in out and "frame_name" in out:
        out["child_frame_id"] = out.pop("frame_name")
    if topic.nest is not None:
        nested = out.get(topic.nest)
        if nested is None:
            nested = {key: out.pop(key) for key in topic.nested if key in out}
        if isinstance(nested, dict) and "quaternion" in nested:
            nested = {"orientation": nested["quaternion"], **nested}
        out[topic.nest] = nested
    covariance = f"{topic.quantity}_covariance"
    if isinstance(out.get(covariance), (list, tuple)):
        out[covariance] = {"data": list(out[covariance])}
    provenance = f"{topic.quantity}_provenance"
    if provenance in out:
        given = out[provenance]
        if isinstance(given, str):
            out[provenance] = _POSE_PROVENANCE_INPUTS.get(given, given)
    elif default_provenance is not None:
        out[provenance] = default_provenance
    else:
        raise ValueError(
            f"frames[{index}] has no {provenance}. A hardware {topic.quantity} "
            "is an estimate; say which (odometry, slam, gps, ...), per frame or "
            f"with the {provenance} argument."
        )
    return out


def _imu_orientation(value: Any) -> Any:
    """An IMU orientation given as ``(w, x, y, z)``, as the contract's object.

    The wire contract takes a quaternion only as an object, so the SDK reads
    the sequence drivers usually hold. Anything else is passed on as given,
    for :class:`TwinImuPayload` to read and check; the contract itself reads
    ``(x, y, z)`` vectors.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 4:
            raise ValueError(f"orientation must have 4 components, got {len(value)}")
        return dict(zip("wxyz", value))
    return value


def _recorded_envelope(
    *,
    source_subtype: Optional[str],
    producer_instance: Optional[str],
    producer_sequence: Optional[Union[int, str]],
    workload_uuid: Optional[str],
    simulation_time_s: Optional[float],
) -> Dict[str, Any]:
    """The envelope fields of a recorded topic that are set, or ``ValueError``.

    Shared by the frame-state topics and ``imu``. The topic's contract model
    checks their types and ranges; the one rule it leaves to producers is the
    spelling of a string ``producer_sequence``. Vector stores "009" as 9, so
    only the canonical decimal is sent and every producer agrees on one form.
    """
    if isinstance(producer_sequence, str) and not re.fullmatch(
        r"-?(0|[1-9][0-9]*)", producer_sequence
    ):
        raise ValueError(
            "producer_sequence must be a signed 64-bit int or its decimal "
            f"string without leading zeros, got {producer_sequence!r}"
        )
    fields = {
        "source_subtype": source_subtype,
        "producer_instance": producer_instance,
        "producer_sequence": producer_sequence,
        "workload_uuid": workload_uuid,
        "simulation_time_s": simulation_time_s,
    }
    return {k: v for k, v in fields.items() if v is not None}


class CyberwaveMQTTClient:
    """
    Client for Cyberwave MQTT API interactions.

    This client provides methods for publishing and subscribing to MQTT topics
    for digital twin updates, joint states, sensor streams, and more.

    Args:
        mqtt_broker: MQTT broker hostname or IP address
        mqtt_port: MQTT broker port (default: 8883)
        mqtt_username: MQTT username. Left at the default it is derived from
            the API key so authorization checks can identify the session.
        api_key: Cyberwave API key used for MQTT authN/authZ
        mqtt_password: Explicit MQTT password (overrides api_key when provided)
        client_id: Custom MQTT client ID (auto-generated if not provided)
        client_id_prefix: Legacy prefix for auto-generated MQTT client IDs, honored
            verbatim when passed (e.g. by the nav bridge). Prefer ``producer``/
            ``runtime_mode`` for new callers. Keep it to 11 characters or fewer:
            the generated suffix is 12, and 23 bytes is the client id length
            every MQTT 3.1.1 broker must accept. Nothing validates this — a
            longer prefix is only as portable as your broker.
        producer: Short producer name embedded in the self-describing default
            client id (``{producer}_{live|sim}_{uuid4hex}``)
        runtime_mode: Runtime mode used to pick the ``live``/``sim`` token in the
            self-describing default client id
        use_tls: Enable TLS transport for MQTT
        tls_ca_cert: Path to CA certificate bundle for broker verification
        topic_prefix: Prefix for MQTT topics (default: "")
        auto_connect: Automatically connect on initialization (default: True)
        protocol: MQTT protocol version (default: ``mqtt.MQTTv5``).
            Pass ``mqtt.MQTTv311`` for a broker that does not support MQTT v5.
        announce_twin_sessions: Whether publishing state for a twin implicitly
            opens its telemetry session (``connected`` + ``telemetry_start``)
            and :meth:`disconnect` closes it (``disconnected`` +
            ``telemetry_end``). Default ``True``. Pass ``False`` for a client
            that only relays state for a twin whose robot driver or simulator
            owns the session, such as a navigation bridge: its twin-wide
            ``telemetry_end`` would make the media service finalize every
            stream and recording the owner still has open. Sessions started
            explicitly with :meth:`publish_telemetry_start` are still
            announced, and still ended on disconnect.
        max_payload_bytes: Largest payload :meth:`publish` sends, in bytes.
            Anything larger is refused locally and logged, because the broker
            would drop it without telling this client. Defaults to
            ``CYBERWAVE_MQTT_MAX_PAYLOAD_BYTES``, else 32 MiB -- the limit on
            Cyberwave's brokers. Raise it only for a broker configured to
            accept more; 0 turns the check off. Over MQTT 5 a smaller Maximum
            Packet Size announced by the broker applies as well.
        topic_aliases: Use MQTT 5 topic aliases for QoS 0 publishes when the
            broker offers them. Defaults to the ``CYBERWAVE_MQTT_TOPIC_ALIASES``
            environment variable (``1``/``true``/``yes``/``on``), else off.
    """

    def __init__(
        self,
        mqtt_broker: str = "mqtt.cyberwave.com",
        mqtt_port: int = 8883,
        mqtt_username: str = DEFAULT_MQTT_USERNAME,
        api_key: Optional[str] = None,
        mqtt_password: Optional[str] = None,
        client_id: Optional[str] = None,
        client_id_prefix: Optional[str] = None,
        producer: str = "python-sdk",
        runtime_mode: Optional[str] = None,
        use_tls: bool = False,
        tls_ca_cert: Optional[str] = None,
        topic_prefix: str = "",
        auto_connect: bool = False,
        twin_uuids: Optional[List[str]] = None,
        source_type: Optional[str] = SOURCE_TYPE_EDGE,
        protocol: Optional[int] = None,
        announce_twin_sessions: bool = True,
        max_payload_bytes: Optional[int] = None,
        topic_aliases: Optional[bool] = None,
    ):
        self.mqtt_broker = mqtt_broker
        self.max_payload_bytes = _max_payload_bytes(max_payload_bytes)
        # The Maximum Packet Size from the broker's last MQTT 5 CONNACK, or 0
        # when it announced none. paho does not enforce it: a packet over it is
        # a protocol error the broker answers by disconnecting, and at QoS 1
        # paho resends the same packet after every reconnect.
        self._broker_max_packet_size = 0
        self._dropped_publish_reports = _payload_limit.ReportThrottle()
        self.mqtt_port = mqtt_port

        self.api_key = api_key
        self.mqtt_password = mqtt_password

        auth_password = self.mqtt_password or self.api_key
        if not auth_password:
            raise ValueError(
                "api_key or mqtt_password is required for MQTT authentication. "
                "Set CYBERWAVE_API_KEY or pass mqtt_password explicitly"
            )

        self.mqtt_username, _ = resolve_mqtt_credentials(
            mqtt_username, self.mqtt_password, self.api_key
        )

        # Topic prefix (empty by default, can be set for custom deployments)
        self.topic_prefix = topic_prefix

        # Client identity. Precedence: explicit id > legacy prefix (honored
        # verbatim for callers like the nav bridge) > self-describing default.
        #
        # The legacy suffix is 48 bits, not 32. ``publish`` stamps this onto
        # every payload as ``session_id``, and the backend derives a durable
        # clock-domain name from it, so a birthday collision files two unrelated
        # machines as one clock. 32 bits reaches an even chance around 77k
        # process starts; 48 bits puts it past 20M. Held to 12 hex chars so the
        # longest prefix in use ("sdk_sim_") still fits the 23-byte client id
        # every MQTT 3.1.1 broker is required to accept.
        if client_id:
            self.client_id = client_id
        elif client_id_prefix is not None:
            self.client_id = f"{client_id_prefix}{uuid.uuid4().hex[:12]}"
        else:
            self.client_id = build_client_id(producer, runtime_mode)
        # Command ordering must not pool unrelated SDK clients that use the same
        # source_type. Keep this identity across reconnects, but not processes.
        self.publisher_id = f"python-sdk:{uuid.uuid4().hex}"

        self._protocol = protocol if protocol is not None else mqtt.MQTTv5
        # MQTT 5 topic aliases. A telemetry topic is ~65 bytes on the wire and a
        # pose payload is ~150, so repeating the topic on every message spends
        # roughly a quarter of the packet restating a constant. An alias replaces
        # it with a two-byte integer after the first publish.
        #
        # Per *connection* and per *direction*: the broker re-expands the topic
        # before delivering to subscribers, so this shortens the robot's uplink
        # -- the constrained leg -- and changes nothing Vector or the backend
        # sees. The map must therefore be cleared on every reconnect, because the
        # new session has no memory of the old one's numbering.
        #
        # Opt-in for now: the cloud NanoMQ (active on dev and staging) checks
        # its HTTP ACL before resolving an alias and drops alias-only
        # publishes, and only stops offering aliases once its config ships.
        if topic_aliases is None:
            topic_aliases = os.getenv(
                "CYBERWAVE_MQTT_TOPIC_ALIASES", ""
            ).strip().lower() in ("1", "true", "yes", "on")
        self._topic_aliases_enabled = topic_aliases
        self._topic_aliases: dict[str, int] = {}
        self._topic_alias_maximum = 0
        # Bumped by every reset, so a publish that a reset overtook does not
        # record its alias in the new connection's map.
        self._alias_epoch = 0
        # Reentrant: with the network loop stopped, paho writes on the
        # publishing thread, and a write failure calls _on_disconnect -- and
        # so _reset_topic_aliases -- from inside client.publish.
        self._alias_lock = threading.RLock()
        self.client = mqtt.Client(
            callback_api_version=CallbackAPIVersion.VERSION2,
            client_id=self.client_id,  # type: ignore
            protocol=self._protocol,
        )

        self.client.username_pw_set(username=self.mqtt_username, password=auth_password)
        # Port 8883 is the conventional MQTT-over-TLS port.
        self.use_tls = use_tls or self.mqtt_port == 8883
        self.tls_ca_cert = tls_ca_cert
        if self.use_tls:
            self.client.tls_set(
                ca_certs=tls_ca_cert,
                cert_reqs=ssl.CERT_REQUIRED,
            )

        # Connection state
        self.connected = False
        self.disconnect_count = 0
        # Set by connect_in_background(): paho's network thread owns
        # connecting, so another connect() would race it.
        self.connecting_in_background = False
        # True between loop_start() and loop_stop(). While it runs, paho
        # reconnects on its own after a drop, so connect() must not race it.
        self._network_loop_running = False
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 5
        # paho's reconnect backoff before the first credential refusal, restored
        # once the credentials are accepted.
        self._reconnect_delays: dict[str, int] = {}
        # Credential refusals since the last accepted connection, and the last reason.
        self._credential_refusals = 0
        self._credential_refusal_reason = ""

        # Initial-connect resilience. The first CONNACK can be delayed when the
        # broker is briefly overloaded (e.g. a reconnect storm from other
        # clients saturating the auth callback). Rather than failing the whole
        # process after a single short window, retry the connect a bounded
        # number of times with backoff. Tunable for callers that prefer
        # fast-fail via these env vars.
        self._connect_timeout = float(os.getenv("CYBERWAVE_MQTT_CONNECT_TIMEOUT", "10"))
        self._connect_max_attempts = max(
            1, int(os.getenv("CYBERWAVE_MQTT_CONNECT_ATTEMPTS", "3"))
        )

        # Event handlers, keyed per topic by an opaque ``subscriber_key``.
        # ``None`` is the default single-subscriber slot (replace semantics);
        # distinct non-None keys let independent subscribers coexist on one
        # topic. See :meth:`_add_handler` for the rationale.
        self._handlers: Dict[str, Dict[Any, Callable]] = {}

        # Position tracking to avoid duplicate updates
        self._last_positions: Dict[str, Dict[str, float]] = {}

        # Rotation tracking to avoid duplicate updates
        self._last_rotations: Dict[str, Dict[str, float]] = {}

        # Rate limiting
        self._last_update_times: Dict[str, float] = {}
        self._min_update_interval = 0.025  # 40 Hz max
        self._gps_min_update_interval = 0.5  # 2 Hz for GNSS telemetry storage

        # Setup MQTT callbacks
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        # paho calls this at the start of every connect() and reconnect(),
        # including a reconnect() after a drop that never reached
        # on_disconnect (a caller's watchdog, the retry loop in connect()).
        self.client.on_pre_connect = lambda _client, _userdata: (
            self._reset_topic_aliases()
        )
        self.client.on_message = self._on_message
        self.client.on_subscribe = self._on_subscribe
        self.client.on_publish = self._on_publish
        _paho_compat.report_refused_pubrecs(self.client, self._report_refused_publish)

        self.twin_uuids = twin_uuids or []
        self.twin_uuids_with_telemetry_start: List[str] = []
        # See ``announce_twin_sessions`` in the class docstring.
        self.announce_twin_sessions = announce_twin_sessions
        self._telemetry_lock = threading.Lock()  # Thread safety for telemetry tracking
        self._subscription_lock = threading.Lock()
        self._pending_subscriptions: Dict[int, str] = {}
        # Topics whose latest SUBACK on this connection refused them.
        self._rejected_subscriptions: set[str] = set()
        self._subscribe_options: Dict[str, Any] = {}
        # Requested QoS per topic, so a resubscribe on (re)connect keeps it.
        self._subscribe_qos: Dict[str, int] = {}
        self.source_type = source_type

        # MQTT v5 request/response: replies are routed to the waiting request
        # by Correlation Data.
        self._request_lock = threading.Lock()
        self._pending_requests: Dict[bytes, "queue.Queue[Dict[str, Any]]"] = {}
        self._reply_inboxes: set = set()

        # Auto-connect if requested (must happen after all state is initialized)
        if auto_connect:
            self.connect()

    def _get_effective_source_type(self, source_type: Optional[str]) -> str:
        """Resolve and validate the source type for outgoing MQTT messages."""
        effective_source_type = source_type or self.source_type or SOURCE_TYPE_EDGE
        if effective_source_type not in SOURCE_TYPES:
            raise ValueError(
                f"Invalid source_type: {effective_source_type}. Must be one of: "
                f"{SOURCE_TYPES_DISPLAY}"
            )
        return effective_source_type

    @property
    def is_mqtt_v5(self) -> bool:
        """True when the client negotiates MQTT v5 with the broker."""
        return self._protocol == mqtt.MQTTv5

    def _reset_topic_aliases(self, properties: Any = None) -> None:
        """Forget this connection's aliases and adopt the broker's budget.

        Called on every CONNACK, and with no properties on every disconnect
        and at the start of every connect()/reconnect(). An alias is
        meaningless to a broker that did not issue it, so carrying the map
        across a reconnect would publish to whatever topic the *new* session
        happens to have numbered that way. Clearing it before the new socket
        opens covers the time until the next CONNACK, during which a publish
        that passed the ``connected`` check just before the drop would
        otherwise reach the new session with an alias from the old one. The
        pre-connect reset matters because paho's reconnect() does not call
        on_disconnect.

        ``TopicAliasMaximum`` is absent from CONNACK when the broker allows
        none, which the spec defines as zero -- so the default disables the
        feature rather than guessing a budget. The budget also stays zero
        unless aliases were opted into.
        """
        with self._alias_lock:
            self._topic_aliases.clear()
            self._alias_epoch += 1
            maximum = 0
            if (
                self._topic_aliases_enabled
                and self.is_mqtt_v5
                and properties is not None
            ):
                maximum = getattr(properties, "TopicAliasMaximum", 0)
            self._topic_alias_maximum = maximum
            if self._topic_alias_maximum:
                logger.debug(
                    "MQTT 5 topic aliases enabled; broker allows %d",
                    self._topic_alias_maximum,
                )

    def _publish_aliased(self, topic: str, payload: Any, qos: int) -> Any:
        """Hand one message to paho, replacing the topic by its alias when safe.

        First use has to carry the full topic *and* the alias, which is how the
        mapping is established; only later publishes may send an empty topic.
        Three things make that safe, and each was a way to publish an alias
        the broker had never been told about -- a protocol error it answers by
        dropping the connection:

        * **QoS 0 only.** paho keeps QoS 1/2 messages until they are acked and
          resends them after a reconnect with the topic and properties they
          were first published with. An empty topic plus the old session's
          alias is meaningless to the new session, so the broker disconnects,
          paho reconnects and resends the same message, and the client never
          gets past it. QoS 0 is never resent: paho drops what is still queued
          when it reconnects.
        * **One lock around choosing and enqueueing.** Otherwise a second
          thread can see the mapping a first thread just made and enqueue its
          empty-topic publish ahead of the publish that carries the topic.
        * **Only an accepted publish establishes a mapping.** A first use that
          paho refused never reached the broker, so the next publish of that
          topic has to be a first use again.

        ``_alias_lock`` is held across paho's ``publish``. paho takes no lock
        its network thread holds while calling back into this client, so this
        cannot deadlock with a reset on that thread. With the loop stopped,
        paho writes on this thread instead, and a failed write calls
        ``_on_disconnect`` from inside ``publish``. The lock is reentrant for
        that case, and the epoch check keeps the reset that happened there
        from being undone by recording the alias afterwards.
        """
        # Unlocked fast path when aliasing is off (opt-out, MQTT 3.1.1, NanoMQ,
        # a budget of 0); a stale read only means the locked check decides.
        if qos != 0 or not self._topic_alias_maximum:
            return self.client.publish(topic, payload, qos=qos)
        with self._alias_lock:
            if not self._topic_alias_maximum:
                return self.client.publish(topic, payload, qos=qos)
            existing = self._topic_aliases.get(topic)
            if existing is not None:
                return self.client.publish(
                    "", payload, qos=qos, properties=self._alias_properties(existing)
                )
            if len(self._topic_aliases) >= self._topic_alias_maximum:
                # Budget spent. Deliberately not evicting: the topics a driver
                # publishes are a small fixed set, so churn here would mean
                # re-establishing a mapping on nearly every message -- strictly
                # worse than sending the topic.
                return self.client.publish(topic, payload, qos=qos)
            alias = len(self._topic_aliases) + 1
            epoch = self._alias_epoch
            result = self.client.publish(
                topic, payload, qos=qos, properties=self._alias_properties(alias)
            )
            if result.rc == mqtt.MQTT_ERR_SUCCESS and epoch == self._alias_epoch:
                self._topic_aliases[topic] = alias
            return result

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _alias_properties(alias: int) -> Any:
        # Cached: paho only reads the properties when packing the PUBLISH, so
        # one object per alias can be shared by every publish that uses it.
        # Bounded by the broker's budget, at most 65535.
        properties = Properties(PacketTypes.PUBLISH)
        properties.TopicAlias = alias
        return properties

    def _build_subscribe_options(self, *, qos: int, no_local: bool) -> Any | None:
        if not no_local:
            return None
        if not self.is_mqtt_v5:
            logger.debug(
                "no_local subscribe requested but client uses MQTT v3.1.1; "
                "set CYBERWAVE_MQTT_PROTOCOL=5 for broker-side echo filtering"
            )
            return None
        from paho.mqtt.subscribeoptions import SubscribeOptions

        return SubscribeOptions(qos=qos, noLocal=True)

    def _positions_equal(
        self, pos1: Dict[str, float], pos2: Dict[str, float], tolerance: float = 1e-6
    ) -> bool:
        """Compare two position dictionaries with floating point tolerance."""
        if set(pos1.keys()) != set(pos2.keys()):
            return False

        for key in pos1:
            if abs(pos1[key] - pos2[key]) > tolerance:
                return False
        return True

    def _is_rate_limited(self, key: str, min_interval: float | None = None) -> bool:
        """Check if this update is being sent too frequently (uses monotonic clock)."""
        interval = self._min_update_interval if min_interval is None else min_interval
        now = time.monotonic()
        last_time = self._last_update_times.get(key, 0.0)

        if now - last_time < interval:
            return True

        self._last_update_times[key] = now
        return False

    def _add_handler(
        self, topic: str, handler: Callable, subscriber_key: Any = None
    ) -> bool:
        """Register ``handler`` for ``topic`` under ``subscriber_key``.

        Handlers are keyed per topic by ``subscriber_key`` so that:

        * **Re-subscribing under the same key replaces** the prior handler
          in place — no accumulation. This is what kills the WebRTC answer
          storm: ``_subscribe_to_answer()`` runs on every auto-reconnect
          cycle and builds a *fresh* ``on_answer`` closure (a distinct
          object), so identity-based dedup can't catch it. As long as the
          streamer passes a stable key, only one live handler survives.
          Under the old append semantics a single SFU answer fanned out
          into N stale closures (one per reconnect) and the matching
          ``webrtc-candidate`` subscription injected the same ICE candidate
          N times — destabilising aioice's checklist into a "connected but
          no media" zombie state.
        * **Distinct keys coexist** on the same topic. The ``webrtc-answer``
          topic is keyed only by ``twin_uuid``, so a twin running several
          streamers at once (multimedia + video-only + microphone) shares
          it; each registers under its own key and content-filters answers
          it doesn't own. Replace-by-topic would let the last subscriber
          silently evict the others.

        ``subscriber_key=None`` is the default single slot: callers that
        don't opt into coexistence get plain replace semantics.

        Returns ``True`` when this is the first handler for the topic
        (caller should issue a broker-level SUBSCRIBE), ``False`` when the
        topic already had at least one handler (broker subscription is
        still live, no SUBSCRIBE round-trip is needed).
        """
        is_new = topic not in self._handlers
        bucket = self._handlers.setdefault(topic, {})
        if subscriber_key in bucket:
            logger.debug(
                "Replacing handler for topic %s (key=%r, idempotent re-subscribe)",
                topic,
                subscriber_key,
            )
        bucket[subscriber_key] = handler
        return is_new

    def unsubscribe(self, topic: str, subscriber_key: Any = _UNSET) -> None:
        """Unsubscribe from an MQTT topic.

        Idempotent — safe to call even if the topic was never subscribed.

        With no ``subscriber_key`` (default), removes *all* handlers for the
        topic and tears down the broker subscription. When a specific
        ``subscriber_key`` is given, only that subscriber's handler is
        removed; the broker subscription is kept alive as long as other
        subscribers remain on the topic (so unsubscribing one streamer
        doesn't break the others sharing the same ``webrtc-answer`` topic).
        """
        if subscriber_key is not _UNSET:
            bucket = self._handlers.get(topic)
            if bucket is not None:
                bucket.pop(subscriber_key, None)
                if bucket:
                    # Other subscribers still live — keep the broker sub.
                    return
                self._handlers.pop(topic, None)
        else:
            self._handlers.pop(topic, None)
        if self.connected:
            self.client.unsubscribe(topic)

    def _subscription_pending(self, topic: str) -> bool:
        """Whether a SUBSCRIBE for *topic* is still waiting for its SUBACK."""
        with self._subscription_lock:
            return topic in self._pending_subscriptions.values()

    def is_subscribed(self, topic: str) -> bool:
        """Whether the broker has accepted (SUBACK) this client's subscription to *topic*.

        A SUBSCRIBE is not in effect until its SUBACK: a broker that handles
        one client's packets in parallel (NanoMQ) may route a message
        published right after :meth:`subscribe` before the subscription
        exists. Request/response flows (a WebRTC offer and its answer) check
        this before publishing the request, or the response goes to nobody.

        ``True`` once the topic has a handler on the current connection, no
        SUBSCRIBE for it awaits its SUBACK, and the broker did not refuse it.
        """
        if not self.connected or topic not in self._handlers:
            return False
        with self._subscription_lock:
            return (
                topic not in self._pending_subscriptions.values()
                and topic not in self._rejected_subscriptions
            )

    def _match_mqtt_pattern(self, pattern: str, topic: str) -> bool:
        """Match MQTT topic against MQTT pattern (supports + and # wildcards)."""
        # Convert MQTT pattern to regex
        # + matches a single level (any characters except /)
        # # matches zero or more levels (must be at end)

        # Escape special regex characters except + and #
        pattern_escaped = re.escape(pattern)
        # Replace escaped \+ with regex for single level
        pattern_escaped = pattern_escaped.replace(r"\+", r"[^/]+")
        # Replace escaped \# with regex for multi-level (only at end)
        if pattern_escaped.endswith(r"\#"):
            pattern_escaped = pattern_escaped[:-2] + r".*"
        elif r"\#" in pattern_escaped:
            # # can only be at the end in MQTT
            return False

        # Match the pattern
        return bool(re.match(f"^{pattern_escaped}$", topic))

    def _trigger_handlers(self, topic: str, data: Any, message: Any = None):
        """Trigger all handlers for a specific topic.

        Handlers marked with :func:`pass_message` get ``(data, message)``;
        others keep ``(data)`` (exact topic) or ``(topic, data)`` (wildcard
        pattern, when the handler takes two arguments).
        """
        # First, try exact match
        if topic in self._handlers:
            for handler in list(self._handlers[topic].values()):
                try:
                    if wants_message(handler):
                        handler(data, message)
                    else:
                        handler(data)
                except Exception as e:
                    logger.error(f"Error in handler for {topic}: {e}")

        # Then, try pattern matches (for wildcard subscriptions)
        for pattern, handlers in self._handlers.items():
            if pattern != topic and ("+" in pattern or "#" in pattern):
                if self._match_mqtt_pattern(pattern, topic):
                    for handler in list(handlers.values()):
                        try:
                            if wants_message(handler):
                                handler(data, message)
                                continue
                            # Pass both topic and data to handler if it accepts 2 args
                            import inspect

                            sig = inspect.signature(handler)
                            if len(sig.parameters) >= 2:
                                handler(topic, data)
                            else:
                                handler(data)
                        except Exception as e:
                            logger.error(f"Error in handler for pattern {pattern}: {e}")

    def _on_connect(self, client, userdata, flags, rc, *args, **kwargs):
        """Callback when connected to MQTT broker."""
        if getattr(rc, "value", rc) in _CREDENTIALS_REFUSALS:
            self._on_credentials_refused(client, rc)
            return
        if rc == 0:
            self._end_credential_refusals()
            logger.info(
                f"Connected to MQTT broker at {self.mqtt_broker}:{self.mqtt_port}"
            )
            properties = kwargs.get("properties") or (args[0] if args else None)
            # Before ``connected``, so no publish can go out unchecked against it.
            self._adopt_broker_max_packet_size(properties)
            self._reset_topic_aliases(properties)
            self._reconnect_attempts = 0

            # SUBSCRIBEs of the previous connection will never be acked; the
            # resubscribes below register their own mids. ``connected`` flips
            # inside the same lock span as the clear and every resubscribe:
            # ``is_subscribed`` on another thread then either sees the old
            # connection (False) or waits for the span and sees the new
            # SUBSCRIBEs pending. Flipped any earlier, a topic not resubscribed
            # yet reads as acked, and a WebRTC offer sent then loses its answer.
            # Still before the handler snapshot, so a concurrent subscribe()
            # that saw ``connected`` False is covered by the resubscribes.
            with self._subscription_lock:
                self.connected = True
                self._pending_subscriptions.clear()
                self._rejected_subscriptions.clear()
                for topic in list(self._handlers.keys()):
                    options = self._subscribe_options.get(topic)
                    if options is not None:
                        result = client.subscribe(topic, options=options)
                    else:
                        result = client.subscribe(
                            topic, qos=self._subscribe_qos.get(topic, 0)
                        )
                    if result[0] == mqtt.MQTT_ERR_SUCCESS:
                        self._pending_subscriptions[result[1]] = topic
                        logger.debug(
                            "Resubscribe request sent for topic %s (mid=%s)",
                            topic,
                            result[1],
                        )
                    else:
                        logger.error(
                            "Failed to resubscribe to %s: %s", topic, result[0]
                        )
            # Nobody may call connect() again after a background connect, so
            # open the sessions of twins registered while offline here.
            if self.connecting_in_background:
                self._announce_twin_sessions()
        else:
            logger.error(
                f"Failed to connect to MQTT broker at {self.mqtt_broker}:{self.mqtt_port}, return code: {rc}"
            )
            self.connected = False

    def _on_credentials_refused(self, client, rc) -> None:
        """Slow paho's reconnects, which would get the same answer, and say why once."""
        self.connected = False
        if not self._credential_refusals:
            # From paho itself: a caller may have set it there (edge-core does).
            self._reconnect_delays = {
                "min_delay": client._reconnect_min_delay,
                "max_delay": client._reconnect_max_delay,
            }
        self._credential_refusals += 1
        self._credential_refusal_reason = str(rc)
        delay = _CREDENTIALS_RETRY_DELAYS[
            min(self._credential_refusals, len(_CREDENTIALS_RETRY_DELAYS)) - 1
        ]
        client.reconnect_delay_set(min_delay=delay, max_delay=delay)
        if self._credential_refusals == 1:
            logger.error("%s", self._credentials_rejected_error())

    def _end_credential_refusals(self) -> None:
        """Give paho back the backoff it had before the refusals began."""
        if self._credential_refusals:
            self._credential_refusals = 0
            self.client.reconnect_delay_set(**self._reconnect_delays)

    def _credentials_rejected_error(self) -> MQTTCredentialsRejectedError:
        credential = (
            "MQTT password (CYBERWAVE_MQTT_PASSWORD)"
            if self.mqtt_password
            else "API key (CYBERWAVE_API_KEY)"
        )
        return MQTTCredentialsRejectedError(
            f"MQTT broker {self.mqtt_broker}:{self.mqtt_port} rejected the "
            f"credentials ({self._credential_refusal_reason}): check the {credential}"
        )

    def _adopt_broker_max_packet_size(self, properties: Any = None) -> None:
        """Take the Maximum Packet Size from an MQTT 5 CONNACK, if it has one.

        Absent means the broker sets no limit beyond the protocol's own, so the
        default is 0 (no check) rather than a guess.
        """
        maximum = 0
        if self.is_mqtt_v5 and properties is not None:
            try:
                maximum = int(getattr(properties, "MaximumPacketSize", 0) or 0)
            except (TypeError, ValueError):
                maximum = 0
        self._broker_max_packet_size = max(maximum, 0)

    def _on_publish(self, client, userdata, mid, reason_code=None, properties=None):
        """Report a publish the broker acknowledged with a failure reason code.

        Only MQTT 5 carries one -- over 3.1.1 a refused QoS 1 publish is acked
        as a success -- and only QoS 1 and 2 are acknowledged at all. Before
        this, a refusal reached nothing, so "not authorized" or "quota
        exceeded" on a publish was as silent as a success. A QoS 2 refusal
        arrives in the PUBREC, which paho never passes here; it reaches
        ``_report_refused_publish`` through ``_paho_compat`` instead.
        """
        del client, userdata, properties
        self._report_refused_publish(mid, reason_code)

    def _report_refused_publish(self, mid: int, reason_code: Any) -> None:
        """Log ``reason_code`` for publish ``mid`` if it is a failure (128+)."""
        value = getattr(reason_code, "value", reason_code)
        if not isinstance(value, int) or value < 128:
            return
        # paho still holds the message while acking it, topic included.
        messages = getattr(self.client, "_out_messages", None)
        message = messages.get(mid) if isinstance(messages, dict) else None
        topic = getattr(message, "topic", None)
        if not isinstance(topic, str):
            topic = ""
        target = f" to {topic}" if topic else ""
        self._report_dropped_publish(
            f"reason:{value}:{topic}",
            f"MQTT broker refused a publish{target} (mid={mid}): {reason_code} ({value})",
        )

    def _report_dropped_publish(self, key: str, text: str) -> None:
        """Log a dropped publish, at most once per interval for each ``key``."""
        self._dropped_publish_reports.report(key, text, logger.error)

    def _oversize_reason(
        self, topic: str, payload: Any, properties: Any = None
    ) -> Optional[str]:
        """Why the broker would drop this publish for its size, or None if it fits.

        ``properties`` count towards the packet only when they will be sent,
        which is on an MQTT 5 connection.
        """
        return _payload_limit.oversize_reason(
            topic,
            payload,
            max_payload_bytes=self.max_payload_bytes,
            broker_max_packet_size=self._broker_max_packet_size,
            properties=properties if self.is_mqtt_v5 else None,
        )

    def _on_subscribe(self, client, userdata, mid, reason_codes=None, properties=None):
        """Callback when the broker acknowledges a subscription."""
        del client, userdata, properties

        if reason_codes is None:
            codes = []
        elif isinstance(reason_codes, (list, tuple)):
            codes = list(reason_codes)
        else:
            codes = [reason_codes]

        statuses = []
        failed = False
        for code in codes:
            value = getattr(code, "value", code if isinstance(code, int) else None)
            label = str(code)
            statuses.append(f"{label} ({value})" if isinstance(value, int) else label)
            if isinstance(value, int):
                failed = failed or value >= 128

        status_text = ", ".join(statuses) if statuses else "no reason codes"
        # Pop and record the refusal in one lock span, so ``is_subscribed``
        # never sees a refused topic as neither pending nor rejected.
        with self._subscription_lock:
            known_topic = self._pending_subscriptions.pop(mid, None)
            if known_topic is not None:
                if failed:
                    self._rejected_subscriptions.add(known_topic)
                else:
                    self._rejected_subscriptions.discard(known_topic)
        topic = known_topic or f"<unknown mid={mid}>"
        if failed:
            logger.error(
                "SUBACK rejected subscription for %s (mid=%s): %s",
                topic,
                mid,
                status_text,
            )
        else:
            logger.info(
                "SUBACK accepted subscription for %s (mid=%s): %s",
                topic,
                mid,
                status_text,
            )

    def _on_disconnect(self, client, userdata, rc, *args, **kwargs):
        """Callback when disconnected from MQTT broker."""
        self.connected = False
        self.disconnect_count += 1
        # Negotiated per connection; the next CONNACK sets it again.
        self._adopt_broker_max_packet_size()
        self._reset_topic_aliases()

        # In paho-mqtt 2.x with CallbackAPIVersion.VERSION2, rc is a DisconnectFlags object
        # Check if this is an unexpected disconnection
        is_unexpected = False

        # Try to check if rc is a DisconnectFlags object (paho-mqtt 2.x)
        if hasattr(rc, "is_disconnect_packet_from_server"):
            # Normal client-initiated disconnections have is_disconnect_packet_from_server=False
            # Server disconnections or abnormal disconnections have it as True
            is_unexpected = rc.is_disconnect_packet_from_server
        elif isinstance(rc, int):
            # Fallback for paho-mqtt 1.x where rc is an integer (0 = normal, non-0 = unexpected)
            is_unexpected = rc != 0

        if is_unexpected:
            logger.warning(
                f"Unexpected MQTT disconnection - rc: {rc}, reason: {kwargs.get('reason_code', 'Unknown')}, broker: {self.mqtt_broker}:{self.mqtt_port}, client_id: {self.client_id}"
            )
            self._reconnect_attempts += 1
            if self._reconnect_attempts < self._max_reconnect_attempts:
                logger.info(
                    f"Attempting to reconnect ({self._reconnect_attempts}/{self._max_reconnect_attempts})..."
                )
            else:
                logger.error("Max reconnection attempts reached")
        else:
            logger.debug(
                f"Normal MQTT disconnection from {self.mqtt_broker}:{self.mqtt_port}"
            )

    def _on_message(self, client, userdata, msg):
        """Callback when a message is received."""
        try:
            topic = msg.topic
            payload = msg.payload.decode("utf-8")

            # Try to parse as JSON
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                data = payload

            logger.debug(f"Received message on topic {topic}")

            # Trigger handlers for this topic
            self._trigger_handlers(topic, data, msg)

        except Exception as e:
            logger.error(f"Error processing MQTT message: {e}")

    def _handle_twin_update_with_telemetry(
        self,
        twin_uuid: str,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        explicit: bool = False,
    ):
        """
        Handle telemetry start for a twin, ensuring it's only sent once.

        Thread-safe: Uses a lock to prevent duplicate telemetry_start messages
        when called from multiple threads (e.g., main loop + camera worker).
        ``explicit`` marks a caller that asked for the session to start, which
        ``announce_twin_sessions=False`` does not suppress.
        """
        with self._telemetry_lock:
            if twin_uuid not in self.twin_uuids:
                self.twin_uuids.append(twin_uuid)
            if not (explicit or self.announce_twin_sessions):
                return

            already_started = twin_uuid in self.twin_uuids_with_telemetry_start
            logger.debug(
                "_handle_twin_update_with_telemetry: twin=%s already_started=%s "
                "current_tracking_list=%s",
                twin_uuid,
                already_started,
                self.twin_uuids_with_telemetry_start,
            )
            if not already_started:
                self.twin_uuids_with_telemetry_start.append(twin_uuid)
                self._publish_connect_message(twin_uuid)
                self._publish_telemetry_start_message(twin_uuid, metadata)

    def _publish_model(self, topic: str, message: BaseModel) -> bool:
        """Publish a contracts payload model, encoded by ``to_json``."""
        return self.publish(topic, to_json(message))

    def _publish_connect_message(self, twin_uuid: str):
        """Publish connect message to MQTT broker."""
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/telemetry"
        self._publish_model(
            topic, TwinTelemetrySessionPayload(type="connected", timestamp=time.time())
        )

    def _publish_disconnect_message(self, twin_uuid: str):
        """Publish disconnect message to MQTT broker."""
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/telemetry"
        self._publish_model(
            topic,
            TwinTelemetrySessionPayload(type="disconnected", timestamp=time.time()),
        )

    def connect(self):
        """Connect to MQTT broker.

        Retries the initial connect a bounded number of times with backoff so a
        briefly-overloaded broker (delayed CONNACK) does not fail the whole
        process on the first short window. Tunable via
        ``CYBERWAVE_MQTT_CONNECT_TIMEOUT`` (per-attempt seconds) and
        ``CYBERWAVE_MQTT_CONNECT_ATTEMPTS``. A broker that refuses the
        credentials raises :class:`MQTTCredentialsRejectedError` at once.
        """
        if self.connecting_in_background or self._network_loop_running:
            # paho's network thread owns connecting, and keeps reconnecting
            # after a drop; a second attempt would race it, and its failure
            # path (loop_stop) would end that thread. Wait for it instead, so
            # a caller still gets "connected or raised".
            deadline = time.time() + self._connect_timeout
            while (
                not self.connected
                and not self._credential_refusals
                and time.time() < deadline
            ):
                time.sleep(0.5)
            if not self.connected:
                if self._credential_refusals:
                    raise self._credentials_rejected_error()
                raise Exception(
                    "MQTT broker not reachable yet; still retrying in the background"
                )
            self._announce_twin_sessions()
            return
        logger.warning(
            "MQTT connection settings: tls=%s, broker=%s, port=%s, custom_ca=%s",
            self.use_tls,
            self.mqtt_broker,
            self.mqtt_port,
            bool(self.tls_ca_cert),
        )

        timeout = self._connect_timeout
        max_attempts = self._connect_max_attempts
        self.client.loop_start()
        self._network_loop_running = True

        last_error: Optional[Exception] = None
        refusals = self._credential_refusals
        for attempt in range(1, max_attempts + 1):
            try:
                # paho's first call must be connect(); subsequent retries reuse
                # the already-configured socket via reconnect().
                if attempt == 1:
                    self.client.connect(self.mqtt_broker, self.mqtt_port, keepalive=60)
                else:
                    if self.connected:
                        # The previous attempt's CONNACK arrived during the
                        # backoff; reconnect() would tear that session down.
                        logger.debug("Successfully connected to MQTT broker")
                        break
                    self.client.reconnect()
            except Exception as e:
                # Socket-level failure (broker down, DNS, refused connection).
                last_error = e
                logger.warning(
                    "MQTT connect attempt %d/%d failed at socket level: %s",
                    attempt,
                    max_attempts,
                    e,
                )
            else:
                # CONNACK arrives asynchronously; _on_connect flips self.connected.
                start_time = time.time()
                while (
                    not self.connected
                    and self._credential_refusals <= refusals
                    and (time.time() - start_time) < timeout
                ):
                    time.sleep(0.5)
                if self.connected:
                    logger.debug("Successfully connected to MQTT broker")
                    break
                if self._credential_refusals > refusals:
                    # Another attempt would get the same answer.
                    last_error = self._credentials_rejected_error()
                    break
                last_error = Exception(
                    "Failed to connect to MQTT broker within timeout"
                )
                logger.warning(
                    "MQTT CONNACK not received within %ss (attempt %d/%d)",
                    timeout,
                    attempt,
                    max_attempts,
                )

            if attempt < max_attempts:
                time.sleep(min(2.0 * attempt, 5.0))

        if not self.connected:
            self.client.loop_stop()
            self._network_loop_running = False
            # A CONNACK read while loop_stop() let the last cycle finish would
            # leave ``connected`` True with no network thread, and
            # connect_in_background() would then skip starting one.
            with self._subscription_lock:
                self.connected = False
            # Nothing reconnects now, so a later connect_in_background() starts
            # a new episode from its own backoff.
            self._end_credential_refusals()
            if isinstance(last_error, MQTTCredentialsRejectedError):
                raise last_error  # _on_connect logged it
            logger.error(
                "Failed to connect to MQTT broker: %s%s",
                last_error,
                (
                    " (this client uses MQTT v5; if the broker does not support "
                    "it, set CYBERWAVE_MQTT_PROTOCOL=311)"
                    if self.is_mqtt_v5
                    else ""
                ),
            )
            raise last_error or Exception("Failed to connect to MQTT broker")

        self._announce_twin_sessions()

    def _announce_twin_sessions(self) -> None:
        # Send telemetry start message only for twins that haven't received one yet
        # This prevents duplicate telemetry_start messages on reconnection
        # Thread-safe: Uses lock to coordinate with _handle_twin_update_with_telemetry
        # A relay client (announce_twin_sessions=False) leaves that to the owner.
        with self._telemetry_lock:
            for twin_uuid in self.twin_uuids if self.announce_twin_sessions else ():
                if twin_uuid not in self.twin_uuids_with_telemetry_start:
                    self.twin_uuids_with_telemetry_start.append(twin_uuid)
                    self._publish_connect_message(twin_uuid)
                    self._publish_telemetry_start_message(twin_uuid, None)

    def connect_in_background(self) -> None:
        """Keep connecting from paho's network thread until the broker answers.

        For a long-running caller that must not stay offline after
        :meth:`connect` gives up: paho retries with its reconnect backoff, and
        ``_on_connect`` subscribes every handler registered in the meantime.
        """
        # After a dropped connect() paho's thread is already reconnecting.
        if self.connected or self.connecting_in_background or self._network_loop_running:
            return
        self.connecting_in_background = True
        # paho's default backoff grows to 120 s; a broker that comes back
        # after a long outage should be picked up sooner.
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client.on_connect_fail = self._on_background_connect_fail
        try:
            self.client.connect_async(self.mqtt_broker, self.mqtt_port, keepalive=60)
            self.client.loop_start()
            self._network_loop_running = True
        except Exception:
            # Without a network thread nothing would ever clear the flag, and
            # connect() would keep waiting on a retry that isn't running.
            self.connecting_in_background = False
            raise

    def _on_background_connect_fail(self, _client, _userdata) -> None:
        logger.warning(
            "MQTT broker %s:%s still unreachable; retrying in the background",
            self.mqtt_broker,
            self.mqtt_port,
        )

    def disconnect(self):
        """Disconnect from MQTT broker."""

        # Without announce_twin_sessions, end only the sessions this client
        # started explicitly; the rest belong to another publisher.
        twin_uuids = (
            list(self.twin_uuids)
            if self.announce_twin_sessions
            else list(self.twin_uuids_with_telemetry_start)
        )
        for twin_uuid in twin_uuids:
            self._publish_disconnect_message(twin_uuid)
            self.publish_telemetry_end(twin_uuid)
        # After a drop paho's thread is still reconnecting with ``connected``
        # False; it has to be stopped too, or the client comes back online.
        if self.connected or self.connecting_in_background or self._network_loop_running:
            logger.info("Disconnecting from MQTT broker")
            self.client.loop_stop()
            self.client.disconnect()
            self.connected = False
            self.connecting_in_background = False
            self._network_loop_running = False
            self._end_credential_refusals()

    def publish(
        self,
        topic: str,
        message: Dict[str, Any],
        qos: int = 0,
        *,
        properties: Any = None,
    ) -> bool:
        """Return whether the local MQTT client accepted the message.

        This is not a broker acknowledgement or evidence of robot execution.
        Failures remain non-raising for best-effort telemetry callers.

        A payload too large for the broker is refused here and False returned:
        the broker would otherwise drop it, and over MQTT 3.1.1 without telling
        this client. See ``max_payload_bytes`` in the constructor.

        ``properties`` are paho MQTT v5 PUBLISH properties (e.g. Response
        Topic, Correlation Data); they are only sent on a v5 connection.
        """
        if not self.connected:
            logger.warning(f"Cannot publish to {topic}: not connected to MQTT broker")
            return False

        try:
            if isinstance(message, dict):
                message.setdefault("session_id", self.client_id)
                if topic.startswith(
                    f"{self.topic_prefix}cyberwave/twin/"
                ) and topic.endswith("/command"):
                    message.setdefault("publisher_id", self.publisher_id)
            if isinstance(message, dict):
                # Fast path: emit strict JSON (allow_nan=False rejects NaN/inf).
                # Only pay the recursive-sanitize cost when a non-finite value is
                # actually present, so the wire never carries invalid-JSON tokens.
                try:
                    payload = json.dumps(message, allow_nan=False, default=_json_default)
                except ValueError:
                    payload = json.dumps(
                        _replace_non_finite(message), allow_nan=False, default=_json_default
                    )
            else:
                payload = message
            oversize = self._oversize_reason(topic, payload, properties)
            if oversize is not None:
                self._report_dropped_publish(
                    f"topic:{topic}", f"Not publishing to {topic}: {oversize}"
                )
                return False
            unrecorded = _payload_limit.unrecorded_reason(topic, payload)
            if unrecorded is not None:
                self._dropped_publish_reports.report(
                    f"unrecorded:{topic}",
                    f"Publishing to {topic}, but {unrecorded}",
                    logger.warning,
                )
            if properties is not None and self.is_mqtt_v5:
                # Caller-owned v5 properties (Response Topic, Correlation Data)
                # go out as given, without a topic alias added to them.
                result = self.client.publish(
                    topic, payload, qos=qos, properties=properties
                )
            else:
                result = self._publish_aliased(topic, payload, qos)

            if result.rc != mqtt.MQTT_ERR_SUCCESS:
                logger.error(f"Failed to publish to {topic}: {result.rc}")
                return False
            return True
        except Exception as e:
            logger.error(f"Error publishing to {topic}: {e}")
            return False

    def subscribe(
        self,
        topic: str,
        handler: Optional[Callable] = None,
        qos: int = 0,
        *,
        no_local: bool = False,
        subscriber_key: Any = None,
    ):
        """Subscribe to MQTT topic.

        Idempotent w.r.t. ``(topic, subscriber_key)``: re-registering for a
        topic the client is already subscribed to replaces that
        subscriber's prior handler in-place and skips the broker-level
        SUBSCRIBE round-trip (no extra ``mid`` / SUBACK pair), unless it
        asks for a higher QoS (see :meth:`_raise_subscription_qos`). See
        :meth:`_add_handler` for the rationale — without this, every camera
        auto-reconnect cycle added another stale closure to the
        ``webrtc-answer`` / ``webrtc-candidate`` topics, and a single SFU
        answer fanned out into N "Processing answer" log lines plus N
        duplicate ``addIceCandidate`` calls.

        Pass a stable ``subscriber_key`` (e.g. per streamer instance) when
        several independent subscribers must coexist on one topic — they
        share the broker subscription but keep distinct handlers. With the
        default ``subscriber_key=None`` the topic holds a single handler
        that later subscribes replace.

        When ``no_local=True`` and the client uses MQTT v5, the broker
        will not deliver this client's own publications on *topic* (useful
        when publishing and subscribing to ``cyberwave/joint/.../update``).
        """
        # Checked before anything is stored: a bad QoS kept for the
        # resubscribe in ``_on_connect`` would raise on paho's network thread.
        # ``1.0 in (0, 1, 2)`` and ``True in (0, 1, 2)`` hold, so check the type too.
        if type(qos) is not int or qos not in (0, 1, 2):
            raise ValueError(f"Invalid MQTT QoS {qos!r}; expected 0, 1 or 2")
        is_new_topic = True
        if handler:
            is_new_topic = self._add_handler(topic, handler, subscriber_key)

        if not is_new_topic:
            if qos > self._subscribe_qos.get(topic, 0):
                self._raise_subscription_qos(topic, qos)
            return

        self._subscribe_qos[topic] = qos
        options = self._build_subscribe_options(qos=qos, no_local=no_local)
        if options is not None:
            self._subscribe_options[topic] = options
        else:
            self._subscribe_options.pop(topic, None)

        if self.connected:
            # Held across the SUBSCRIBE: the SUBACK can arrive on the network
            # thread before ``subscribe`` returns its mid, and an unregistered
            # mid would leave the topic pending (``is_subscribed`` False) for good.
            with self._subscription_lock:
                if options is not None:
                    result = self.client.subscribe(topic, qos=qos, options=options)
                else:
                    result = self.client.subscribe(topic, qos=qos)
                if result[0] == mqtt.MQTT_ERR_SUCCESS:
                    self._pending_subscriptions[result[1]] = topic
            if result[0] == mqtt.MQTT_ERR_SUCCESS:
                logger.info(
                    "Subscribe request sent for topic: %s (mid=%s), awaiting SUBACK",
                    topic,
                    result[1],
                )
            else:
                logger.error(f"Failed to subscribe to {topic}: {result[0]}")
        else:
            logger.warning(f"Cannot subscribe to {topic}: not connected to MQTT broker")

    def _raise_subscription_qos(self, topic: str, qos: int) -> None:
        """Re-subscribe *topic* at the higher *qos* a later subscriber asked for.

        Keeps the topic's ``no_local``; on MQTT v5 retained messages are not resent.
        """
        with self._subscription_lock:
            # Re-checked under the lock: concurrent raises must never lower it.
            if qos <= self._subscribe_qos.get(topic, 0):
                return
            stored = self._subscribe_options.get(topic)
            no_local = bool(getattr(stored, "noLocal", False))
            self._subscribe_qos[topic] = qos
            options = self._build_subscribe_options(qos=qos, no_local=no_local)
            if options is not None:
                self._subscribe_options[topic] = options
            if not self.connected:
                return  # _on_connect resubscribes at the stored QoS.
            if self.is_mqtt_v5:
                from paho.mqtt.subscribeoptions import SubscribeOptions

                result = self.client.subscribe(
                    topic,
                    options=SubscribeOptions(
                        qos=qos,
                        noLocal=no_local,
                        retainHandling=SubscribeOptions.RETAIN_SEND_IF_NEW_SUB,
                    ),
                )
            else:
                result = self.client.subscribe(topic, qos=qos)
            mid = result[1]
            if result[0] == mqtt.MQTT_ERR_SUCCESS and mid is not None:
                self._pending_subscriptions[mid] = topic
        if result[0] == mqtt.MQTT_ERR_SUCCESS:
            logger.info(
                "Raised subscription QoS for topic %s to %s (mid=%s), awaiting SUBACK",
                topic,
                qos,
                mid,
            )
        else:
            logger.error("Failed to raise subscription QoS for %s: %s", topic, result[0])

    # Telemetry MQTT methods
    def _publish_telemetry_start_message(
        self, twin_uuid: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Build and publish telemetry_start message to MQTT."""
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/telemetry"
        message = TwinTelemetrySessionPayload(
            type="telemetry_start",
            timestamp=time.time(),
            **{
                key: value
                for key, value in (metadata or {}).items()
                if key in ("fps", "observations", "camera_participants")
            },
        )
        logger.info(
            f"Publishing telemetry start message for twin {twin_uuid}: {message}"
        )
        self._publish_model(topic, message)

    def publish_telemetry_start_message(
        self, twin_uuid: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Publish telemetry_start message unconditionally (no already_started check).

        Registers the twin and publishes connect + telemetry_start. Caller is
        responsible for ensuring this is only called once (e.g. scripts manage
        their own "already started" state).

        Args:
            twin_uuid: UUID of the twin
            metadata: Optional dict (e.g. fps, observations, camera_participants)
        """
        with self._telemetry_lock:
            if twin_uuid not in self.twin_uuids:
                self.twin_uuids.append(twin_uuid)
            if twin_uuid not in self.twin_uuids_with_telemetry_start:
                self.twin_uuids_with_telemetry_start.append(twin_uuid)
            self._publish_connect_message(twin_uuid)
            self._publish_telemetry_start_message(twin_uuid, metadata)

    def publish_telemetry_start(
        self, twin_uuid: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Publish telemetry start message via MQTT.

        Registers the twin so no duplicate telemetry_start is sent when joint
        updates or other twin updates trigger _handle_twin_update_with_telemetry.

        Args:
            twin_uuid: UUID of the twin
            metadata: Optional dict (e.g. {"fps": 100, "observations": {"edge_leader": {...}, "edge_follower": {...}}})
        """
        self._handle_twin_update_with_telemetry(twin_uuid, metadata, explicit=True)

    def publish_telemetry_end(
        self,
        twin_uuid: str,
        sensor: str | None = None,
        stream_source: str | None = None,
        stream_instance_id: str | None = None,
    ):
        """Publish telemetry end message via MQTT.

        A twin-wide end (no ``sensor``) also clears the telemetry tracking
        state for this twin, allowing subsequent publish_telemetry_start calls
        to work properly when a new operation (teleoperate/remoteoperate) is
        started. It is idempotent: if telemetry_end was already published for
        this twin (i.e., twin is no longer in tracking list), this call is a
        no-op to avoid sending duplicate telemetry_end messages.

        An end that names a ``sensor`` closes that one stream and is always
        published: a twin streams several sensors (Spot's fisheye and depth),
        and deduplicating by twin dropped every end after the first, leaving
        the other streams' producers and recordings open in the media service.
        It leaves the twin's session tracking alone, because the twin's session
        is still open: otherwise the next state publish would announce
        ``connected`` + ``telemetry_start`` again, and :meth:`disconnect` would
        skip the twin-wide end as a duplicate.
        """
        if sensor:
            logger.info(
                "publish_telemetry_end: twin %s sensor %s (twin session left open)",
                twin_uuid,
                sensor,
            )
            self._publish_telemetry_end_message(
                twin_uuid, sensor, stream_source, stream_instance_id
            )
            return

        # Check and clear tracking state atomically to ensure idempotency.
        # Only publish if the twin was still being tracked (telemetry_start was sent).
        with self._telemetry_lock:
            was_in_list = twin_uuid in self.twin_uuids_with_telemetry_start
            if was_in_list:
                self.twin_uuids_with_telemetry_start.remove(twin_uuid)
            logger.info(
                "publish_telemetry_end: twin %s was_in_tracking_list=%s, "
                "remaining_tracked_twins=%s",
                twin_uuid,
                was_in_list,
                self.twin_uuids_with_telemetry_start,
            )

        # Skip publishing if already ended (idempotent behavior)
        if not was_in_list:
            logger.debug(
                "publish_telemetry_end: skipping duplicate for twin %s (already ended)",
                twin_uuid,
            )
            return

        self._publish_telemetry_end_message(twin_uuid)

    def _publish_telemetry_end_message(
        self,
        twin_uuid: str,
        sensor: str | None = None,
        stream_source: str | None = None,
        stream_instance_id: str | None = None,
    ) -> None:
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/telemetry"
        self._publish_model(
            topic,
            TwinTelemetrySessionPayload(
                type="telemetry_end",
                timestamp=time.time(),
                sensor=sensor or None,
                stream_source=stream_source or None,
                stream_instance_id=stream_instance_id or None,
            ),
        )

    def publish_telemetry_cut(
        self,
        twin_uuid: str,
        source_type: Optional[str] = None,
        sender: str = TELEMETRY_CUT_SENDER,
        source_subtype: str = TELEMETRY_CUT_SOURCE_SUBTYPE,
    ) -> None:
        """Publish a recording-session *hard cut* on the twin's telemetry topic.

        Emits a ``telemetry_end`` immediately followed by a ``telemetry_start``
        (same wall-clock, the start nudged +1ms so it sorts after the end),
        both unconditionally — the SDK's per-client telemetry-start tracking is
        intentionally bypassed.

        This is for a publisher that does NOT own the twin's telemetry session
        (e.g. a workflow recorder node cutting a bounded window into a stream a
        driver is continuously producing):

        * The ``telemetry_end`` closes the currently-open recording window
          precisely. A lone ``telemetry_start`` would instead be dropped by the
          backend's duplicate-start grace when it lands within that window, so
          no cut would be recorded for a short window.
        * The trailing ``telemetry_start`` reopens the session immediately so
          the owning publisher's ongoing samples keep being recorded — never an
          end without a start after it.

        Idempotent-per-client helpers (``publish_telemetry_start`` /
        ``publish_telemetry_end``) are unsuitable here: this client never sent
        the owning ``telemetry_start``, so ``publish_telemetry_end`` would no-op.

        Both messages carry ``recording_boundary: True`` plus ``sender`` /
        ``source_subtype`` attribution, so a consumer can tell this window cut
        apart from a genuine end of telemetry. This matters because the peer
        here is still live: without the marker, media-service's
        ``handle_telemetry_message`` would treat the ``telemetry_end`` as a
        disconnect and drop the twin's producers and consumers, killing the very
        stream being recorded. Recording for that flow is controlled by the
        ``webrtc-command`` ``start_recording`` / ``stop_recording`` pair
        instead. See ``RECORDING_BOUNDARY_KEY``.
        """
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/telemetry"
        now = time.time()
        end_message, start_message = (
            TwinTelemetrySessionPayload(
                type=kind,
                timestamp=at,
                sender=sender,
                source_subtype=source_subtype,
                recording_boundary=True,
                source_type=source_type or None,
            )
            for kind, at in (("telemetry_end", now), ("telemetry_start", now + 0.001))
        )
        logger.info(
            "Publishing telemetry cut (end+start) for twin %s "
            "(source_type=%s, sender=%s, source_subtype=%s)",
            twin_uuid,
            source_type,
            sender,
            source_subtype,
        )
        self._publish_model(topic, end_message)
        self._publish_model(topic, start_message)

    def publish_recording_boundary(
        self,
        twin_uuid: str,
        state: str,
        *,
        stream_source: str,
        stream_instance_id: str,
        observations: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Open (``state="start"``) or close (``"end"``) one recording window.

        For a publisher that switches recording on and off while its streams
        keep running -- a simulator's recording toggle. Sent unconditionally and
        without touching this client's session tracking, like
        :meth:`publish_telemetry_cut`, but one half at a time: turning recording
        off must close the window without reopening it.

        Marked ``recording_boundary`` so media-service keeps the twin's streams
        up (camera recording follows the ``start_recording`` /
        ``stop_recording`` webrtc-commands instead), and stamped with the
        stream identity so the backend scopes and tags the recording.
        ``observations`` (start only) is the state at the window's start, the
        recording's first frame.
        """
        if state not in ("start", "end"):
            raise ValueError(f"state must be 'start' or 'end', got {state!r}")
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/telemetry"
        message = TwinTelemetrySessionPayload(
            type="telemetry_start" if state == "start" else "telemetry_end",
            timestamp=time.time(),
            recording_boundary=True,
            stream_source=stream_source,
            stream_instance_id=stream_instance_id,
            source_type=self.source_type,
            observations=(observations or None) if state == "start" else None,
        )
        logger.info(
            "Publishing recording %s for twin %s (stream_source=%s, instance=%s)",
            state,
            twin_uuid,
            stream_source,
            stream_instance_id,
        )
        self._publish_model(topic, message)

    def publish_connected(self, twin_uuid: str):
        """Publish connected message via MQTT.

        Call this when starting an operation (teleoperate, remoteoperate) to
        indicate the twin is now connected/online.
        """
        self._publish_connect_message(twin_uuid)

    def publish_disconnected(self, twin_uuid: str):
        """Publish disconnected message via MQTT.

        Call this when stopping an operation to indicate the twin is no longer
        actively streaming telemetry.
        """
        self._publish_disconnect_message(twin_uuid)

    # Environment MQTT methods
    def subscribe_environment(
        self, environment_uuid: str, on_update: Optional[Callable] = None
    ):
        """Subscribe to environment updates via MQTT."""
        topic = f"{self.topic_prefix}cyberwave/environment/{environment_uuid}/+"
        self.subscribe(topic, on_update)

    def publish_environment_update(
        self, environment_uuid: str, update_type: str, data: Dict[str, Any]
    ):
        """Publish environment update via MQTT."""
        topic = (
            f"{self.topic_prefix}cyberwave/environment/{environment_uuid}/{update_type}"
        )
        message = {"type": update_type, "data": data, "timestamp": time.time()}
        self.publish(topic, message)

    # Twin MQTT methods
    def subscribe_twin(self, twin_uuid: str, on_update: Optional[Callable] = None):
        """Subscribe to twin updates via MQTT."""
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/+"
        self.subscribe(topic, on_update)

    def update_twin_position(self, twin_uuid: str, position: Dict[str, float]):
        """Update twin position via MQTT."""
        if twin_uuid in self._last_positions:
            if self._positions_equal(self._last_positions[twin_uuid], position):
                logger.debug(f"Position hasn't changed for twin {twin_uuid}")
                return

        rate_key = f"twin:{twin_uuid}:position"
        if self._is_rate_limited(rate_key):
            logger.warning(f"Rate limited for twin {twin_uuid}")
            return

        self._handle_twin_update_with_telemetry(twin_uuid)
        self._last_positions[twin_uuid] = position.copy()

        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/position"
        self._publish_model(
            topic,
            TwinPositionPayload(
                source_type=self._get_effective_source_type(None),
                type="position",
                position=position,
                timestamp=time.time(),
            ),
        )

    def publish_metric(
        self,
        twin_uuid: str,
        channel: str,
        value: Any,
        *,
        timestamp: Optional[float] = None,
        source_type: Optional[str] = None,
    ) -> bool:
        """Publish one sample of a structured metric on ``metrics/{channel}``.

        A metric channel is a timeseries of one scalar: a float, an int, a
        bool or a string of at most ``MAX_METRIC_STRING_LENGTH`` characters.
        The backend stores every sample as a row (``app_twinmetric``) and
        serves the latest value of each channel under ``channels`` in
        ``GET /twins/{uuid}/metrics/latest``. Nothing is sampled, so publish at
        the rate the signal needs. It is the same channel the key ``<channel>``
        of :meth:`publish_metrics` names, so a signal can move between the two
        forms.

        Unlike the bag, a channel sample does not trigger ``metrics``
        workflows, and is not written to the twin's metadata: this form is
        meant for signals too fast for either. This topic carries a number, a
        bool or a short text: send a longer text or a JSON value (a list, an
        object) to the same channel with :meth:`publish_values`.

        Example:
            client.publish_metric(twin_uuid, "arm.gripper.force_n", 12.5)

        Args:
            twin_uuid: Twin the metric belongs to.
            channel: ``.``-separated name, e.g. ``"arm.gripper"``; published on
                ``metrics/arm/gripper``. Every segment must be non-empty and
                free of ``/``, ``+`` and ``#``; at most 120 characters. Not
                ``source_type``, nor ``cyberwave`` or a name under
                ``cyberwave.``: the platform's own channels.
            value: The sample: a float, an int, a bool or a string of at most
                ``MAX_METRIC_STRING_LENGTH`` characters. A numpy scalar is
                converted to the builtin it stands for.
            timestamp: When the value was measured, in Unix seconds (not
                milliseconds), from 2001 to ten years ahead. Defaults to now.
            source_type: Override the client's default source type.

        Returns:
            Whether the local MQTT client accepted the message.

        Raises:
            ValueError: ``channel`` names no channel, ``value`` is a
                non-finite float, a float of ``2**63`` or more in magnitude, an
                int outside 64 bits, a string over the limit or holding a lone
                surrogate (the platform would drop the message), or
                ``timestamp`` is out of range.
            TypeError: ``value`` is not a float, int, bool or str (a list or an
                object goes through :meth:`publish_values`), or ``timestamp``
                is not a number.

        Warns:
            ValueNotStoredWarning: A string holding a NUL, stored with U+FFFD
                in place of each NUL.
        """
        path = _metric_topic_path(channel)
        if isinstance(value, str):
            value = _metric_text(channel, value)
        else:
            value = _metric_value(channel, value)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/metrics/{path}"
        return self._publish_model(
            topic,
            TwinMetricPayload(
                source_type=self._get_effective_source_type(source_type),
                timestamp=_metric_timestamp(timestamp),
                value=value,
            ),
        )

    def publish_values(
        self,
        twin_uuid: str,
        values: Dict[str, Any],
        *,
        at: Optional[float] = None,
        quality: Optional[str] = None,
        timestamp: Optional[float] = None,
        source_type: Optional[str] = None,
    ) -> bool:
        """Publish values of a twin's sensors and channels in one ``metrics`` bag.

        A channel is a named stream of values on a twin. A sensor is a channel
        the twin declares, with a type, a unit, a range and a position. Both go
        in the same bag on ``cyberwave/twin/{uuid}/metrics``: the backend reads
        a key that names a declared scalar sensor of the twin as a reading of
        that sensor (range check, off switch, quality, the declared unit), and
        keeps every other key as a channel. The latest value of each is in
        ``GET /twins/{uuid}/metrics/latest`` and
        ``GET /environments/{uuid}/metrics/latest``.

        A value is a number, a bool, a text, an object or a list, or a reading
        dict ``{"value", "unit"?: str, "at"?: Unix seconds, "quality"?: str,
        "model"?: {"name", "version"}, "uncertainty"?: number}`` (any dict with
        a ``value`` key is checked as one). A reading's value is kept whole, as
        one value of its channel: a number or a bool as it is, or a text, a
        list or an object of at most ``MAX_CHANNEL_VALUE_BYTES`` (16 KB) of
        JSON, so a channel can carry a state such as the tasks a machine is
        running. A plain text is stored up to ``MAX_CHANNEL_TEXT_LENGTH`` (256)
        characters, and a plain object or list is split into one channel per
        leaf (``power.percent``, ``motor_temps.0``). Under a sensor's name a
        number is its reading, a text or a bool is shown as sent, unjudged, and
        a list or an object is never its value: the sensor then shows none
        until its next value, so send such a value under a name of its own.
        ``at`` and ``quality`` given here turn each plain number into a
        reading; other values are sent as they are. On a name the twin does not
        declare, the reading is a channel whose latest value is its value, with
        the reading's unit, time and quality. A key left out means "unchanged",
        never zero. The key ``readings`` is the explicit readings form: sensor
        ids with a number, a text or a bool, plain or as a reading dict,
        checked as :meth:`publish_readings` checks a reading, except that a
        text or a bool is sent as it is (``publish_readings`` takes numbers
        only).

        What the platform would not store as sent, but this call always sent,
        is sent and warned about with a :class:`ValueNotStoredWarning`, once
        per name: a plain text over ``MAX_CHANNEL_TEXT_LENGTH`` characters, a
        leaf of a plain object or list it cannot store (a path over 120
        characters, a text over 256), and a text or a path holding a NUL, which
        it stores with U+FFFD in place of each NUL. Workflows still receive all
        of it. A lone surrogate in any text or path raises: the platform drops
        the whole message that holds one.

        Example:
            client.publish_values(twin_uuid, {
                "inlet_temperature": 21.5,
                "health.cpu": "OK",
                "tasks": {"value": [{"id": "4711", "label": "pick"}]},
            })

        The backend stores every key as a metric row, keeps the bag as one
        telemetry row and fires ``metrics`` workflow triggers on it; only the
        platform keys (``battery``, ...) are also merged into the twin's
        metadata. It keeps up to 200 metrics messages a second per twin on
        average, in bursts of up to 1,000, and drops what goes beyond that,
        so send everything that changed in one call. For a channel with its
        own rate, prefer
        :meth:`publish_metric`.

        Args:
            twin_uuid: Twin the values belong to.
            values: Sensor or channel name -> value. Each name follows the
                rules of :meth:`publish_metric`'s ``channel``.
            at: When the values were measured, in Unix seconds (not
                milliseconds). Set on each plain number, and on each entry of
                ``readings``, as its reading time. The other values without an
                ``at`` of their own take the message's ``timestamp``, which is
                ``at`` unless ``timestamp`` is given too.
            quality: How the plain numbers were obtained: one of
                ``READING_QUALITIES`` (``observed`` is the default for a
                sensor).
            timestamp: The message time, in Unix seconds, from 2001 to ten
                years ahead. Defaults to ``at``, else now.
            source_type: Override the client's default source type (``"edge"``
                in live mode, ``"sim"`` in simulation mode).

        Returns:
            Whether the local MQTT client accepted the message.

        Raises:
            ValueError: ``values`` is empty, a key names no channel, a key of
                ``readings`` no sensor (as in :meth:`publish_readings`), a
                number or a time is out of range or not finite, a reading has
                no ``value`` or an unknown key, ``quality`` is not a known
                label, or a reading's text, list or object is over
                ``MAX_CHANNEL_VALUE_BYTES`` of JSON or holds a NUL or a lone
                surrogate, or a plain text or a leaf of a plain object or list
                holds a lone surrogate.
            TypeError: A value is ``None`` or not one of the types above,
                ``readings`` is not an object or holds a list or an object (a
                sensor's reading is a number, a text or a bool), a reading's
                value is not JSON, or a time is not a number.

        Warns:
            ValueNotStoredWarning: A value the platform will not store is
                sent all the same, as above.
        """
        if not values:
            raise ValueError("values cannot be empty")
        if quality is not None and quality not in READING_QUALITIES:
            raise ValueError(
                f"quality must be one of {', '.join(READING_QUALITIES)}, "
                f"got {quality!r}"
            )
        measured_at = None if at is None else _metric_timestamp(at)
        sent_at = _metric_timestamp(timestamp if timestamp is not None else measured_at)
        bag: Dict[str, Any] = {}
        for name, value in values.items():
            _metric_topic_path(name)
            if name == _READINGS:
                # The backend reads this object's keys as sensor ids: the
                # explicit readings form, checked as publish_readings checks it.
                bag[name] = _readings_form(value, measured_at)
            else:
                bag[name] = _published_value(name, value, measured_at, quality)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/metrics"
        message: Dict[str, Any] = {
            "source_type": self._get_effective_source_type(source_type),
            "timestamp": sent_at,
            "metrics": bag,
        }
        return self.publish(topic, message)

    def publish_metrics(
        self,
        twin_uuid: str,
        metrics: Dict[str, Any],
        *,
        at: Optional[float] = None,
        quality: Optional[str] = None,
        timestamp: Optional[float] = None,
        source_type: Optional[str] = None,
    ) -> bool:
        """Alias of :meth:`publish_values`, kept for existing callers.

        Same bag, same rules: a key that names a declared scalar sensor of the
        twin is a reading of it, every other key is a channel, and a reading's
        text, list or object is kept whole.

        Example:
            client.publish_metrics(twin_uuid, {"battery": 87, "tasks": {"value": []}})
        """
        return self.publish_values(
            twin_uuid,
            metrics,
            at=at,
            quality=quality,
            timestamp=timestamp,
            source_type=source_type,
        )

    def publish_readings(
        self,
        twin_uuid: str,
        readings: Dict[str, Any],
        *,
        timestamp: Optional[float] = None,
        source_type: Optional[str] = None,
    ) -> bool:
        """Publish readings of a twin's sensors in the explicit ``metrics.readings`` bag.

        Each key is a sensor: the ``parameters.id`` of one of the twin's
        sensors (a Generic Sensor's is ``"value"``). Each value is a number, or
        a dict ``{"value": number, "unit"?: str, "at"?: Unix seconds,
        "quality"?: str, "model"?: {"name", "version"}, "uncertainty"?:
        number}``: a sensor's reading is a number, never a text or a JSON value
        (those go to a channel, :meth:`publish_values`). ``quality`` says how
        the value was obtained: ``observed``
        (the default), ``derived`` (computed from other readings),
        ``predicted`` (a model's forecast, with ``model`` and optionally
        ``uncertainty``), ``interpolated`` or ``invalid`` (stored and shown,
        never out of range, left out of data windows). Leave ``unit`` out to
        use the unit declared on the sensor; a reading's own unit is shown as
        is, never converted. The backend checks each reading against the
        sensor's operating range and shows it in Live values.

        For a declared sensor this is equivalent to :meth:`publish_values`,
        which sends the same reading as a top-level key of the bag; an entry
        here wins over a top-level key of the same name. Prefer
        :meth:`publish_values` (``twin.publish``): it takes sensors and
        channels in one call.

        Example:
            client.publish_readings(twin_uuid, {"inlet_temperature": 21.5})

        Args:
            twin_uuid: Twin the readings belong to.
            readings: Sensor id -> number, or a reading dict.
            timestamp: When the message is sent, in Unix seconds. Defaults to
                now; also the ``at`` of a reading that gives none.
            source_type: Override the client's default source type (``"edge"``
                for the real device, ``"sim"`` next to a running simulation).

        Returns:
            Whether the local MQTT client accepted the message.

        Raises:
            ValueError: ``readings`` is empty, a sensor id is empty, longer
                than 120 characters, ``source_type``, holds a NUL or a lone
                surrogate, or is ``cyberwave`` or under ``cyberwave.`` (the
                platform's own), a reading has no ``value`` or an unknown key,
                or a value or time is out of range or not finite.
            TypeError: A value is not a number or a unit is not a string.
        """
        if not readings:
            raise ValueError("readings cannot be empty")
        sent_at = _metric_timestamp(timestamp)
        bag: Dict[str, SensorReading] = {}
        for slot, reading in readings.items():
            _check_slot(slot)
            bag[slot] = _reading_entry(slot, reading, sent_at)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/metrics"
        return self._publish_model(
            topic,
            TwinMetricsPayload(
                source_type=self._get_effective_source_type(source_type),
                timestamp=sent_at,
                metrics={"readings": bag},
            ),
        )

    def publish_frame_poses(
        self,
        twin_uuid: str,
        frames: List[Dict[str, Any]],
        *,
        substrate: Optional[str] = None,
        pose_provenance: Optional[str] = None,
        frame_id: str = "environment",
        source_subtype: Optional[str] = None,
        producer_instance: Optional[str] = None,
        producer_sequence: Optional[Union[int, str]] = None,
        workload_uuid: Optional[str] = None,
        simulation_time_s: Optional[float] = None,
    ) -> bool:
        """Publish environment-frame poses for one or more robot frames.

        Optional, for a driver or simulator that knows where its frames are
        (a camera mount, an end effector) better than the base pose and joint
        state alone say. Each message is recorded as one ``twin_frame_poses``
        telemetry event, so publish at the rate you want stored, not at your
        control loop's frequency: the backend keeps at most five messages per
        second per twin on each frame topic and drops the rest. The SDK
        itself does not rate-limit.

        The message is the ``cyberwave.mqtt.twin.v1.TwinFramePosesPayload``
        contract: a ``header`` (wall-clock stamp, frame, twin, substrate) and
        one entry per pose, each saying how the pose was obtained. The backend
        drops a message that breaks any rule whole, so this checks them all
        and raises instead of sending.

        Args:
            twin_uuid: Twin the poses belong to.
            frames: One or more entries, each ``{"child_frame_id": str,
                "position": {"x","y","z"}, "orientation": {"x","y","z","w"}}``
                with finite numbers for every component. ``frame_name`` is
                accepted for ``child_frame_id``, ``quaternion`` for
                ``orientation``, and both may sit under ``pose`` as on the
                wire. An entry may carry its own ``pose_provenance`` and a
                ``pose_covariance`` (36 numbers, row-major over x, y, z, rx,
                ry, rz; leave it out when you do not estimate it). The same
                frame may appear once per provenance.
            substrate: ``"sim"`` or ``"hardware"`` (or ``SUBSTRATE_SIM`` /
                ``SUBSTRATE_HARDWARE``). Defaults from the client's source
                type: ``sim``/``sim_tele`` is a simulator, ``edit`` has to say,
                anything else is hardware.
            pose_provenance: How the poses were obtained, for every entry that
                does not say: a ``POSE_PROVENANCE_*`` name or its lowercase word
                (``"odometry"``, ``"slam"``, ``"gps"``...). Defaults to
                ground truth for a simulator; hardware has to say, and may not
                claim ground truth.
            frame_id: Must be ``"environment"``. A local or navigation-frame
                pose would place the frame in a visibly wrong world, so the
                backend drops anything else rather than assuming -- and this
                fails at the call site instead.
            source_subtype: Component that produced the poses, e.g. ``mujoco``.
            producer_instance: Stable for one process boot. Defaults to the
                MQTT client id; also the stamp's ``clock_id``.
            producer_sequence: Monotonic counter per (producer, twin), so loss
                is measurable: a signed 64-bit int, or its decimal string
                without leading zeros.
            workload_uuid: Simulation workload the poses belong to.
            simulation_time_s: Simulation clock at the sample, in seconds.

        Returns:
            Whether the local MQTT client accepted the message.

        Raises:
            ValueError: ``twin_uuid`` is not a UUID, ``frames`` is empty, a
                frame is malformed, a provenance or substrate is unknown, an
                envelope field has the wrong type, ``producer_sequence`` is
                outside int64, or the frames break a contract rule. Nothing is
                sent.
        """
        return self._publish_frame_states(
            "frame_poses",
            twin_uuid,
            frames,
            substrate=substrate,
            provenance=pose_provenance,
            frame_id=frame_id,
            source_subtype=source_subtype,
            producer_instance=producer_instance,
            producer_sequence=producer_sequence,
            workload_uuid=workload_uuid,
            simulation_time_s=simulation_time_s,
        )

    def publish_frame_twists(
        self,
        twin_uuid: str,
        frames: List[Dict[str, Any]],
        *,
        substrate: Optional[str] = None,
        twist_provenance: Optional[str] = None,
        frame_id: str = "environment",
        source_subtype: Optional[str] = None,
        producer_instance: Optional[str] = None,
        producer_sequence: Optional[Union[int, str]] = None,
        workload_uuid: Optional[str] = None,
        simulation_time_s: Optional[float] = None,
    ) -> bool:
        """Publish environment-frame velocities for one or more robot frames.

        The rate companion of :meth:`publish_frame_poses`, with its envelope,
        provenance rules and rate limit, as the
        ``cyberwave.mqtt.twin.v1.TwinFrameTwistsPayload`` contract on
        ``cyberwave/twin/{uuid}/frame_twists``. Each message is recorded as one
        ``twin_frame_twists`` telemetry event; the backend keeps at most five
        per second per twin, separately from the twin's frame poses.

        A twist here is the velocity of the frame's origin relative to the
        environment, in environment axes: ``linear`` is the time derivative of
        the frame's position as frame_poses reports it. Rotate a body-frame
        twist (what wheel odometry and most drivers produce) by the frame's
        orientation first; nothing downstream can tell the two apart.

        Args:
            twin_uuid: Twin the velocities belong to.
            frames: One or more entries, each ``{"child_frame_id": str,
                "linear": {"x","y","z"}, "angular": {"x","y","z"}}`` in m/s and
                rad/s, with finite numbers for every component. ``frame_name``
                is accepted for ``child_frame_id``, and ``linear``/``angular``
                may sit under ``twist`` as on the wire. An entry may carry its
                own ``twist_provenance`` and a ``twist_covariance`` (36
                numbers, row-major over vx, vy, vz, wx, wy, wz). The same frame
                may appear once per provenance.
            substrate: As :meth:`publish_frame_poses` takes it.
            twist_provenance: How the velocities were obtained, for every entry
                that does not say, with ``pose_provenance``'s values and rules:
                ground truth by default on a simulator; hardware has to say
                (``"odometry"`` for wheel, leg or IMU motion sensing, ``"gps"``
                for a receiver's Doppler velocity...).
            frame_id: Must be ``"environment"``.
            source_subtype, producer_instance, producer_sequence,
            workload_uuid, simulation_time_s: Envelope fields, as
                :meth:`publish_frame_poses` takes them.

        Returns:
            Whether the local MQTT client accepted the message.

        Raises:
            ValueError: As :meth:`publish_frame_poses`. Nothing is sent.
        """
        return self._publish_frame_states(
            "frame_twists",
            twin_uuid,
            frames,
            substrate=substrate,
            provenance=twist_provenance,
            frame_id=frame_id,
            source_subtype=source_subtype,
            producer_instance=producer_instance,
            producer_sequence=producer_sequence,
            workload_uuid=workload_uuid,
            simulation_time_s=simulation_time_s,
        )

    def publish_frame_accelerations(
        self,
        twin_uuid: str,
        frames: List[Dict[str, Any]],
        *,
        substrate: Optional[str] = None,
        acceleration_provenance: Optional[str] = None,
        frame_id: str = "environment",
        source_subtype: Optional[str] = None,
        producer_instance: Optional[str] = None,
        producer_sequence: Optional[Union[int, str]] = None,
        workload_uuid: Optional[str] = None,
        simulation_time_s: Optional[float] = None,
    ) -> bool:
        """Publish environment-frame accelerations for one or more robot frames.

        The second-derivative companion of :meth:`publish_frame_poses`, with
        its envelope, provenance rules and rate limit, as the
        ``cyberwave.mqtt.twin.v1.TwinFrameAccelerationsPayload`` contract on
        ``cyberwave/twin/{uuid}/frame_accelerations``. Each message is
        recorded as one ``twin_frame_accelerations`` telemetry event; the
        backend keeps at most five per second per twin, separately from the
        twin's frame poses and twists.

        Each entry is the time derivative of the frame's twist as
        :meth:`publish_frame_twists` sends it, in environment axes, with
        gravity excluded: a frame at rest reads zero. A raw accelerometer
        reading (specific force, +9.81 m/s² up at rest) belongs on the twin's
        ``imu`` topic; rotate it into the environment frame and add gravity
        back before sending it here.

        Args:
            twin_uuid: Twin the accelerations belong to.
            frames: One or more entries, each ``{"child_frame_id": str,
                "linear_acceleration": {"x","y","z"},
                "angular_acceleration": {"x","y","z"}}`` in m/s² and rad/s²,
                with finite numbers for every component. ``frame_name`` is
                accepted for ``child_frame_id``. An entry may carry its own
                ``acceleration_provenance`` and an ``acceleration_covariance``
                (36 numbers, row-major over ax, ay, az, alpha_x, alpha_y,
                alpha_z). The same frame may appear once per provenance.
            substrate: As :meth:`publish_frame_poses` takes it.
            acceleration_provenance: How the accelerations were obtained, for
                every entry that does not say, with ``pose_provenance``'s
                values and rules.
            frame_id: Must be ``"environment"``.
            source_subtype, producer_instance, producer_sequence,
            workload_uuid, simulation_time_s: Envelope fields, as
                :meth:`publish_frame_poses` takes them.

        Returns:
            Whether the local MQTT client accepted the message.

        Raises:
            ValueError: As :meth:`publish_frame_poses`. Nothing is sent.
        """
        return self._publish_frame_states(
            "frame_accelerations",
            twin_uuid,
            frames,
            substrate=substrate,
            provenance=acceleration_provenance,
            frame_id=frame_id,
            source_subtype=source_subtype,
            producer_instance=producer_instance,
            producer_sequence=producer_sequence,
            workload_uuid=workload_uuid,
            simulation_time_s=simulation_time_s,
        )

    def _publish_frame_states(
        self,
        leaf: str,
        twin_uuid: str,
        frames: List[Dict[str, Any]],
        *,
        substrate: Optional[str],
        provenance: Optional[str],
        frame_id: str,
        source_subtype: Optional[str],
        producer_instance: Optional[str],
        producer_sequence: Optional[Union[int, str]],
        workload_uuid: Optional[str],
        simulation_time_s: Optional[float],
    ) -> bool:
        """Check and send one message on ``frame_poses`` or a companion topic.

        The SDK's defaults and input names are resolved here; the message is
        then encoded through the topic's contract model, which applies every
        rule the backend applies (``ValueError`` naming the field otherwise).
        """
        topic = _FRAME_TOPICS[leaf]
        try:
            uuid.UUID(str(twin_uuid))
        except ValueError:
            raise ValueError(f"twin_uuid must be a UUID, got {twin_uuid!r}") from None
        if frame_id != "environment":
            raise ValueError(
                f"frame_id must be 'environment', got {frame_id!r}. "
                f"{topic.frame_id_hint}"
            )
        if substrate is None:
            source_type = self._get_effective_source_type(None)
            if source_type in (SOURCE_TYPE_SIM, SOURCE_TYPE_SIM_TELE):
                substrate = SUBSTRATE_SIM
            elif source_type == SOURCE_TYPE_EDIT:
                raise ValueError(
                    "substrate is required for an 'edit' client: pass 'sim' or "
                    "'hardware'"
                )
            else:
                substrate = SUBSTRATE_HARDWARE
        if isinstance(substrate, str):
            substrate = _SUBSTRATE_INPUTS.get(substrate, substrate)
        if substrate not in (SUBSTRATE_SIM, SUBSTRATE_HARDWARE):
            raise ValueError(
                "substrate must be 'sim', 'hardware', 'SUBSTRATE_SIM' or "
                f"'SUBSTRATE_HARDWARE', got {substrate!r}"
            )
        if isinstance(provenance, str):
            provenance = _POSE_PROVENANCE_INPUTS.get(provenance, provenance)
        elif provenance is None and substrate == SUBSTRATE_SIM:
            provenance = POSE_PROVENANCE_GROUND_TRUTH
        envelope = _recorded_envelope(
            source_subtype=source_subtype,
            producer_instance=producer_instance,
            producer_sequence=producer_sequence,
            workload_uuid=workload_uuid,
            simulation_time_s=simulation_time_s,
        )

        # An empty instance falls back to the client id; any other value goes
        # to the model, which refuses a non-string.
        instance = (
            self.client_id if producer_instance in (None, "") else producer_instance
        )
        message = topic.model.model_validate(
            {
                **envelope,
                "header": {
                    "stamp": {
                        "value_nanos": str(time.time_ns()),
                        "clock": "CLOCK_DOMAIN_REALTIME",
                        "clock_id": instance,
                    },
                    "frame_id": frame_id,
                    "twin_uuid": str(twin_uuid),
                    "substrate": substrate,
                },
                "frames": [
                    _frame_input(index, frame, topic, provenance)
                    for index, frame in enumerate(frames or ())
                ],
                "producer_instance": instance,
            }
        )
        return self._publish_model(
            f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/{leaf}", message
        )

    def publish_imu(
        self,
        twin_uuid: str,
        *,
        angular_velocity: Optional[Any] = None,
        linear_acceleration: Optional[Any] = None,
        orientation: Optional[Any] = None,
        sensor_id: Optional[str] = None,
        coordinate_frame: str = "environment",
        timestamp: Optional[float] = None,
        source_type: Optional[str] = None,
        source_subtype: Optional[str] = None,
        producer_instance: Optional[str] = None,
        producer_sequence: Optional[Union[int, str]] = None,
        workload_uuid: Optional[str] = None,
        simulation_time_s: Optional[float] = None,
    ) -> bool:
        """Publish one IMU sample.

        Each message is recorded as one ``twin_imu_update`` telemetry event and
        the backend keeps at most ten per second per twin, dropping the rest, so
        publish at the rate you want stored; ``twin.imu`` readers see every
        message regardless.

        Args:
            twin_uuid: Twin the IMU is on.
            angular_velocity: Gyro reading in the sensor frame, rad/s, as
                ``{"x","y","z"}`` or ``(x, y, z)``.
            linear_acceleration: Accelerometer reading in the sensor frame,
                m/s^2 with gravity included (about +9.81 up at rest), as
                ``{"x","y","z"}`` or ``(x, y, z)``.
            orientation: The sensor's orientation in the environment frame, as
                ``{"w","x","y","z"}`` or ``(w, x, y, z)``. Leave it out unless
                you know it: a fused estimate whose yaw starts at the boot
                heading is not an environment orientation.
            sensor_id: Which of the twin's IMUs this is (its capability ``id``).
            coordinate_frame: Must be ``"environment"``; the backend drops
                anything else.
            timestamp: Unix seconds the sample was taken, if the hardware
                stamps it; defaults to now.
            source_type: Override the client's default source type.
            source_subtype: Component that produced the sample, e.g. ``mujoco``.
            producer_instance: Stable for one process boot, so a restart reads
                as a new producer rather than a gap. Sent only when given.
            producer_sequence: Monotonic counter per (producer, twin), shared by
                the twin's IMUs, so loss is measurable from the recorded rows: a
                signed 64-bit int, or its decimal string without leading zeros.
            workload_uuid: Simulation workload the sample belongs to.
            simulation_time_s: Simulation clock at the sample, in seconds.

        Returns:
            Whether the local MQTT client accepted the message.

        Raises:
            ValueError: ``twin_uuid`` is not a UUID, neither vector is given,
                a component is not a finite number, or an envelope field has the
                wrong type or range. The backend would drop or mark the sample,
                so nothing is sent.
        """
        try:
            uuid.UUID(str(twin_uuid))
        except ValueError:
            raise ValueError(f"twin_uuid must be a UUID, got {twin_uuid!r}") from None
        if coordinate_frame != "environment":
            raise ValueError(
                f"coordinate_frame must be 'environment', got {coordinate_frame!r}. "
                "Leave orientation out if it is not in the environment frame."
            )
        if angular_velocity is None and linear_acceleration is None:
            raise ValueError(
                "an IMU sample needs angular_velocity, linear_acceleration or both"
            )
        if timestamp is not None and (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
        ):
            raise ValueError(f"timestamp must be a finite number, got {timestamp!r}")
        envelope = _recorded_envelope(
            source_subtype=source_subtype,
            producer_instance=producer_instance,
            producer_sequence=producer_sequence,
            workload_uuid=workload_uuid,
            simulation_time_s=simulation_time_s,
        )
        effective_source_type = self._get_effective_source_type(source_type)

        message = TwinImuPayload.model_validate(
            {
                **envelope,
                "source_type": effective_source_type,
                "timestamp": float(timestamp) if timestamp is not None else time.time(),
                "sensor_id": None if sensor_id is None else str(sensor_id),
                "angular_velocity": angular_velocity,
                "linear_acceleration": linear_acceleration,
                "orientation": _imu_orientation(orientation),
                # The frame only means something with an orientation in it.
                "coordinate_frame": None if orientation is None else coordinate_frame,
            }
        )
        return self._publish_model(
            f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/imu", message
        )

    def update_twin_rotation(self, twin_uuid: str, rotation: Dict[str, float]):
        """Update twin rotation via MQTT."""
        if twin_uuid in self._last_rotations:
            if self._positions_equal(self._last_rotations[twin_uuid], rotation):
                logger.debug(f"Rotation hasn't changed for twin {twin_uuid}")
                return

        rate_key = f"twin:{twin_uuid}:rotation"
        if self._is_rate_limited(rate_key):
            logger.warning(f"Rate limited for twin {twin_uuid}")
            return

        self._handle_twin_update_with_telemetry(twin_uuid)
        self._last_rotations[twin_uuid] = rotation.copy()

        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/rotation"
        self._publish_model(
            topic,
            TwinRotationPayload(
                source_type=self._get_effective_source_type(None),
                type="rotation",
                rotation=rotation,
                timestamp=time.time(),
            ),
        )

    def update_twin_scale(self, twin_uuid: str, scale: Dict[str, float]):
        """Update twin scale via MQTT."""
        rate_key = f"twin:{twin_uuid}:scale"
        if self._is_rate_limited(rate_key):
            return

        self._handle_twin_update_with_telemetry(twin_uuid)

        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/scale"
        self._publish_model(
            topic,
            TwinScalePayload(
                source_type=self._get_effective_source_type(None),
                type="scale",
                scale=scale,
                timestamp=time.time(),
            ),
        )

    def update_twin_gps(
        self,
        twin_uuid: str,
        latitude: float,
        longitude: float,
        altitude: Optional[float] = None,
        *,
        satellite_count: Optional[int] = None,
        signal_level: Optional[int] = None,
        compass_heading: Optional[float] = None,
        horizontal_accuracy: Optional[float] = None,
        vertical_accuracy: Optional[float] = None,
        fix_type: Optional[str] = None,
        source_type: Optional[str] = None,
    ):
        """
        Publish raw GPS data for a twin.

        The GPS payload is stored as a ``twin_gps_update`` telemetry event.
        It does **not** update the twin's rendered position — use
        ``update_twin_position`` for that.

        Args:
            twin_uuid: UUID of the twin.
            latitude: WGS-84 latitude in decimal degrees.
            longitude: WGS-84 longitude in decimal degrees.
            altitude: Altitude in meters (MSL or HAE depending on receiver).
                None, the default, when the receiver reports none; the
                message then leaves it out, because absent is not zero (a 0.0
                puts a twin placed by GPS altitude under its anchor plane).
            satellite_count: Number of satellites used in fix.
            signal_level: GPS signal quality level (receiver-specific).
            compass_heading: Compass heading in degrees (0-360).
            horizontal_accuracy: Horizontal accuracy estimate in meters.
            vertical_accuracy: Vertical accuracy estimate in meters.
            fix_type: Fix type string (e.g. ``'3d'``, ``'rtk_fixed'``).
            source_type: Override the default source type.
        """
        effective_source_type = self._get_effective_source_type(source_type)

        if fix_type == "none":
            return

        rate_key = f"twin:{twin_uuid}:gps"
        if self._is_rate_limited(rate_key, self._gps_min_update_interval):
            logger.debug(f"GPS rate limited for twin {twin_uuid}")
            return

        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/gps"
        self._publish_model(
            topic,
            TwinGpsPayload(
                source_type=effective_source_type,
                latitude=latitude,
                longitude=longitude,
                altitude=altitude,
                timestamp=time.time(),
                satellite_count=satellite_count,
                signal_level=signal_level,
                compass_heading=compass_heading,
                horizontal_accuracy=horizontal_accuracy,
                vertical_accuracy=vertical_accuracy,
                fix_type=fix_type,
            ),
        )

    # Joint state MQTT methods
    def subscribe_twin_joint_states(
        self, twin_uuid: str, on_update: Optional[Callable] = None
    ):
        """Subscribe to twin joint states via MQTT."""
        topic = f"{self.topic_prefix}cyberwave/joint/{twin_uuid}/+"
        self.subscribe(topic, on_update)

    def update_joint_state(
        self,
        twin_uuid: str,
        joint_name: str,
        position: Optional[float] = None,
        velocity: Optional[float] = None,
        effort: Optional[float] = None,
        timestamp: Optional[float] = None,
        source_type: Optional[str] = None,
        acceleration: Optional[float] = None,
    ):
        """
        Update joint state via MQTT.

        Args:
            twin_uuid: UUID of the twin
            joint_name: Name of the joint
            position: Joint position (radians for revolute, meters for prismatic)
            velocity: Joint velocity
            effort: Joint effort (N·m for revolute, N for prismatic)
            timestamp: Unix timestamp (defaults to current time)
            source_type: Source type for the message. Must be one of:
                SOURCE_TYPE_EDGE, SOURCE_TYPE_TELE, SOURCE_TYPE_EDIT, SOURCE_TYPE_SIM.
                Defaults to SOURCE_TYPE_EDGE (SDKs run on edge devices by default).
                Users can override this to use any source type they need.
            acceleration: Joint acceleration (rad/s² for revolute, m/s² for
                prismatic). Omitted from the message when None.
        """
        effective_source_type = self._get_effective_source_type(source_type)

        rate_key = f"joint:{twin_uuid}:{joint_name}"
        if self._is_rate_limited(rate_key):
            return

        self._handle_twin_update_with_telemetry(twin_uuid)

        joint_state = JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            effort=effort,
        )

        topic = f"{self.topic_prefix}cyberwave/joint/{twin_uuid}/update"
        logger.debug(
            f"Publishing joint state for {twin_uuid} {joint_name}: {joint_state} (source_type: {effective_source_type})"
        )

        self._publish_model(
            topic,
            JointStatePayload(
                source_type=effective_source_type,
                type="joint_state",
                joint_name=joint_name,
                joint_state=joint_state,
                timestamp=timestamp or time.time(),
            ),
        )

    def update_joints_state(
        self,
        twin_uuid: str,
        joint_positions: Dict[str, float],
        source_type: Optional[str] = None,
        velocities: Optional[Dict[str, float]] = None,
        efforts: Optional[Dict[str, float]] = None,
        timestamp: Optional[float] = None,
        source_subtype: Optional[str] = None,
        workload_uuid: Optional[str] = None,
        session_id: Optional[str] = None,
        camera_frame_counters: Optional[Dict[str, Dict[str, Any]]] = None,
        as_targets: bool = False,
        stream_instance_id: Optional[str] = None,
        applied_position_targets: Optional[Dict[str, float]] = None,
        accelerations: Optional[Dict[str, float]] = None,
        source_timestamp_ns: Optional[int] = None,
        clock_id: Optional[str] = None,
    ):
        """
        Update multiple joints at once via MQTT.

        When ``as_targets`` is True the payload is published as a *command*
        using the ``target_positions`` / ``target_velocities`` /
        ``target_accelerations`` / ``target_efforts`` fields (always aggregated).
        These describe a desired setpoint a plant should track and must never be
        rendered as measured robot state. When False (default) the payload
        describes measured state and uses ``positions`` / ``velocities`` /
        ``accelerations`` / ``efforts``.

        Commands may omit positions (pass ``joint_positions={}``) when sending
        only velocity, acceleration or effort targets. Unspecified channels are not filled
        with zeros. Measured-state updates still require positions.

        Targets do not start or take ownership of a telemetry session. The
        plant/driver producing measured state owns that lifecycle; ending a
        command-only client must not disconnect its cameras or recordings.

        Supports two formats based on provided parameters:

        1. **Flat format** (joint_positions only, no velocities/efforts/timestamp):
           Sends positions directly as top-level keys. Simple and lightweight.
           ```json
           {"source_type": "edge", "_1": 0.5, "_2": 0.3}
           ```

        2. **Aggregated format** (with velocities, accelerations, efforts,
           timestamp, or metadata):
           Sends structured payload with nested objects. Supports full joint state
           and additional metadata for telemetry tracking.
           ```json
           {
               "source_type": "edge_follower",
               "positions": {"_1": 0.5, "_2": 0.3},
               "velocities": {"_1": 0.0, "_2": 0.0},
               "accelerations": {"_1": 0.0, "_2": 0.0},
               "efforts": {"_1": 0.0, "_2": 0.0},
               "timestamp": 1709123456.789,
               "source_subtype": "openvla",
               "workload_uuid": "uuid-here",
               "session_id": "session-id",
               "camera_frame_counters": {
                   "<track_id>": {"frame_count": 1234, "sensor_id": "wrist"}
               }
           }
           ```

        Both formats are parsed into individual joint_state_update telemetry events.

        Measured-state updates also carry ``source_timestamp_ns`` (this
        computer's monotonic clock, in integer nanoseconds) and the
        ``clock_id`` naming that clock, which makes them aggregated. Commands
        never carry them. The stamp defaults to when this is called; a caller
        that publishes later than it read the joints (a queue, a batching
        worker) passes the read time as ``source_timestamp_ns``. See
        :func:`cyberwave.utils.source_time.enrich_joint_update`.

        Args:
            twin_uuid: UUID of the twin
            joint_positions: Dict of joint names to positions (e.g., {"_1": 0.5, "_2": 0.3})
            source_type: SOURCE_TYPE_EDGE (default), SOURCE_TYPE_TELE, SOURCE_TYPE_EDIT, etc.
            velocities: Optional dict of joint names to velocities (triggers aggregated format)
            efforts: Optional dict of joint names to efforts, N·m or N (triggers
                aggregated format)
            timestamp: Optional timestamp in seconds (triggers aggregated format)
            source_subtype: Optional subtype (e.g., "openvla" for inference workloads)
            workload_uuid: Optional UUID of the workload generating this update
            session_id: Optional session ID for grouping related updates
            camera_frame_counters: Optional dict mapping camera track_id to frame info.
                Each value is a dict with "frame_count" (int) and "sensor_id" (str).
                Used for robot-camera synchronization. Only included in aggregated format.
            stream_instance_id: Optional id of the producing sim/stream process. Lets
                consumers detect two producers publishing measured state to one twin
                (source_type alone cannot). Only included in aggregated format.
            applied_position_targets: Optional position-servo setpoints reported by
                the plant alongside measured state, in the same joint units. These
                are recording evidence, never a new command or measured position.
                Omit unsupported joints; do not substitute velocity/effort controls.
            accelerations: Optional dict of joint names to accelerations, rad/s²
                or m/s² (triggers aggregated format). Its own channel: never
                derive it from efforts, and omit it when the source does not
                measure or command acceleration.
            source_timestamp_ns: When the joints were read, from
                :func:`cyberwave.utils.time_reference.monotonic_ns`. Defaults to
                when this is called. Measured state only.
            clock_id: The clock ``source_timestamp_ns`` was read from. Defaults
                to this computer's (:func:`cyberwave.utils.local_clock_id`);
                only pass it with a ``source_timestamp_ns`` from another clock.
        """
        # Read with the joints: the caller has just read them.
        read_ns = monotonic_ns()
        effective_source_type = self._get_effective_source_type(source_type)

        if applied_position_targets is not None and as_targets:
            raise ValueError("applied_position_targets belong to measured-state updates")
        if as_targets and (source_timestamp_ns is not None or clock_id is not None):
            raise ValueError("source_timestamp_ns and clock_id belong to measured state")
        validate_source_stamp(source_timestamp_ns, clock_id)

        if not joint_positions and not (
            as_targets and (velocities or accelerations or efforts)
        ):
            raise ValueError("joint_positions cannot be empty")

        if not as_targets:
            self._handle_twin_update_with_telemetry(twin_uuid)

        topic = f"{self.topic_prefix}cyberwave/joint/{twin_uuid}/update"

        # Command payloads (targets) are always aggregated so they carry the
        # explicit target_* field names and never collide with measured state.
        # Determine format: use aggregated if any extended parameters are provided
        use_aggregated = (
            as_targets
            or velocities is not None
            or accelerations is not None
            or efforts is not None
            or timestamp is not None
            or source_subtype is not None
            or workload_uuid is not None
            or session_id is not None
            or camera_frame_counters is not None
            or stream_instance_id is not None
            or applied_position_targets is not None
        )

        payload: SourceTypeEnvelope
        if use_aggregated:
            # Commands use the target_* names; an empty channel is left out.
            prefix = "target_" if as_targets else ""
            channels = {
                "positions": joint_positions,
                "velocities": velocities,
                "accelerations": accelerations,
                "efforts": efforts,
            }
            payload = JointAggregatedPayload(
                source_type=effective_source_type,
                timestamp=timestamp if timestamp is not None else time.time(),
                **{prefix + name: values or None for name, values in channels.items()},
                source_subtype=source_subtype or None,
                workload_uuid=workload_uuid or None,
                session_id=session_id or None,
                # Identifies the specific sim/stream process that produced this
                # measured state. Lets a consumer detect when two producers (e.g.
                # a stale sim not torn down + a fresh one) publish to the same twin
                # joint topic — otherwise indistinguishable, since source_type is
                # identical ("sim") and command_seq is per-process.
                stream_instance_id=stream_instance_id or None,
                camera_frame_counters=camera_frame_counters or None,
                applied_position_targets=applied_position_targets,
            )

            logger.debug(
                f"Publishing aggregated joint state for {twin_uuid}: "
                f"{len(joint_positions)} joints (source_type: {effective_source_type})"
            )
        else:
            # Flat format: positions as top-level keys
            payload = SourceTypeEnvelope(
                source_type=effective_source_type, **joint_positions
            )
            logger.debug(
                f"Publishing joint state for {twin_uuid}: {len(joint_positions)} joints "
                f"(source_type: {effective_source_type})"
            )

        message = to_json(payload)
        if not as_targets:
            message = enrich_joint_update(
                twin_uuid,
                message,
                source_timestamp_ns=(
                    read_ns if source_timestamp_ns is None else source_timestamp_ns
                ),
                clock_id=clock_id,
            )
        self.publish(topic, message)

    def update_aggregated_joints_state(
        self,
        twin_uuid: str,
        joint_positions: Dict[str, float],
        source_type: Optional[str] = None,
        velocities: Optional[Dict[str, float]] = None,
        efforts: Optional[Dict[str, float]] = None,
        timestamp: Optional[float] = None,
        source_subtype: Optional[str] = None,
        workload_uuid: Optional[str] = None,
        session_id: Optional[str] = None,
        camera_frame_counters: Optional[Dict[str, Dict[str, Any]]] = None,
        accelerations: Optional[Dict[str, float]] = None,
    ):
        """
        Alias for update_joints_state with aggregated format.

        Deprecated: Use update_joints_state() instead. This method is kept for
        backward compatibility but simply delegates to update_joints_state().
        """
        # Force aggregated format by ensuring timestamp is set
        if timestamp is None:
            timestamp = time.time()

        return self.update_joints_state(
            twin_uuid=twin_uuid,
            joint_positions=joint_positions,
            source_type=source_type,
            velocities=velocities,
            efforts=efforts,
            timestamp=timestamp,
            source_subtype=source_subtype,
            workload_uuid=workload_uuid,
            session_id=session_id,
            camera_frame_counters=camera_frame_counters,
            accelerations=accelerations,
        )

    def publish_initial_observation(
        self, twin_uuid: str, observations: Dict[str, Any], fps: float = 30.0
    ):
        """Send initial observation to the leader twin."""
        if twin_uuid not in self.twin_uuids_with_telemetry_start:
            metadata = {
                "fps": fps,
                "observations": observations,
            }
            self._handle_twin_update_with_telemetry(twin_uuid, metadata)
        else:
            topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/telemetry"
            self._publish_model(
                topic,
                TwinTelemetrySessionPayload(
                    type="initial_observation",
                    observations=observations,
                    fps=fps,
                    timestamp=time.time(),
                ),
            )

    # Sensor stream MQTT methods
    def subscribe_video_stream(
        self, twin_uuid: str, on_frame: Optional[Callable] = None
    ):
        """Subscribe to video stream via MQTT."""
        self._handle_twin_update_with_telemetry(twin_uuid)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/video"
        self.subscribe(topic, on_frame)

    def subscribe_depth_stream(
        self, twin_uuid: str, on_frame: Optional[Callable] = None
    ):
        """Subscribe to depth stream via MQTT."""
        self._handle_twin_update_with_telemetry(twin_uuid)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/depth"
        self.subscribe(topic, on_frame)

    def subscribe_pointcloud_stream(
        self, twin_uuid: str, on_pointcloud: Optional[Callable] = None
    ):
        """Subscribe to colored point cloud via MQTT."""
        self._handle_twin_update_with_telemetry(twin_uuid)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/pointcloud"
        self.subscribe(topic, on_pointcloud)

    def publish_depth_frame(
        self,
        twin_uuid: str,
        depth_data: Dict[str, Any],
        timestamp: Optional[float] = None,
    ) -> bool:
        """Publish depth frame data via MQTT.

        Publishes **only** the depth frame. Producers that also want a 3-D
        cloud call :meth:`publish_pointcloud` themselves (the
        ``send_depth`` workflow node does) — deriving one here would fan every
        depth publisher out onto ``twin/{uuid}/pointcloud``, which already has a
        backend producer (``point_cloud_tasks.process_colored_point_cloud``,
        using the twin's real calibration) and a Vector→Postgres ingestion sink.
        """
        self._handle_twin_update_with_telemetry(twin_uuid)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/depth"
        return self._publish_model(
            topic,
            DepthDataPayload(
                data=depth_data,
                timestamp=timestamp or time.time(),
                source_type=self._get_effective_source_type(None),
            ),
        )

    def publish_pointcloud(
        self,
        twin_uuid: str,
        point_cloud_data: Any,
        timestamp: Optional[float] = None,
        *,
        stride: int = 6,
        sensor_id: str | None = None,
        camera_pose: dict[str, Any] | None = None,
    ) -> bool:
        """Publish a point-cloud frame via MQTT.

        ``point_cloud_data`` is a ``float32`` ``numpy.ndarray`` holding either
        ``[x, y, z]`` or ``[x, y, z, r, g, b]`` per point, in one of two shapes:

        * ``(N, 3)`` / ``(N, 6)`` — self-describing, ``stride`` is ignored;
        * flat ``(N * stride,)`` interleaved — what
          :func:`cyberwave.utils.depth.depth_to_colored_pointcloud` returns (it
          fills a flat buffer directly to avoid a copy).  A flat buffer cannot
          say whether it is 3- or 6-wide, so ``stride`` supplies it; the default
          of ``6`` matches that helper.

        The array is base64-encoded and published to
        ``cyberwave/twin/{twin_uuid}/pointcloud`` in the wire format expected by
        the frontend ``ColoredPointCloud`` component. Returns what
        :meth:`publish` does: False for a cloud over ``max_payload_bytes``
        (base64 adds a third, so about 25 MB of floats at the default), which
        the caller can downsample and send again. A cloud over 8 MiB as
        published (about 6 MB of floats) is still sent, for live subscribers,
        with a warning: Cyberwave's telemetry pipeline does not record one that
        large (``POINTCLOUD_INGEST_MAX_PAYLOAD_BYTES``).

        ``rows``/``cols``/``source_type``/``source_subtype`` mirror the backend
        producer's payload (``build_colored_pointcloud_payload``) so the Vector
        sink records these frames with the right shape and provenance instead of
        falling back to its "lean producer" defaults, which would label an
        edge-published cloud as backend-generated.

        ``point_stride`` carries the same dimensionality as ``cols``: the topic
        multiplexes 3- and 6-wide clouds, Vector reads ``cols`` while the SDK
        consumer (:func:`cyberwave.twin.sensors.pointcloud._decode_pointcloud`)
        reads ``point_stride``, and without it that consumer falls back to a
        heuristic that can silently drop or duplicate points.  We know the
        stride exactly here, so both are stamped.

        ``camera_pose`` optionally carries the optical camera's acquisition pose
        (position in metres, quaternion [w,x,y,z], explicit world/environment
        frame). It requires the matching capture ``timestamp``. XYZ stays in
        optical coordinates; consumers can use ``pointcloud_to_world`` when the
        depth is metric. Never attach a newer robot pose to an older image.
        """
        import base64

        import numpy as np

        if camera_pose is not None:
            import math

            if (
                not isinstance(camera_pose, dict)
                or isinstance(timestamp, bool)
                or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)
                or timestamp <= 0
            ):
                raise ValueError("Camera pose requires an explicit positive capture timestamp and a pose object")
        arr = np.ascontiguousarray(np.asarray(point_cloud_data, dtype=np.float32))
        if arr.ndim == 2:
            # 2-D carries its own stride; a caller-supplied one cannot disagree.
            stride = int(arr.shape[1])
            if stride not in (3, 6):
                raise ValueError(
                    "point_cloud_data must be (N, 3) [x,y,z] or (N, 6) "
                    f"[x,y,z,r,g,b], got shape {arr.shape}"
                )
        elif arr.ndim == 1:
            stride = int(stride)
            if stride not in (3, 6):
                raise ValueError(f"stride must be 3 or 6, got {stride!r}")
            if arr.size % stride:
                raise ValueError(
                    f"flat point_cloud_data of size {arr.size} is not divisible "
                    f"by stride {stride}"
                )
            arr = arr.reshape(-1, stride)
        else:
            raise ValueError(
                "point_cloud_data must be a flat interleaved array or 2-D "
                f"(N, 3) / (N, 6), got shape {arr.shape}"
            )

        self._handle_twin_update_with_telemetry(twin_uuid)
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/pointcloud"
        ts = timestamp or time.time()
        source_type = self._get_effective_source_type(None)
        message = PointCloudPayload(
            data=base64.b64encode(arr.tobytes()).decode("utf-8"),
            timestamp=ts,
            timestamp_us=int(ts * 1e6),
            twin_uuid=str(twin_uuid),
            rows=int(arr.shape[0]),
            cols=stride,
            point_stride=stride,
            source_type=source_type,
            source_subtype=source_type,
            sensor_id=sensor_id,
            # Acquisition pose accompanies optical XYZ; existing viewers/readers
            # retain their coordinate convention. Consumers choose world projection.
            camera_pose=camera_pose,
        )
        return self._publish_model(topic, message)

    def publish_webrtc_message(self, twin_uuid: str, webrtc_data: Dict[str, Any]):
        """Publish WebRTC signaling message via MQTT."""
        self._handle_twin_update_with_telemetry(twin_uuid)
        msg_type = webrtc_data.get("type")
        if msg_type == "offer":
            topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/webrtc-offer"
        elif msg_type == "answer":
            topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/webrtc-answer"
        elif msg_type == "candidate":
            topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/webrtc-candidate"
        else:
            topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/webrtc"
        self.publish(topic, webrtc_data)

    def subscribe_webrtc_messages(
        self, twin_uuid: str, on_message: Optional[Callable] = None
    ):
        """Subscribe to WebRTC signaling messages via MQTT."""
        self._handle_twin_update_with_telemetry(twin_uuid)
        # Subscribe to specialized topics
        self.subscribe(
            f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/webrtc-offer", on_message
        )
        self.subscribe(
            f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/webrtc-answer", on_message
        )
        self.subscribe(
            f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/webrtc-candidate",
            on_message,
        )

    def publish_command_message(self, twin_uuid: str, status):
        """Publish command response message via MQTT.

        Args:
            twin_uuid: The twin UUID to publish to
            status: Either a string status (e.g., "ok") or a dict with status and other fields
        """
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/command"
        if isinstance(status, dict):
            message = status  # Use dict directly
        else:
            message = {"status": status}  # Wrap string in dict
        self.publish(topic, message)

    def subscribe_command_message(
        self, twin_uuid: str, on_command: Optional[Callable] = None
    ):
        """Subscribe to Egde command messages via MQTT."""
        topic = f"{self.topic_prefix}cyberwave/twin/{twin_uuid}/command"
        self.subscribe(topic, on_command)

    # MQTT v5 request/response ------------------------------------------------
    def request(
        self,
        topic: str,
        payload: Any,
        *,
        response_topic: str,
        timeout_s: float = 5.0,
        qos: int = 1,
    ) -> Any:
        """Publish ``payload`` on ``topic`` and wait for the reply to it.

        The generic MQTT v5 request/response pattern, for any topic pair: the
        request carries ``response_topic`` as its Response Topic and a unique
        Correlation Data, and the first message on ``response_topic`` that
        echoes that Correlation Data is returned (JSON-decoded when it is JSON).

        ``response_topic`` is the topic the responder answers on. A reply
        topic normally embeds this client's id (``self.client_id``) so the broker
        can let only that client read it, e.g.
        ``f"{prefix}cyberwave/twin/{twin}/planner/{client.client_id}/response"``.
        Whether a topic may carry replies is the broker ACL's decision: this
        client must be allowed to subscribe to it, and the responder to publish
        to it. Under a twin, joint or environment, any
        ``cyberwave/{type}/{uuid}/.../{client_id}/response`` topic is a reply
        inbox only that client may read (the twin command replies are one case,
        see :meth:`request_command`).

        Use one reply topic per requester, not one per request: each distinct
        reply topic is a broker subscription this client keeps for its lifetime.
        The Correlation Data, not the topic, tells concurrent requests apart.

        Requests need MQTT v5: the Response Topic and Correlation Data fields do
        not exist in 3.1.1. v5 is the default; a client set to 3.1.1
        (``CYBERWAVE_MQTT_PROTOCOL=311``) raises :class:`CyberwaveMQTTError`.

        Args:
            topic: Where the request is published.
            payload: The request body (a dict is sent as JSON).
            response_topic: The topic the responder replies on.
            timeout_s: How long to wait for the reply. Must be positive.
            qos: QoS of the request.

        Raises:
            RequestTimeoutError: no reply within ``timeout_s``.
            CyberwaveMQTTError: this client uses MQTT 3.1.1, or the request
                could not be published.
        """
        return self._request(
            topic,
            payload,
            response_topic=response_topic,
            timeout_s=timeout_s,
            qos=qos,
            on_timeout=lambda: RequestTimeoutError(
                f"no reply to the request on {topic} within {timeout_s:g}s"
            ),
        )

    def _request(
        self,
        topic: str,
        payload: Any,
        *,
        response_topic: str,
        timeout_s: float,
        qos: int,
        on_timeout: Callable[[], Exception],
    ) -> Any:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if not self.is_mqtt_v5:
            raise CyberwaveMQTTError(
                "request() needs MQTT v5: the Response Topic and Correlation Data "
                "fields do not exist in 3.1.1. This client uses 3.1.1; remove the "
                "CYBERWAVE_MQTT_PROTOCOL=311 override (v5 is the default)."
            )
        if not self.connected:
            self.connect()
        correlation = new_correlation_id()
        replies: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        with self._request_lock:
            self._pending_requests[correlation] = replies
        try:
            self._ensure_reply_inbox(response_topic)
            accepted = self.publish(
                topic,
                payload,
                qos=qos,
                properties=request_properties(response_topic, correlation),
            )
            if not accepted:
                raise CyberwaveMQTTError(f"could not publish the request to {topic}")
            try:
                return replies.get(timeout=timeout_s)
            except queue.Empty:
                raise on_timeout() from None
        finally:
            with self._request_lock:
                self._pending_requests.pop(correlation, None)

    def request_command(
        self,
        twin_uuid: str,
        name: str,
        data: Optional[Dict[str, Any]] = None,
        *,
        timeout_s: float = 5.0,
        source_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a twin command and wait for its ``twin.command_response.v1`` reply.

        :meth:`request` for the twin command contract: publishes
        ``{source_type, command, data, timestamp}`` on
        ``{prefix}cyberwave/twin/{twin_uuid}/command`` with Response Topic
        ``{prefix}cyberwave/twin/{twin_uuid}/command/{client_id}/response`` and
        returns the driver's reply payload (``status`` is ``accepted``,
        ``rejected``, ``denied`` or ``timeout``; see
        :mod:`cyberwave.mqtt.command_response`).

        Governed twins (a control policy with ``governed=true``) refuse direct
        publishes on their command topic at the broker, so a request to one
        times out. Send those through the command gateway instead
        (``twin.commands.send`` / ``client.commands.send``), which applies the
        policy, writes the audit record and awaits the same reply.

        Args:
            twin_uuid: Target twin.
            name: Command name (e.g. ``"arm"``, ``"takeoff"``).
            data: Command arguments (``{}`` when omitted).
            timeout_s: How long to wait for the reply. Must be positive.
            source_type: Envelope ``source_type``. Defaults to ``tele``, or
                ``sim_tele`` when this client publishes as ``sim``/``sim_tele``.

        Raises:
            CommandResponseTimeoutError: no reply within ``timeout_s``.
            CyberwaveMQTTError: the request could not be published.
        """
        if not name:
            raise ValueError("command name is required")
        envelope_source = self._get_effective_source_type(
            source_type or self._default_command_source_type()
        )
        envelope = {
            "source_type": envelope_source,
            "command": name,
            "data": dict(data or {}),
            "timestamp": time.time(),
        }
        return self._request(
            command_topic(twin_uuid, topic_prefix=self.topic_prefix),
            envelope,
            response_topic=reply_inbox_topic(
                twin_uuid, self.client_id, topic_prefix=self.topic_prefix
            ),
            timeout_s=timeout_s,
            qos=1,
            on_timeout=lambda: CommandResponseTimeoutError(
                f"no reply to command {name!r} on twin {twin_uuid} within "
                f"{timeout_s:g}s. The driver may predate "
                "twin.command_response.v1, or the twin may be governed "
                "(direct publishes refused): use twin.commands.send(...) "
                "to go through the command gateway."
            ),
        )

    def _default_command_source_type(self) -> str:
        if self.source_type in {SOURCE_TYPE_SIM, SOURCE_TYPE_SIM_TELE}:
            return SOURCE_TYPE_SIM_TELE
        return SOURCE_TYPE_TELE

    def _ensure_reply_inbox(self, inbox: str) -> None:
        """Subscribe once to ``inbox`` and wait (bounded) for the SUBACK."""
        with self._request_lock:
            if inbox in self._reply_inboxes:
                return
            self._reply_inboxes.add(inbox)
        self.subscribe(
            inbox,
            pass_message(self._on_reply),
            qos=1,
            subscriber_key=_REPLY_INBOX_SUBSCRIBER,
        )
        deadline = time.monotonic() + _REPLY_INBOX_SUBACK_TIMEOUT_S
        while time.monotonic() < deadline:
            if not self._subscription_pending(inbox):
                return
            time.sleep(0.01)
        logger.warning("No SUBACK for reply inbox %s; publishing anyway", inbox)

    def _on_reply(self, data: Any, message: Any) -> None:
        correlation = message_property(message, "CorrelationData")
        if correlation is None:
            logger.debug(
                "Ignoring reply without correlation data on %s",
                getattr(message, "topic", "?"),
            )
            return
        with self._request_lock:
            waiter = self._pending_requests.get(bytes(correlation))
        if waiter is None:
            return  # a late reply to a request that already timed out
        try:
            waiter.put_nowait(data)
        except queue.Full:
            pass  # exactly one reply counts

    # Utility methods
    def ping(self, resource_uuid: str):
        """Send ping message to test connectivity."""
        topic = f"{self.topic_prefix}cyberwave/ping/{resource_uuid}/request"
        message = {"type": "ping", "timestamp": time.time()}
        self.publish(topic, message)

    def subscribe_pong(self, resource_uuid: str, on_pong: Optional[Callable] = None):
        """Subscribe to pong responses."""
        topic = f"{self.topic_prefix}cyberwave/pong/{resource_uuid}/response"
        self.subscribe(topic, on_pong)


# Export the main client class
__all__ = [
    "CyberwaveMQTTClient",
    "ValueNotStoredWarning",
    "pass_message",
    "wants_message",
]
