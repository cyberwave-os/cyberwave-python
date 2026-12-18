"""Bidirectional mapping between Zenoh key expressions and MQTT topics.

Outbound (Zenoh → MQTT)::

    {zenoh_prefix}/{twin}/data/{path}  →  {mqtt_prefix}cyberwave/twin/{twin}/{path}

Inbound (MQTT → Zenoh)::

    {mqtt_prefix}cyberwave/twin/{twin}/{path}  →  {zenoh_prefix}/{twin}/data/{path}

``{path}`` is the channel and optional sensor name, carried unchanged both
ways, so ``commands/velocity`` stays ``commands/velocity`` and
``model_output/default`` keeps its sensor. Both directions validate the key
with :func:`cyberwave.data.keys.parse_key`, whose channel table also names
the channel and sensor in the returned mapping.

An inbound topic whose path is not a canonical channel path (a hyphen, a
capital letter or a segment starting with a digit, as in
``recording-state``) keeps the mapping the bridge used before paths were
carried unchanged: ``/`` becomes ``_`` and the result is one channel segment,
so ``recording-state`` still reaches ``{zenoh_prefix}/{twin}/data/recording-state``.
A path holding a character Zenoh reserves in key expressions (``*``, ``$``,
``?``, ``#``) is not forwarded. Outbound keys are always canonical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cyberwave.data.exceptions import ChannelError
from cyberwave.data.keys import KeyExpression, parse_key, validate_twin_uuid

_MQTT_TWIN_ROOT = "cyberwave/twin/"

# Characters Zenoh reserves in key expressions: the wildcards ``*`` and
# ``$*``, and ``?`` and ``#``, which a key may not hold.
_ZENOH_RESERVED = frozenset("*$?#")


@dataclass(frozen=True, slots=True)
class OutboundMapping:
    """Result of converting a Zenoh key to an MQTT topic."""

    mqtt_topic: str
    twin_uuid: str
    channel: str
    sensor_name: str | None = None


@dataclass(frozen=True, slots=True)
class InboundMapping:
    """Result of converting an MQTT topic to a Zenoh key."""

    zenoh_key: str
    twin_uuid: str
    channel: str
    sensor_name: str | None = None


def zenoh_to_mqtt(
    zenoh_key: str,
    *,
    mqtt_prefix: str = "",
) -> OutboundMapping | None:
    """Map a Zenoh key expression to the corresponding MQTT topic.

    Returns ``None`` if the key is not a canonical key (see
    :func:`cyberwave.data.keys.parse_key`).
    """
    try:
        key = parse_key(zenoh_key)
    except ChannelError:
        return None

    return OutboundMapping(
        mqtt_topic=f"{mqtt_prefix}{_MQTT_TWIN_ROOT}{key.twin_uuid}/{key.path}",
        twin_uuid=key.twin_uuid,
        channel=key.channel,
        sensor_name=key.sensor_name,
    )


def mqtt_to_zenoh(
    mqtt_topic: str,
    *,
    mqtt_prefix: str = "",
    zenoh_prefix: str = "cw",
) -> InboundMapping | None:
    """Map an MQTT topic to the corresponding Zenoh key expression.

    A canonical path is carried unchanged. Any other path is flattened into
    one channel segment, as the bridge did before it carried paths (see
    :func:`legacy_inbound_channel`).

    Returns ``None`` if the topic is not under ``cyberwave/twin/{twin}/``, the
    twin is not a UUID, or the path is empty or holds a character Zenoh
    reserves.
    """
    topic = mqtt_topic
    if mqtt_prefix and topic.startswith(mqtt_prefix):
        topic = topic[len(mqtt_prefix) :]

    if not topic.startswith(_MQTT_TWIN_ROOT):
        return None

    twin_uuid, _, path = topic[len(_MQTT_TWIN_ROOT) :].partition("/")
    zenoh_key = f"{zenoh_prefix}/{twin_uuid}/data/{path}"
    try:
        key = parse_key(zenoh_key)
    except ChannelError:
        return _legacy_inbound_mapping(twin_uuid, path, zenoh_prefix)

    return InboundMapping(
        zenoh_key=zenoh_key,
        twin_uuid=key.twin_uuid,
        channel=key.channel,
        sensor_name=key.sensor_name,
    )


def legacy_inbound_channel(path: str) -> str | None:
    """The one-segment channel a non-canonical inbound path is put on.

    ``/`` becomes ``_``, as in the bridge's mapping before it carried paths
    unchanged, so ``recording-state`` stays ``recording-state`` and
    ``webrtc/Offer`` becomes ``webrtc_Offer``. Returns ``None`` for an empty
    path or one holding a character Zenoh reserves.
    """
    channel = path.replace("/", "_")
    if not channel or not _ZENOH_RESERVED.isdisjoint(channel):
        return None
    return channel


def _legacy_inbound_mapping(
    twin_uuid: str, path: str, zenoh_prefix: str
) -> InboundMapping | None:
    try:
        validate_twin_uuid(twin_uuid)
    except ChannelError:
        return None
    channel = legacy_inbound_channel(path)
    if channel is None:
        return None
    return InboundMapping(
        zenoh_key=f"{zenoh_prefix}/{twin_uuid}/data/{channel}",
        twin_uuid=twin_uuid,
        channel=channel,
    )


def build_outbound_subscriptions(
    twin_uuids: list[str],
    channels: list[str],
    *,
    zenoh_prefix: str = "cw",
) -> list[str]:
    """Build the list of Zenoh key expressions to subscribe to for outbound bridging."""
    keys: list[str] = []
    for twin in twin_uuids:
        for ch in channels:
            keys.append(f"{zenoh_prefix}/{twin}/data/{ch}")
            # Also subscribe to sensor-qualified keys (e.g. model_output/default)
            keys.append(f"{zenoh_prefix}/{twin}/data/{ch}/*")
    return keys


def build_inbound_subscriptions(
    twin_uuids: list[str],
    topic_suffixes: list[str],
    *,
    mqtt_prefix: str = "",
) -> list[str]:
    """Build the list of MQTT topic filters to subscribe to for inbound bridging."""
    topics: list[str] = []
    for twin in twin_uuids:
        for suffix in topic_suffixes:
            topic = f"cyberwave/twin/{twin}/{suffix}"
            if mqtt_prefix:
                topic = f"{mqtt_prefix}{topic}"
            topics.append(topic)
    return topics


def _filters_intersect(a: list[str], b: list[str]) -> bool:
    """Whether two topic filters, as segment lists, match a common topic.

    ``+`` matches one segment, and ``#`` matches the rest of the topic,
    including no segments at all, as in MQTT. ``#`` is read as ending the
    filter wherever it sits, which can only report extra overlaps.
    """
    if (a and a[0] == "#") or (b and b[0] == "#"):
        return True
    if not a or not b:
        return not a and not b
    if a[0] == "+" or b[0] == "+" or a[0] == b[0]:
        return _filters_intersect(a[1:], b[1:])
    return False


def _zenoh_segment(segment: str) -> str:
    """Read one Zenoh key segment as an MQTT filter segment.

    ``**`` becomes ``#``. ``*``, and any segment holding the in-segment
    wildcard ``$*`` (``model_$*``), become ``+``: the segment may match any
    one segment, which can report an overlap that is not there but never
    misses one.
    """
    if segment == "**":
        return "#"
    if segment == "*" or "$*" in segment:
        return "+"
    return segment


def _zenoh_segments(path: str) -> list[str]:
    """Split a Zenoh key path into MQTT filter segments (see :func:`_zenoh_segment`)."""
    return [_zenoh_segment(seg) for seg in path.split("/")]


# Any UUID: the twin does not change which Zenoh path a topic is put on.
_PROBE_TWIN = "00000000-0000-0000-0000-000000000000"


def _inbound_key_paths(topic: str) -> list[list[str]]:
    """The Zenoh key paths an inbound topic filter is put on, as filter segments.

    A topic without wildcards is mapped by :func:`mqtt_to_zenoh`, so a
    non-canonical one gives its flattened channel. A filter with ``+`` or
    ``#`` gives itself, which covers the canonical topics it matches;
    :func:`_legacy_echo` covers the non-canonical ones.
    """
    segments = topic.split("/")
    if "+" in segments or "#" in segments:
        return [segments]
    mapping = mqtt_to_zenoh(f"{_MQTT_TWIN_ROOT}{_PROBE_TWIN}/{topic}")
    if mapping is None:
        return []
    # Built from the mapping's fields, not parsed: a flattened channel such as
    # ``webrtc_Offer`` is not canonical, so ``parse_key`` would refuse it.
    key = KeyExpression("cw", mapping.twin_uuid, mapping.channel, mapping.sensor_name)
    return [key.path.split("/")]


def _legacy_echo(channel: str, topic: str) -> bool:
    """Whether a wildcard inbound filter can match a non-canonical topic
    whose flattened channel (:func:`legacy_inbound_channel`) the outbound
    channel subscribes to.

    A flattened channel is one segment, which the outbound side reaches only
    through a channel whose segments are all ``**`` but at most one. A
    segment with ``$*`` in it is taken to match, as in :func:`find_echo_overlaps`.
    """
    segments = topic.split("/")
    if "+" not in segments and "#" not in segments:
        return False
    chunks = [chunk for chunk in channel.split("/") if chunk != "**"]
    if len(chunks) > 1:
        return False
    if not chunks or chunks[0] == "*" or "$*" in chunks[0]:
        return True
    parts: list[str] = []
    for segment in segments:
        if segment == "#":
            parts.append(".*")
            break
        parts.append("[^/]*" if segment == "+" else re.escape(segment))
    pattern = "_".join(parts)
    if segments[-1] == "#" and len(segments) > 1:
        # ``a/#`` also matches ``a`` itself.
        pattern = f"{pattern[:-3]}(?:_.*)?"
    return re.fullmatch(pattern, chunks[0]) is not None


def find_echo_overlaps(
    outbound_channels: list[str],
    inbound_topics: list[str],
) -> list[tuple[str, str]]:
    """Return the (outbound channel, inbound topic) pairs that would loop.

    An inbound MQTT topic is put on the Zenoh key with the same path, and an
    outbound channel ``ch`` subscribes to ``ch`` and ``ch/*`` (see
    :func:`build_outbound_subscriptions`). When the two cover a common path,
    every message on it is forwarded back and forth without end.

    Wildcards count on both sides: MQTT ``+`` and ``#`` in inbound topics,
    and Zenoh ``*``, ``**`` and ``$*`` in outbound channels. A segment with
    ``$*`` in it (``model_$*``) is checked as if it matched any one segment,
    so the check may flag a pair that does not loop, but it does not miss
    one that does.

    A non-canonical inbound topic is put on its flattened channel
    (:func:`legacy_inbound_channel`), and that is the path checked for it.
    """
    overlaps: list[tuple[str, str]] = []
    for channel in outbound_channels:
        segments = _zenoh_segments(channel)
        outbound_filters = [segments, [*segments, "+"]]
        for topic in inbound_topics:
            if _legacy_echo(channel, topic) or any(
                _filters_intersect(f, inbound)
                for f in outbound_filters
                for inbound in _inbound_key_paths(topic)
            ):
                overlaps.append((channel, topic))
    return overlaps
