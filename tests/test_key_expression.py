"""Contract tests for key-expression parsing and validation.

Acceptance criteria from CYB-1553:
  * Key-expression parsing/validation is test-covered.
  * Contract tests for valid/invalid keys and payloads.
  * Python and native publishers can follow the same contract.
"""

from __future__ import annotations

import uuid as uuid_mod

import pytest

from cyberwave.data.exceptions import ChannelError
from cyberwave.data.keys import (
    CHANNEL_NAMESPACES,
    COMMAND_CHANNELS,
    FILTERED_FRAME_CHANNEL,
    LATEST_VALUE_CHANNELS,
    STREAM_CHANNELS,
    WELL_KNOWN_CHANNELS,
    KeyExpression,
    build_key,
    build_keys,
    build_wildcard,
    channel_from_key,
    is_valid_key,
    parse_key,
)

SAMPLE_UUID = "550e8400-e29b-41d4-a716-446655440000"
SAMPLE_UUID_UPPER = "550E8400-E29B-41D4-A716-446655440000"


# ── Channel sets ─────────────────────────────────────────────────────


class TestChannelSets:
    def test_stream_channels_are_subset(self) -> None:
        assert STREAM_CHANNELS <= WELL_KNOWN_CHANNELS

    def test_filtered_frame_channel_is_a_valid_channel_segment(self) -> None:
        # The constant is the wire contract between the generic-camera
        # driver and any worker that publishes anonymised frames. It must
        # round-trip through build_key without raising.
        assert FILTERED_FRAME_CHANNEL == "frames/filtered"
        key = build_key(SAMPLE_UUID, FILTERED_FRAME_CHANNEL)
        assert key.endswith(f"/data/{FILTERED_FRAME_CHANNEL}")

    def test_latest_value_channels_are_subset(self) -> None:
        assert LATEST_VALUE_CHANNELS <= WELL_KNOWN_CHANNELS

    def test_no_overlap(self) -> None:
        assert not (STREAM_CHANNELS & LATEST_VALUE_CHANNELS)

    def test_command_channels_are_subset(self) -> None:
        assert COMMAND_CHANNELS <= WELL_KNOWN_CHANNELS

    def test_union_equals_all(self) -> None:
        assert (
            STREAM_CHANNELS | LATEST_VALUE_CHANNELS | COMMAND_CHANNELS
            == WELL_KNOWN_CHANNELS
        )

    def test_expected_stream_channels(self) -> None:
        expected = {
            "frames",
            "depth",
            "audio",
            "pointcloud",
            # Planar range scan (ranges + swept angles). Separate from
            # ``pointcloud`` because a scan reports its no-return beams and a
            # hit-only cloud cannot, which is what lets a costmap clear free space.
            "laserscan",
            "imu",
            "force_torque",
        }
        assert STREAM_CHANNELS == expected

    def test_expected_latest_value_channels(self) -> None:
        expected = {
            "joint_states",
            "position",
            "attitude",
            "gps",
            "end_effector_pose",
            "gripper_state",
            "map",
            "battery",
            "temperature",
            "telemetry",
        }
        assert LATEST_VALUE_CHANNELS == expected


# ── build_key ────────────────────────────────────────────────────────


class TestBuildKey:
    def test_basic(self) -> None:
        key = build_key(SAMPLE_UUID, "frames")
        assert key == f"cw/{SAMPLE_UUID}/data/frames"

    def test_with_sensor_name(self) -> None:
        key = build_key(SAMPLE_UUID, "frames", "default")
        assert key == f"cw/{SAMPLE_UUID}/data/frames/default"

    def test_custom_prefix(self) -> None:
        key = build_key(SAMPLE_UUID, "depth", prefix="myapp")
        assert key == f"myapp/{SAMPLE_UUID}/data/depth"

    def test_uppercase_uuid_accepted(self) -> None:
        key = build_key(SAMPLE_UUID_UPPER, "position")
        assert SAMPLE_UUID_UPPER in key

    @pytest.mark.parametrize("channel", sorted(WELL_KNOWN_CHANNELS))
    def test_all_well_known_channels(self, channel: str) -> None:
        key = build_key(SAMPLE_UUID, channel)
        assert channel in key

    def test_custom_channel(self) -> None:
        key = build_key(SAMPLE_UUID, "custom_sensor")
        assert "custom_sensor" in key

    def test_invalid_uuid_raises(self) -> None:
        with pytest.raises(ChannelError, match="UUID"):
            build_key("not-a-uuid", "frames")

    def test_invalid_channel_raises(self) -> None:
        with pytest.raises(ChannelError, match="channel segment"):
            build_key(SAMPLE_UUID, "Invalid-Channel!")

    def test_invalid_sensor_name_raises(self) -> None:
        with pytest.raises(ChannelError, match="sensor name"):
            build_key(SAMPLE_UUID, "frames", "BAD NAME")

    def test_channel_starting_with_digit_raises(self) -> None:
        with pytest.raises(ChannelError, match="channel segment"):
            build_key(SAMPLE_UUID, "3d_scan")

    def test_channel_with_uppercase_raises(self) -> None:
        with pytest.raises(ChannelError, match="channel segment"):
            build_key(SAMPLE_UUID, "Frames")

    def test_empty_channel_raises(self) -> None:
        with pytest.raises(ChannelError, match="channel segment"):
            build_key(SAMPLE_UUID, "")


# ── parse_key ────────────────────────────────────────────────────────


class TestParseKey:
    def test_basic(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/frames")
        assert ke.prefix == "cw"
        assert ke.twin_uuid == SAMPLE_UUID
        assert ke.channel == "frames"
        assert ke.sensor_name is None

    def test_with_sensor_name(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/depth/default")
        assert ke.channel == "depth"
        assert ke.sensor_name == "default"

    def test_custom_prefix(self) -> None:
        ke = parse_key(f"myapp/{SAMPLE_UUID}/data/audio")
        assert ke.prefix == "myapp"

    def test_roundtrip_build_parse(self) -> None:
        key = build_key(SAMPLE_UUID, "joint_states", "left_arm")
        ke = parse_key(key)
        assert ke.twin_uuid == SAMPLE_UUID
        assert ke.channel == "joint_states"
        assert ke.sensor_name == "left_arm"

    def test_str_roundtrip(self) -> None:
        ke = KeyExpression(
            prefix="cw", twin_uuid=SAMPLE_UUID, channel="gps", sensor_name="main"
        )
        assert parse_key(str(ke)) == ke

    def test_too_short_raises(self) -> None:
        with pytest.raises(ChannelError, match="too short"):
            parse_key("cw/only/two")

    def test_missing_data_segment_raises(self) -> None:
        with pytest.raises(ChannelError, match="data"):
            parse_key(f"cw/{SAMPLE_UUID}/notdata/frames")

    def test_a_command_channel_is_whole(self) -> None:
        # CYB-5677: this read as channel "commands", sensor "velocity".
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/commands/velocity")
        assert ke.channel == "commands/velocity"
        assert ke.sensor_name is None
        assert ke.is_well_known

    def test_a_command_channel_takes_a_sensor(self) -> None:
        # CYB-5677: six segments were refused.
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/commands/joint_positions/left_arm")
        assert ke.channel == "commands/joint_positions"
        assert ke.sensor_name == "left_arm"

    def test_an_unlisted_command_is_still_one_channel(self) -> None:
        # What the Zenoh-MQTT bridge puts on Zenoh for an MQTT command topic.
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/commands/sync_workflows")
        assert ke.channel == "commands/sync_workflows"
        assert ke.sensor_name is None

    def test_the_bare_command_namespace_parses(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/commands")
        assert ke.channel == "commands"
        assert ke.sensor_name is None

    @pytest.mark.parametrize("sub", ["filtered", "overlay"])
    def test_filtered_and_overlay_frames_sit_in_the_sensor_slot(self, sub) -> None:
        # Not in the channel table: a frames wildcard sees them as sensors.
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/frames/{sub}")
        assert ke.channel == "frames"
        assert ke.sensor_name == sub

    def test_an_unlisted_hierarchical_channel_keeps_its_last_segment_as_sensor(
        self,
    ) -> None:
        key = build_key(SAMPLE_UUID, "ros2/cmd_vel", "front")
        ke = parse_key(key)
        assert ke.channel == "ros2/cmd_vel"
        assert ke.sensor_name == "front"
        assert str(ke) == key

    @pytest.mark.parametrize(
        "path",
        ["frames/", "/default", "frames//wrist", "commands/", "commands/velocity/"],
    )
    def test_an_empty_segment_raises(self, path) -> None:
        with pytest.raises(ChannelError):
            parse_key(f"cw/{SAMPLE_UUID}/data/{path}")

    def test_invalid_uuid_raises(self) -> None:
        with pytest.raises(ChannelError, match="UUID"):
            parse_key("cw/not-a-uuid/data/frames")

    def test_invalid_channel_raises(self) -> None:
        with pytest.raises(ChannelError, match="channel segment"):
            parse_key(f"cw/{SAMPLE_UUID}/data/BAD!")

    @pytest.mark.parametrize(
        "key",
        [
            f"cw/{SAMPLE_UUID}\n/data/frames",
            f"cw/{SAMPLE_UUID}/data/frames\n",
            f"cw/{SAMPLE_UUID}/data/frames/default\n",
            f"cw/{SAMPLE_UUID}/data/commands/velocity\n",
        ],
    )
    def test_a_trailing_newline_raises(self, key) -> None:
        # A regex ending in ``$`` also matches before a trailing newline.
        with pytest.raises(ChannelError):
            parse_key(key)

    @pytest.mark.parametrize(
        ("twin", "channel", "sensor", "prefix"),
        [
            (f"{SAMPLE_UUID}\n", "frames", None, "cw"),
            (SAMPLE_UUID, "frames\n", None, "cw"),
            (SAMPLE_UUID, "frames", "default\n", "cw"),
            (SAMPLE_UUID, "frames", None, "cw\n"),
        ],
    )
    def test_build_key_refuses_a_trailing_newline(
        self, twin, channel, sensor, prefix
    ) -> None:
        with pytest.raises(ChannelError):
            build_key(twin, channel, sensor, prefix=prefix)


# ── Every channel in the table round-trips ──────────────────────────


TABLE = sorted(WELL_KNOWN_CHANNELS)


class TestEveryChannelRoundTrips:
    @pytest.mark.parametrize("channel", TABLE)
    def test_bare(self, channel: str) -> None:
        key = build_key(SAMPLE_UUID, channel)
        ke = parse_key(key)
        assert (ke.channel, ke.sensor_name) == (channel, None)
        assert str(ke) == key

    @pytest.mark.parametrize(
        "channel", [c for c in TABLE if c not in CHANNEL_NAMESPACES]
    )
    def test_with_a_sensor(self, channel: str) -> None:
        key = build_key(SAMPLE_UUID, channel, "wrist")
        ke = parse_key(key)
        assert (ke.channel, ke.sensor_name) == (channel, "wrist")
        assert str(ke) == key

    def test_commands_is_the_only_namespace(self) -> None:
        """A namespace swallows the sensor slot of every key under it.

        If ``frames/filtered`` or a ``depth/...`` entry joined the table,
        ``frames`` or ``depth`` would become a namespace and every
        ``frames/<sensor>`` key would lose its sensor. Extend this set only
        for a prefix whose keys never carry a sensor name.
        """
        assert CHANNEL_NAMESPACES == {"commands"}, (
            "A '/' entry in WELL_KNOWN_CHANNELS made its first segment a "
            "namespace, which re-splits that channel's sensor keys; see the "
            "comment above CHANNEL_NAMESPACES in cyberwave/data/keys.py."
        )

    @pytest.mark.parametrize("channel", sorted(STREAM_CHANNELS))
    def test_no_stream_channel_is_a_namespace(self, channel) -> None:
        assert channel not in CHANNEL_NAMESPACES
        assert parse_key(build_key(SAMPLE_UUID, channel, "wrist")).sensor_name == (
            "wrist"
        )


# ── KeyExpression properties ─────────────────────────────────────────


class TestKeyExpressionProperties:
    def test_is_well_known_true(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/frames")
        assert ke.is_well_known is True

    def test_is_well_known_false(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/custom_channel")
        assert ke.is_well_known is False

    def test_is_stream(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/frames")
        assert ke.is_stream is True
        assert ke.is_latest_value is False

    def test_is_latest_value(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/joint_states")
        assert ke.is_stream is False
        assert ke.is_latest_value is True

    def test_custom_channel_neither(self) -> None:
        ke = parse_key(f"cw/{SAMPLE_UUID}/data/custom")
        assert ke.is_stream is False
        assert ke.is_latest_value is False


# ── build_wildcard ───────────────────────────────────────────────────


class TestBuildWildcard:
    def test_full_wildcard(self) -> None:
        w = build_wildcard()
        assert w == "cw/*/data/**"

    def test_twin_wildcard(self) -> None:
        w = build_wildcard(twin_uuid=SAMPLE_UUID)
        assert w == f"cw/{SAMPLE_UUID}/data/**"

    def test_twin_channel_wildcard(self) -> None:
        w = build_wildcard(twin_uuid=SAMPLE_UUID, channel="frames")
        assert w == f"cw/{SAMPLE_UUID}/data/frames/**"

    def test_custom_prefix(self) -> None:
        w = build_wildcard(prefix="dev")
        assert w == "dev/*/data/**"

    def test_invalid_uuid_raises(self) -> None:
        with pytest.raises(ChannelError, match="UUID"):
            build_wildcard(twin_uuid="bad")

    def test_invalid_channel_raises(self) -> None:
        with pytest.raises(ChannelError, match="channel"):
            build_wildcard(channel="BAD!")


# ── channel_from_key ─────────────────────────────────────────────────


class TestChannelFromKey:
    def test_extracts_channel(self) -> None:
        key = f"cw/{SAMPLE_UUID}/data/temperature"
        assert channel_from_key(key) == "temperature"

    def test_with_sensor(self) -> None:
        key = f"cw/{SAMPLE_UUID}/data/frames/wrist"
        assert channel_from_key(key) == "frames"


# ── build_keys (batch) ───────────────────────────────────────────────


class TestBuildKeys:
    def test_batch_build(self) -> None:
        channels = ["frames", "joint_states", "battery"]
        result = build_keys(SAMPLE_UUID, channels)
        assert len(result) == 3
        for ch in channels:
            assert ch in result
            assert parse_key(result[ch]).channel == ch


# ── is_valid_key ─────────────────────────────────────────────────────


class TestIsValidKey:
    def test_valid(self) -> None:
        assert is_valid_key(f"cw/{SAMPLE_UUID}/data/frames/default")

    def test_invalid(self) -> None:
        assert not is_valid_key("garbage")

    def test_invalid_uuid(self) -> None:
        assert not is_valid_key("cw/bad-uuid/data/frames")


# ── Integration: random UUIDs ────────────────────────────────────────


class TestRandomUUIDs:
    """Ensure key building/parsing works with freshly generated UUIDs."""

    @pytest.mark.parametrize("_", range(10))
    def test_random_uuid_roundtrip(self, _: int) -> None:
        u = str(uuid_mod.uuid4())
        key = build_key(u, "telemetry", "main")
        ke = parse_key(key)
        assert ke.twin_uuid == u
        assert ke.channel == "telemetry"
        assert ke.sensor_name == "main"
