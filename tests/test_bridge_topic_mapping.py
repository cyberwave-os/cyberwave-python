"""Tests for Zenoh ↔ MQTT topic mapping."""

import json
from pathlib import Path

import pytest

from cyberwave.data.keys import CHANNEL_NAMESPACES, WELL_KNOWN_CHANNELS
from cyberwave.zenoh_mqtt.config import BridgeConfig
from cyberwave.zenoh_mqtt.topic_mapping import (
    build_inbound_subscriptions,
    build_outbound_subscriptions,
    find_echo_overlaps,
    mqtt_to_zenoh,
    zenoh_to_mqtt,
)

TWIN = "12345678-1234-1234-1234-123456789abc"

# The keys the Zenoh contracts in common/protobuf/fixtures/zenoh/ publish on.
CONTRACT_PATHS = [
    "audio/mic",
    "battery",
    "commands/joint_positions",
    "commands/velocity",
    "depth/wrist",
    "frames/overlay",
    "frames/wrist",
    "imu",
    "joint_states",
    "laserscan",
    "pointcloud",
    "telemetry",
]

ZENOH_FIXTURES = Path(__file__).resolve().parents[3] / "common/protobuf/fixtures/zenoh"


def _fixture_keys() -> list[str]:
    if not ZENOH_FIXTURES.is_dir():
        return []
    fixtures = (json.loads(path.read_text()) for path in ZENOH_FIXTURES.rglob("*.json"))
    return sorted(fixture["key"] for fixture in fixtures if "key" in fixture)


def _channel_paths() -> list[tuple[str, str, str | None]]:
    """Every table channel, bare and with a sensor, as (path, channel, sensor)."""
    cases: list[tuple[str, str, str | None]] = []
    for channel in sorted(WELL_KNOWN_CHANNELS):
        cases.append((channel, channel, None))
        if channel not in CHANNEL_NAMESPACES:
            cases.append((f"{channel}/wrist", channel, "wrist"))
    return cases


class TestZenohToMqtt:
    def test_basic_channel(self):
        result = zenoh_to_mqtt(f"cw/{TWIN}/data/model_output")
        assert result is not None
        assert result.mqtt_topic == f"cyberwave/twin/{TWIN}/model_output"
        assert result.twin_uuid == TWIN
        assert result.channel == "model_output"

    def test_channel_with_sensor(self):
        result = zenoh_to_mqtt(f"cw/{TWIN}/data/model_output/default")
        assert result is not None
        assert result.mqtt_topic == f"cyberwave/twin/{TWIN}/model_output/default"
        assert result.channel == "model_output"
        assert result.sensor_name == "default"

    def test_command_channel_keeps_every_segment(self):
        # CYB-5677: this arrived on .../commands, without "velocity".
        result = zenoh_to_mqtt(f"cw/{TWIN}/data/commands/velocity")
        assert result is not None
        assert result.mqtt_topic == f"cyberwave/twin/{TWIN}/commands/velocity"
        assert result.channel == "commands/velocity"
        assert result.sensor_name is None

    def test_command_channel_with_sensor(self):
        result = zenoh_to_mqtt(f"cw/{TWIN}/data/commands/joint_positions/left_arm")
        assert result is not None
        assert result.mqtt_topic == (
            f"cyberwave/twin/{TWIN}/commands/joint_positions/left_arm"
        )
        assert result.channel == "commands/joint_positions"
        assert result.sensor_name == "left_arm"

    def test_event_channel(self):
        result = zenoh_to_mqtt(f"cw/{TWIN}/data/event")
        assert result is not None
        assert result.mqtt_topic == f"cyberwave/twin/{TWIN}/event"

    def test_model_health_channel(self):
        result = zenoh_to_mqtt(f"cw/{TWIN}/data/model_health")
        assert result is not None
        assert result.mqtt_topic == f"cyberwave/twin/{TWIN}/model_health"

    def test_with_mqtt_prefix(self):
        result = zenoh_to_mqtt(f"cw/{TWIN}/data/event", mqtt_prefix="staging")
        assert result is not None
        assert result.mqtt_topic == f"stagingcyberwave/twin/{TWIN}/event"

    def test_invalid_uuid_returns_none(self):
        assert zenoh_to_mqtt("cw/not-a-uuid/data/event") is None

    def test_missing_data_segment_returns_none(self):
        assert zenoh_to_mqtt(f"cw/{TWIN}/stream/event") is None

    def test_too_short_returns_none(self):
        assert zenoh_to_mqtt(f"cw/{TWIN}") is None

    def test_empty_channel_returns_none(self):
        assert zenoh_to_mqtt(f"cw/{TWIN}/data/") is None

    def test_empty_channel_before_sensor_returns_none(self):
        assert zenoh_to_mqtt(f"cw/{TWIN}/data//default") is None

    def test_empty_string_returns_none(self):
        assert zenoh_to_mqtt("") is None


class TestMqttToZenoh:
    def test_basic_topic(self):
        # CYB-5677: this was flattened to commands_sync_workflows.
        result = mqtt_to_zenoh(f"cyberwave/twin/{TWIN}/commands/sync_workflows")
        assert result is not None
        assert result.zenoh_key == f"cw/{TWIN}/data/commands/sync_workflows"
        assert result.twin_uuid == TWIN
        assert result.channel == "commands/sync_workflows"
        assert result.sensor_name is None

    def test_command_velocity_reaches_the_key_the_sim_reads(self):
        result = mqtt_to_zenoh(f"cyberwave/twin/{TWIN}/commands/velocity")
        assert result is not None
        assert result.zenoh_key == f"cw/{TWIN}/data/commands/velocity"
        assert result.channel == "commands/velocity"

    def test_single_segment_suffix(self):
        result = mqtt_to_zenoh(f"cyberwave/twin/{TWIN}/event")
        assert result is not None
        assert result.zenoh_key == f"cw/{TWIN}/data/event"
        assert result.channel == "event"

    def test_with_mqtt_prefix(self):
        result = mqtt_to_zenoh(
            f"stagingcyberwave/twin/{TWIN}/event",
            mqtt_prefix="staging",
        )
        assert result is not None
        assert result.zenoh_key == f"cw/{TWIN}/data/event"

    def test_custom_zenoh_prefix(self):
        result = mqtt_to_zenoh(
            f"cyberwave/twin/{TWIN}/event",
            zenoh_prefix="myprefix",
        )
        assert result is not None
        assert result.zenoh_key == f"myprefix/{TWIN}/data/event"

    def test_invalid_uuid_returns_none(self):
        assert mqtt_to_zenoh("cyberwave/twin/bad-uuid/event") is None

    def test_wrong_prefix_returns_none(self):
        assert mqtt_to_zenoh(f"other/twin/{TWIN}/event") is None

    def test_no_suffix_returns_none(self):
        assert mqtt_to_zenoh(f"cyberwave/twin/{TWIN}/") is None

    def test_no_slash_after_twin_returns_none(self):
        assert mqtt_to_zenoh(f"cyberwave/twin/{TWIN}") is None

    # What mqtt_to_zenoh returned at 641af0d86f, before the bridge carried
    # paths unchanged: the path with "/" replaced by "_".
    @pytest.mark.parametrize(
        ("suffix", "merge_base_channel"),
        [
            ("recording-state", "recording-state"),
            ("webrtc-offer", "webrtc-offer"),
            ("Alert", "Alert"),
            ("3d_map", "3d_map"),
            ("alert", "alert"),
            ("webrtc/Offer", "webrtc_Offer"),
            ("commands//velocity", "commands__velocity"),
            ("event/", "event_"),
        ],
    )
    def test_a_non_canonical_suffix_reaches_the_key_it_reached_before(
        self, suffix, merge_base_channel
    ):
        result = mqtt_to_zenoh(f"cyberwave/twin/{TWIN}/{suffix}")
        assert result is not None
        assert result.zenoh_key == f"cw/{TWIN}/data/{merge_base_channel}"
        assert result.channel == merge_base_channel
        assert result.sensor_name is None

    def test_a_non_canonical_suffix_keeps_the_prefixes(self):
        result = mqtt_to_zenoh(
            f"devcyberwave/twin/{TWIN}/recording-state",
            mqtt_prefix="dev",
            zenoh_prefix="edge",
        )
        assert result is not None
        assert result.zenoh_key == f"edge/{TWIN}/data/recording-state"

    @pytest.mark.parametrize("suffix", ["x*y", "**", "a/$*", "q?", "h#"])
    def test_a_suffix_with_a_zenoh_reserved_character_returns_none(self, suffix):
        assert mqtt_to_zenoh(f"cyberwave/twin/{TWIN}/{suffix}") is None

    def test_a_non_canonical_suffix_still_needs_a_uuid(self):
        assert mqtt_to_zenoh("cyberwave/twin/bad-uuid/recording-state") is None

    def test_empty_returns_none(self):
        assert mqtt_to_zenoh("") is None


class TestEveryChannelRoundTrips:
    """CYB-5677: no channel in the table loses or mangles a segment."""

    @pytest.mark.parametrize(("path", "channel", "sensor"), _channel_paths())
    def test_zenoh_to_mqtt_and_back(self, path, channel, sensor):
        zenoh_key = f"cw/{TWIN}/data/{path}"
        outbound = zenoh_to_mqtt(zenoh_key)
        assert outbound is not None
        assert outbound.mqtt_topic == f"cyberwave/twin/{TWIN}/{path}"
        assert (outbound.channel, outbound.sensor_name) == (channel, sensor)

        inbound = mqtt_to_zenoh(outbound.mqtt_topic)
        assert inbound is not None
        assert inbound.zenoh_key == zenoh_key
        assert (inbound.channel, inbound.sensor_name) == (channel, sensor)

    @pytest.mark.parametrize(("path", "channel", "sensor"), _channel_paths())
    def test_mqtt_to_zenoh_and_back_with_prefixes(self, path, channel, sensor):
        mqtt_topic = f"devcyberwave/twin/{TWIN}/{path}"
        inbound = mqtt_to_zenoh(mqtt_topic, mqtt_prefix="dev", zenoh_prefix="edge")
        assert inbound is not None
        assert inbound.zenoh_key == f"edge/{TWIN}/data/{path}"

        outbound = zenoh_to_mqtt(inbound.zenoh_key, mqtt_prefix="dev")
        assert outbound is not None
        assert outbound.mqtt_topic == mqtt_topic
        assert (outbound.channel, outbound.sensor_name) == (channel, sensor)

    @pytest.mark.parametrize("path", CONTRACT_PATHS)
    def test_every_contract_key_round_trips(self, path):
        outbound = zenoh_to_mqtt(f"cw/{TWIN}/data/{path}")
        assert outbound is not None
        assert outbound.mqtt_topic == f"cyberwave/twin/{TWIN}/{path}"
        inbound = mqtt_to_zenoh(outbound.mqtt_topic)
        assert inbound is not None
        assert inbound.zenoh_key == f"cw/{TWIN}/data/{path}"

    @pytest.mark.parametrize(
        ("path", "sensor"),
        [("frames/filtered", "filtered"), ("frames/overlay", "overlay")],
    )
    def test_filtered_and_overlay_frames_keep_their_sensor_slot(self, path, sensor):
        outbound = zenoh_to_mqtt(f"cw/{TWIN}/data/{path}")
        assert outbound is not None
        assert outbound.mqtt_topic == f"cyberwave/twin/{TWIN}/{path}"
        assert (outbound.channel, outbound.sensor_name) == ("frames", sensor)

    @pytest.mark.skipif(
        not _fixture_keys(), reason="Zenoh contract fixtures are not in this checkout"
    )
    @pytest.mark.parametrize("zenoh_key", _fixture_keys() or ["unused"])
    def test_every_fixture_key_round_trips(self, zenoh_key):
        outbound = zenoh_to_mqtt(zenoh_key)
        assert outbound is not None, zenoh_key
        inbound = mqtt_to_zenoh(
            outbound.mqtt_topic, zenoh_prefix=zenoh_key.split("/")[0]
        )
        assert inbound is not None, outbound.mqtt_topic
        assert inbound.zenoh_key == zenoh_key


class TestBuildOutboundSubscriptions:
    def test_single_twin_multiple_channels(self):
        keys = build_outbound_subscriptions([TWIN], ["model_output", "event"])
        assert f"cw/{TWIN}/data/model_output" in keys
        assert f"cw/{TWIN}/data/model_output/*" in keys
        assert f"cw/{TWIN}/data/event" in keys
        assert f"cw/{TWIN}/data/event/*" in keys
        assert len(keys) == 4

    def test_custom_prefix(self):
        keys = build_outbound_subscriptions([TWIN], ["event"], zenoh_prefix="myapp")
        assert f"myapp/{TWIN}/data/event" in keys

    def test_empty_twins(self):
        assert build_outbound_subscriptions([], ["event"]) == []

    def test_empty_channels(self):
        assert build_outbound_subscriptions([TWIN], []) == []


class TestBuildInboundSubscriptions:
    def test_single_twin_single_topic(self):
        topics = build_inbound_subscriptions([TWIN], ["commands/sync_workflows"])
        assert topics == [f"cyberwave/twin/{TWIN}/commands/sync_workflows"]

    def test_with_prefix(self):
        topics = build_inbound_subscriptions(
            [TWIN], ["commands/sync_workflows"], mqtt_prefix="dev"
        )
        assert topics == [f"devcyberwave/twin/{TWIN}/commands/sync_workflows"]

    def test_empty_twins(self):
        assert build_inbound_subscriptions([], ["commands/sync"]) == []

    def test_empty_topics(self):
        assert build_inbound_subscriptions([TWIN], []) == []


class TestFindEchoOverlaps:
    """An inbound topic the outbound side also subscribes to would loop."""

    def test_defaults_do_not_overlap(self, monkeypatch):
        monkeypatch.delenv("CYBERWAVE_BRIDGE_OUTBOUND_CHANNELS", raising=False)
        monkeypatch.delenv("CYBERWAVE_BRIDGE_INBOUND_TOPICS", raising=False)
        defaults = BridgeConfig()
        assert defaults.inbound_topics == ["commands/sync_workflows", "alert"]
        assert (
            find_echo_overlaps(defaults.outbound_channels, defaults.inbound_topics)
            == []
        )

    def test_same_channel_both_ways(self):
        assert find_echo_overlaps(["event"], ["event"]) == [("event", "event")]

    def test_inbound_sensor_key_under_an_outbound_channel(self):
        assert find_echo_overlaps(["model_output"], ["model_output/default"]) == [
            ("model_output", "model_output/default")
        ]

    def test_hierarchical_inbound_under_an_outbound_namespace(self):
        assert find_echo_overlaps(["commands"], ["commands/sync_workflows"]) == [
            ("commands", "commands/sync_workflows")
        ]

    def test_hierarchical_channel_both_ways(self):
        assert find_echo_overlaps(
            ["commands/sync_workflows"], ["commands/sync_workflows"]
        ) == [("commands/sync_workflows", "commands/sync_workflows")]

    @pytest.mark.parametrize("inbound", ["commands/+", "commands/#", "#", "+/velocity"])
    def test_mqtt_wildcards_on_the_inbound_side(self, inbound):
        assert find_echo_overlaps(["commands/velocity"], [inbound]) == [
            ("commands/velocity", inbound)
        ]

    @pytest.mark.parametrize("outbound", ["**", "commands/*", "*/sync_workflows"])
    def test_zenoh_wildcards_on_the_outbound_side(self, outbound):
        assert find_echo_overlaps([outbound], ["commands/sync_workflows"]) == [
            (outbound, "commands/sync_workflows")
        ]

    @pytest.mark.parametrize(
        ("outbound", "inbound"),
        [
            ("model_$*", "model_output"),
            ("model_$*", "model_output/default"),
            ("$*", "alert"),
            ("$*", "commands/sync_workflows"),
            ("a/$*_x/**", "a/b_x"),
            ("a/$*_x/**", "a/b_x/c/d"),
        ],
    )
    def test_zenoh_in_segment_wildcard_on_the_outbound_side(self, outbound, inbound):
        """A segment holding ``$*`` is checked as matching any one segment."""
        assert find_echo_overlaps([outbound], [inbound]) == [(outbound, inbound)]

    @pytest.mark.parametrize(
        ("outbound", "inbound"),
        [
            ("model_$*/default", "event"),
            ("$*", "commands/joint_positions/left"),
            ("a/$*_x/**", "a"),
            ("a/$*_x/**", "b/c_x"),
        ],
    )
    def test_zenoh_in_segment_wildcard_still_needs_the_other_segments(
        self, outbound, inbound
    ):
        assert find_echo_overlaps([outbound], [inbound]) == []

    def test_two_levels_below_an_outbound_channel_is_not_subscribed(self):
        """The outbound side reaches one level below a channel, not two."""
        assert find_echo_overlaps(["commands"], ["commands/joint_positions/left"]) == []

    def test_parent_inbound_does_not_cover_a_child_outbound(self):
        assert find_echo_overlaps(["commands/velocity"], ["commands"]) == []

    @pytest.mark.parametrize(
        ("outbound", "inbound"),
        [
            ("webrtc_Offer", "webrtc/Offer"),
            ("a_1b", "a/1b"),
            ("recording-state", "recording-state"),
            ("webrtc_Offer", "webrtc/+"),
            ("alert", "alert/#"),
            ("alert_x", "alert/#"),
            ("*", "webrtc/+"),
            ("model_$*", "alert/#"),
        ],
    )
    def test_a_non_canonical_inbound_topic_is_checked_on_its_flattened_key(
        self, outbound, inbound
    ):
        assert find_echo_overlaps([outbound], [inbound]) == [(outbound, inbound)]

    @pytest.mark.parametrize(
        ("outbound", "inbound"),
        [
            ("webrtc", "webrtc/Offer"),
            ("alertx", "alert/#"),
            ("x/**", "webrtc/+"),
            ("event", "x*y"),
        ],
    )
    def test_a_flattened_key_the_outbound_side_does_not_reach(self, outbound, inbound):
        assert find_echo_overlaps([outbound], [inbound]) == []

    def test_disjoint_channels(self):
        assert (
            find_echo_overlaps(["event", "model_output"], ["alert", "commands/+"]) == []
        )
