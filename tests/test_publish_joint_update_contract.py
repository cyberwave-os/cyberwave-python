"""``update_joints_state`` and ``update_joint_state`` against the joint contract.

The golden fixtures ``joint/v1/update.json`` (aggregated) and
``joint/v1/update_single.json`` in ``common/protobuf/fixtures/mqtt/`` are the
contract's payloads, so the SDK has to put the same topic and the same field
names and types on the wire.

The aggregated fixture is a follower on another computer than the rig master,
so the SDK stamps it (``source_timestamp_ns``, ``clock_id``,
``clock_epoch_offset_ns``) and declares its clock against the master's
(``rig_clock``). The test makes the fixture's clock this computer's and feeds
a rig clock estimator the master's sample, the Zenoh ``data/rig_clock`` golden
payload, at the receive time the fixture's declaration records.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from _wire_contract import assert_matches, load, make_client, needs, sent

from cyberwave.driver.rig_clock import (
    RigClockEstimator,
    RigClockSample,
    set_active_rig_clock,
)
from cyberwave.mqtt import CyberwaveMQTTClient

AGGREGATED = "joint/v1/update.json"
SINGLE = "joint/v1/update_single.json"
# The master's clock sample, the Zenoh contract's golden payload.
RIG_CLOCK = "../zenoh/data/v1/rig_clock.json"
pytestmark = needs(AGGREGATED, SINGLE, RIG_CLOCK)


def _client(payload: dict[str, Any]) -> CyberwaveMQTTClient:
    return make_client(client_id=payload["session_id"], announce_twin_sessions=False)


@pytest.fixture
def follower_clock() -> Iterator[None]:
    """The fixture's clock is this computer's, linked to the fixture's master.

    The estimator gets the master sample the fixture's ``rig_clock`` was
    measured from, and reads the declaration at a fixed local time, so the
    declaration it adds is the fixture's to the nanosecond.
    """
    payload = load(AGGREGATED)["payload"]
    sample = RigClockSample.from_wire(load(RIG_CLOCK)["payload"])
    assert sample is not None
    observed = payload["rig_clock"]["observed_at_ns"]
    # Read 5,456,789 ns after the sample: 272 ns of the 50 ppm drift allowance.
    now = observed + 5_456_789
    estimator = RigClockEstimator(payload["clock_id"], clock=lambda: now)
    estimator.add(sample, receive_ns=observed)
    with patch(
        "cyberwave.utils.source_time.local_clock_id",
        return_value=payload["clock_id"],
    ):
        set_active_rig_clock(estimator)
        try:
            yield
        finally:
            set_active_rig_clock(None)


def test_update_joints_state_sends_the_aggregated_shape(
    paho: MagicMock, follower_clock: None
) -> None:
    fixture = load(AGGREGATED)
    payload = fixture["payload"]
    _client(payload).update_joints_state(
        fixture["topic"].split("/")[2],
        payload["positions"],
        source_type=payload["source_type"],
        velocities=payload["velocities"],
        efforts=payload["efforts"],
        accelerations=payload["accelerations"],
        timestamp=payload["timestamp"],
        source_subtype=payload["source_subtype"],
        workload_uuid=payload["workload_uuid"],
        session_id=payload["session_id"],
        camera_frame_counters=payload["camera_frame_counters"],
        stream_instance_id=payload["stream_instance_id"],
        applied_position_targets=payload["applied_position_targets"],
        source_timestamp_ns=payload["source_timestamp_ns"],
        clock_id=payload["clock_id"],
    )

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    # The wall/monotonic offset is read from this computer's clocks.
    assert_matches(message, payload, stamped={"clock_epoch_offset_ns"})


def test_update_joint_state_sends_the_single_joint_shape(paho: MagicMock) -> None:
    fixture = load(SINGLE)
    payload = fixture["payload"]
    _client(payload).update_joint_state(
        fixture["topic"].split("/")[2],
        payload["joint_name"],
        position=payload["joint_state"]["position"],
        velocity=payload["joint_state"]["velocity"],
        timestamp=payload["timestamp"],
        source_type=payload["source_type"],
    )

    topic, message = sent(paho)
    assert topic == fixture["topic"]
    assert_matches(message, payload)
