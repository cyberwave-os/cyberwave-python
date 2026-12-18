"""The rig master's clock stream against its Zenoh contract.

``zenoh/data/v1/rig_clock.json`` in ``common/protobuf/fixtures/`` is the
golden ``data/rig_clock`` sample (``cyberwave.zenoh.data.v1.RigClockSample``):
``RigClockPublisher`` has to send exactly its keys, and a follower has to read
it back.
"""

from __future__ import annotations

import json
from unittest.mock import patch

from _wire_contract import assert_matches, load, needs

from cyberwave.driver.rig_clock import RigClockPublisher, RigClockSample

RIG_CLOCK = "../zenoh/data/v1/rig_clock.json"
pytestmark = needs(RIG_CLOCK)


def test_the_publisher_sends_the_fixture() -> None:
    payload = load(RIG_CLOCK)["payload"]
    sent: list[bytes] = []
    publisher = RigClockPublisher(
        sent.append, payload["master_twin_uuid"], payload["clock_id"]
    )
    with (
        patch(
            "cyberwave.driver.rig_clock.monotonic_ns",
            return_value=payload["monotonic_ns"],
        ),
        patch(
            "cyberwave.driver.rig_clock.clock_epoch_offset_ns",
            return_value=payload["wall_ns"] - payload["monotonic_ns"],
        ),
    ):
        publisher.publish_once()

    (raw,) = sent
    # Bare JSON, no sample header.
    assert raw.startswith(b"{")
    message = json.loads(raw)
    assert_matches(message, payload)
    assert message == payload


def test_a_follower_reads_the_fixture() -> None:
    payload = load(RIG_CLOCK)["payload"]
    sample = RigClockSample.from_wire(json.dumps(payload).encode())
    assert sample is not None
    assert sample.to_wire() == payload
