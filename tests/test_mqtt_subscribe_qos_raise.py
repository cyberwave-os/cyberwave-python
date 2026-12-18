"""A shared MQTT topic runs at the highest QoS its subscribers ask for (CYB-5354)."""

from __future__ import annotations

import itertools
from typing import Any

import paho.mqtt.client as paho
from _mqtt_fakes import mqtt_client
from paho.mqtt.subscribeoptions import SubscribeOptions

TOPIC = "dev/shared/topic"


def _handler(_data: Any) -> None:
    pass


def _subscribes(client: Any) -> list[Any]:
    return [call for call in client.client.subscribe.call_args_list if call.args[0] == TOPIC]


def _manual_acks(client: Any) -> None:
    """A paho stand-in that leaves every SUBSCRIBE pending until the test acks it."""
    mids = itertools.count(1)
    client.client.subscribe.side_effect = lambda *_a, **_k: (paho.MQTT_ERR_SUCCESS, next(mids))


def test_a_later_slot_with_a_higher_qos_raises_the_subscription() -> None:
    client = mqtt_client()
    _manual_acks(client)
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="mixin")
    client._on_subscribe(None, None, 1, [0])

    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="registry")

    calls = _subscribes(client)
    assert len(calls) == 2
    raised = calls[1]
    assert "qos" not in raised.kwargs  # paho v5 rejects options together with qos
    options = raised.kwargs["options"]
    assert isinstance(options, SubscribeOptions)
    assert options.QoS == 1
    assert options.retainHandling == SubscribeOptions.RETAIN_SEND_IF_NEW_SUB
    assert not options.noLocal
    assert client._subscribe_qos[TOPIC] == 1
    assert not client.is_subscribed(TOPIC)

    client._on_subscribe(None, None, 2, [1])
    assert client.is_subscribed(TOPIC)


def test_an_equal_or_lower_qos_sends_no_subscribe() -> None:
    client = mqtt_client()
    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="a")
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="b")
    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="c")
    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="a")

    assert len(_subscribes(client)) == 1
    assert client._subscribe_qos[TOPIC] == 1
    assert set(client._handlers[TOPIC]) == {"a", "b", "c"}


def test_the_same_slot_asking_for_more_raises_too() -> None:
    client = mqtt_client()
    first = lambda _data: None  # noqa: E731
    second = lambda _data: None  # noqa: E731
    client.subscribe(TOPIC, first, qos=0)

    client.subscribe(TOPIC, second, qos=1)

    calls = _subscribes(client)
    assert len(calls) == 2
    assert calls[1].kwargs["options"].QoS == 1
    assert client._subscribe_qos[TOPIC] == 1
    assert client._handlers[TOPIC] == {None: second}


def test_a_raise_keeps_the_topic_no_local_setting() -> None:
    client = mqtt_client()
    client.subscribe(TOPIC, _handler, qos=0, no_local=True, subscriber_key="joints")

    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="observer")

    calls = _subscribes(client)
    assert len(calls) == 2
    raised = calls[1]
    assert "qos" not in raised.kwargs
    options = raised.kwargs["options"]
    assert (options.QoS, options.noLocal, options.retainHandling) == (
        1,
        True,
        SubscribeOptions.RETAIN_SEND_IF_NEW_SUB,
    )
    stored = client._subscribe_options[TOPIC]
    assert (stored.QoS, stored.noLocal) == (1, True)


def test_on_mqtt_311_a_raise_passes_the_qos_without_options() -> None:
    client = mqtt_client(protocol=paho.MQTTv311)
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="mixin")

    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="registry")

    calls = _subscribes(client)
    assert len(calls) == 2
    raised = calls[1]
    assert raised.kwargs == {"qos": 1}
    assert client._subscribe_qos[TOPIC] == 1
    assert TOPIC not in client._subscribe_options


def test_a_raise_while_offline_is_applied_on_connect() -> None:
    client = mqtt_client()
    client.connected = False
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="mixin")

    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="registry")

    assert _subscribes(client) == []
    assert client._subscribe_qos[TOPIC] == 1

    client._on_connect(client.client, None, None, 0)

    resubscribes = _subscribes(client)
    assert len(resubscribes) == 1
    assert resubscribes[0].kwargs == {"qos": 1}


def test_the_qos_is_not_lowered_while_the_topic_has_handlers() -> None:
    client = mqtt_client()
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="mixin")
    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="registry")

    client.unsubscribe(TOPIC, subscriber_key="registry")

    assert set(client._handlers[TOPIC]) == {"mixin"}
    assert client._subscribe_qos[TOPIC] == 1
    client.client.unsubscribe.assert_not_called()


def test_a_released_topic_starts_again_from_its_new_first_qos() -> None:
    client = mqtt_client()
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="mixin")
    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="registry")
    client.unsubscribe(TOPIC)

    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="mixin")

    assert client._subscribe_qos[TOPIC] == 0


def test_a_refused_raise_keeps_the_raised_qos_for_the_next_connect() -> None:
    client = mqtt_client()
    _manual_acks(client)
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="mixin")
    client._on_subscribe(None, None, 1, [0])
    client.client.subscribe.side_effect = lambda *_a, **_k: (paho.MQTT_ERR_NO_CONN, None)

    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="registry")

    assert client._subscribe_qos[TOPIC] == 1
    assert client._pending_subscriptions == {}

    _manual_acks(client)
    client._on_connect(client.client, None, None, 0)
    assert _subscribes(client)[-1].kwargs == {"qos": 1}


def test_a_raise_goes_from_qos_1_to_2_and_not_back() -> None:
    client = mqtt_client()
    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="a")
    client.subscribe(TOPIC, _handler, qos=2, subscriber_key="b")
    client.subscribe(TOPIC, _handler, qos=1, subscriber_key="c")

    calls = _subscribes(client)
    assert len(calls) == 2
    assert calls[1].kwargs["options"].QoS == 2
    assert client._subscribe_qos[TOPIC] == 2


def test_a_stale_lower_raise_changes_nothing() -> None:
    client = mqtt_client()
    client.subscribe(TOPIC, _handler, qos=0, subscriber_key="a")
    client.subscribe(TOPIC, _handler, qos=2, subscriber_key="b")

    client._raise_subscription_qos(TOPIC, 1)

    assert client._subscribe_qos[TOPIC] == 2
    assert len(_subscribes(client)) == 2
