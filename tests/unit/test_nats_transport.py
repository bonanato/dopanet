from __future__ import annotations

import pytest

from dopenet.app.worker import RoutedReward, RoutedSpike
from dopenet.domain.events import VoteEvent
from dopenet.transport import nats as nats_transport


def test_serialise_and_deserialise_routed_spike() -> None:
    event = RoutedSpike(
        iteration_id="iter-1",
        source_id="source-1",
        target_ids=("neuron-1", "neuron-2"),
        value=1.0,
    )

    payload = nats_transport._serialise_worker_message(event)

    assert payload == {
        "kind": "routed_spike",
        "iteration_id": "iter-1",
        "source_id": "source-1",
        "target_ids": ["neuron-1", "neuron-2"],
        "value": 1.0,
    }
    assert nats_transport._deserialise_worker_message(payload) == event


def test_serialise_and_deserialise_routed_reward() -> None:
    event = RoutedReward(
        iteration_id="iter-2",
        target_ids=("neuron-3",),
        reward=-0.5,
    )

    payload = nats_transport._serialise_worker_message(event)

    assert payload == {
        "kind": "routed_reward",
        "iteration_id": "iter-2",
        "target_ids": ["neuron-3"],
        "reward": -0.5,
    }
    assert nats_transport._deserialise_worker_message(payload) == event


def test_serialise_and_deserialise_vote_event() -> None:
    event = VoteEvent(
        iteration_id="iter-3",
        neuron_id="vote:7",
        class_id=7,
        value=1.0,
    )

    payload = nats_transport._serialise_vote(event)

    assert payload == {
        "kind": "vote",
        "iteration_id": "iter-3",
        "neuron_id": "vote:7",
        "class_id": 7,
        "value": 1.0,
    }
    assert nats_transport._deserialise_vote(payload) == event


def test_constructing_without_nats_py_raises_runtime_error(monkeypatch) -> None:
    monkeypatch.setattr(nats_transport, "nats", None)

    with pytest.raises(RuntimeError, match="nats-py is required for NatsTransport"):
        nats_transport.NatsTransport("nats://127.0.0.1:4222")
