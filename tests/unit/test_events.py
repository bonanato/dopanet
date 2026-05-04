from __future__ import annotations

import pytest

from dopenet.domain.events import (
    InputActivation,
    RewardEvent,
    SpikeEvent,
    StimulusEvent,
    VoteEvent,
    deserialise_event,
    serialise_event,
)


def test_event_types_import_and_construct() -> None:
    activation = InputActivation(index=0, value=0.25)
    stimulus = StimulusEvent(
        iteration_id="iter-1",
        sample_id="sample-1",
        label=7,
        activations=[activation],
    )
    spike = SpikeEvent(iteration_id="iter-1", source_id="neuron-1", value=0.5)
    vote = VoteEvent(
        iteration_id="iter-1",
        neuron_id="neuron-2",
        class_id="cat",
        value=0.8,
    )
    reward = RewardEvent(iteration_id="iter-1", reward=1.0)

    assert stimulus.activations == (activation,)
    assert spike.source_id == "neuron-1"
    assert vote.class_id == "cat"
    assert reward.reward == 1.0


@pytest.mark.parametrize(
    ("event", "expected_type"),
    [
        (
            StimulusEvent(
                iteration_id="iter-1",
                sample_id="sample-1",
                label=3,
                activations=[
                    InputActivation(index=0, value=0.1),
                    InputActivation(index=1, value=0.2),
                ],
            ),
            "stimulus",
        ),
        (SpikeEvent(iteration_id="iter-2", source_id="axon-3", value=0.6), "spike"),
        (
            VoteEvent(
                iteration_id="iter-3",
                neuron_id="neuron-7",
                class_id="shoe",
                value=0.9,
            ),
            "vote",
        ),
        (RewardEvent(iteration_id="iter-4", reward=-0.25), "reward"),
    ],
)
def test_event_round_trip(event: object, expected_type: str) -> None:
    payload = serialise_event(event)

    assert payload["type"] == expected_type
    assert deserialise_event(payload) == event


def test_stimulus_payload_is_json_friendly() -> None:
    event = StimulusEvent(
        iteration_id="iter-5",
        sample_id="sample-9",
        label="dog",
        activations=[InputActivation(index=2, value=0.75)],
    )

    payload = serialise_event(event)

    assert payload == {
        "type": "stimulus",
        "iteration_id": "iter-5",
        "sample_id": "sample-9",
        "label": "dog",
        "activations": [{"index": 2, "value": 0.75}],
    }


def test_deserialise_event_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="Unknown event type"):
        deserialise_event({"type": "unknown"})


def test_deserialise_event_rejects_missing_type() -> None:
    with pytest.raises(ValueError, match="payload type"):
        deserialise_event({"iteration_id": "iter-1"})


def test_deserialise_event_rejects_invalid_activation_payload() -> None:
    payload = {
        "type": "stimulus",
        "iteration_id": "iter-1",
        "sample_id": "sample-1",
        "label": 1,
        "activations": ["not-a-dict"],
    }

    with pytest.raises(TypeError, match="activation payloads"):
        deserialise_event(payload)
