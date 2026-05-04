import pytest

from dopenet.domain.events import RewardEvent, SpikeEvent
from dopenet.domain.neuron import Neuron


def test_positive_rewards_do_not_raise_weight_above_maximum() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=1.0,
        learning_rate=1.0,
        min_weight=0.0,
        max_weight=1.5,
        incoming_weights={"source": 1.0},
    )

    for iteration_index in range(5):
        _apply_reward_update(
            neuron=neuron,
            iteration_index=iteration_index,
            reward=1.0,
        )

    assert neuron.incoming_weights["source"] == pytest.approx(1.5)


def test_negative_rewards_do_not_lower_weight_below_minimum() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=1.0,
        learning_rate=1.0,
        min_weight=0.25,
        max_weight=2.0,
        incoming_weights={"source": 1.0},
    )

    for iteration_index in range(5):
        _apply_reward_update(
            neuron=neuron,
            iteration_index=iteration_index,
            reward=-1.0,
        )

    assert neuron.incoming_weights["source"] == pytest.approx(0.25)


def _apply_reward_update(
    *,
    neuron: Neuron,
    iteration_index: int,
    reward: float,
) -> None:
    iteration_id = f"iter-{iteration_index}"
    neuron.on_spike(
        SpikeEvent(
            iteration_id=iteration_id,
            source_id="source",
            value=1.0,
        )
    )
    neuron.on_reward(
        RewardEvent(
            iteration_id=iteration_id,
            reward=reward,
        )
    )
