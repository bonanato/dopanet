from dopenet.domain.events import RewardEvent, SpikeEvent
from dopenet.domain.neuron import Neuron
from dopenet.domain.plasticity import EligibilityTrace


def test_invalid_threshold_is_rejected() -> None:
    try:
        Neuron(neuron_id="n1", threshold=0.0, incoming_weights={"s1": 1.0})
    except ValueError as error:
        assert str(error) == "threshold must be greater than 0"
    else:
        raise AssertionError("Expected ValueError for non-positive threshold")


def test_negative_learning_rate_is_rejected() -> None:
    try:
        Neuron(
            neuron_id="n1",
            threshold=1.0,
            learning_rate=-0.1,
            incoming_weights={"s1": 1.0},
        )
    except ValueError as error:
        assert str(error) == "learning_rate must be greater than or equal to 0"
    else:
        raise AssertionError("Expected ValueError for negative learning_rate")


def test_spike_below_threshold_returns_none() -> None:
    neuron = Neuron(neuron_id="n1", threshold=1.0, incoming_weights={"s1": 0.5})

    emitted = neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))

    assert emitted is None
    assert neuron.membrane == 0.5
    assert neuron.eligibility["s1"].post_fired is False


def test_spike_at_threshold_emits_output_spike() -> None:
    neuron = Neuron(neuron_id="n1", threshold=0.5, incoming_weights={"s1": 0.5})

    emitted = neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))

    assert emitted == SpikeEvent(iteration_id="iter-1", source_id="n1", value=1.0)
    assert neuron.eligibility["s1"].post_fired is True


def test_membrane_resets_after_firing() -> None:
    neuron = Neuron(neuron_id="n1", threshold=1.0, incoming_weights={"s1": 0.75})

    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=2.0))

    assert neuron.membrane == 0.0


def test_unknown_source_is_ignored() -> None:
    neuron = Neuron(neuron_id="n1", threshold=1.0, incoming_weights={"s1": 0.5})

    emitted = neuron.on_spike(
        SpikeEvent(iteration_id="iter-1", source_id="missing", value=2.0)
    )

    assert emitted is None
    assert neuron.membrane == 0.0
    assert neuron.eligibility == {}


def test_reward_updates_only_matching_iteration_traces() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=1.0,
        learning_rate=0.2,
        incoming_weights={"s1": 0.5, "s2": 0.25},
    )
    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=2.0))
    neuron.eligibility["s2"] = EligibilityTrace(
        iteration_id="iter-2",
        pre_value=3.0,
        post_fired=True,
    )

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=0.5))

    assert neuron.incoming_weights["s1"] == 0.7
    assert neuron.incoming_weights["s2"] == 0.25
    assert "s1" not in neuron.eligibility
    assert "s2" in neuron.eligibility


def test_reward_does_not_update_weight_when_post_fired_is_false() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=2.0,
        learning_rate=0.2,
        incoming_weights={"s1": 0.5},
    )
    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=1.0))

    assert neuron.incoming_weights["s1"] == 0.5


def test_processed_iteration_eligibility_is_cleared_after_reward() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=1.0,
        incoming_weights={"s1": 1.0},
    )
    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=1.0))

    assert neuron.eligibility == {}


def test_invalid_trace_ablation_mode_is_rejected() -> None:
    try:
        Neuron(
            neuron_id="n1",
            threshold=1.0,
            incoming_weights={"s1": 1.0},
            trace_ablation_mode="bad_value",
        )
    except ValueError as error:
        assert "trace_ablation_mode" in str(error)
    else:
        raise AssertionError("Expected ValueError for invalid trace_ablation_mode")


def test_no_post_gate_updates_unfired_synapse() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=10.0,  # high threshold — neuron will not fire
        learning_rate=0.2,
        incoming_weights={"s1": 0.5},
        trace_ablation_mode="no_post_gate",
    )
    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))
    assert neuron.eligibility["s1"].post_fired is False

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=1.0))

    assert abs(neuron.incoming_weights["s1"] - 0.7) < 1e-9


def test_normal_mode_does_not_update_unfired_synapse() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=10.0,
        learning_rate=0.2,
        incoming_weights={"s1": 0.5},
        trace_ablation_mode="none",
    )
    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=1.0))

    assert neuron.incoming_weights["s1"] == 0.5


def test_no_post_gate_clears_eligibility_after_reward() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=10.0,
        incoming_weights={"s1": 0.5},
        trace_ablation_mode="no_post_gate",
    )
    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=1.0))

    assert neuron.eligibility == {}


def test_no_post_gate_zero_reward_leaves_weight_unchanged() -> None:
    """Zero reward produces a zero delta regardless of mode."""
    neuron = Neuron(
        neuron_id="n1",
        threshold=10.0,
        learning_rate=0.2,
        incoming_weights={"s1": 0.5},
        trace_ablation_mode="no_post_gate",
    )
    neuron.on_spike(SpikeEvent(iteration_id="iter-1", source_id="s1", value=1.0))

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=0.0))

    assert neuron.incoming_weights["s1"] == 0.5


def test_no_post_gate_does_not_update_stale_iteration_trace() -> None:
    neuron = Neuron(
        neuron_id="n1",
        threshold=10.0,
        learning_rate=0.2,
        incoming_weights={"s1": 0.5},
        trace_ablation_mode="no_post_gate",
    )
    # Plant a stale trace from a different iteration
    neuron.eligibility["s1"] = EligibilityTrace(
        iteration_id="iter-99", pre_value=1.0, post_fired=False
    )

    neuron.on_reward(RewardEvent(iteration_id="iter-1", reward=1.0))

    assert neuron.incoming_weights["s1"] == 0.5
    assert "s1" in neuron.eligibility
