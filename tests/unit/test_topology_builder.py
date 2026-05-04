import pytest

from dopenet.domain.topology import build_receptive_field_topology


def test_build_receptive_field_topology_returns_sharded_neurons() -> None:
    shards = build_receptive_field_topology(
        patch_size=2,
        stride=2,
        shard_count=2,
        threshold=1.5,
        learning_rate=0.2,
        initial_weight=0.25,
    )

    assert len(shards) == 2
    assert len(shards[0].neurons) == 98
    assert len(shards[1].neurons) == 98

    first_neuron = shards[0].neurons["rf-0-0"]
    assert first_neuron.threshold == 1.5
    assert first_neuron.learning_rate == 0.2
    assert first_neuron.incoming_weights == {
        "input:0": 0.25,
        "input:1": 0.25,
        "input:28": 0.25,
        "input:29": 0.25,
    }


def test_build_receptive_field_topology_covers_last_patch() -> None:
    shards = build_receptive_field_topology(
        patch_size=3,
        stride=5,
        shard_count=3,
    )

    last_neuron = next(
        shard.neurons["rf-25-25"]
        for shard in shards
        if "rf-25-25" in shard.neurons
    )

    assert len(last_neuron.incoming_weights) == 9
    assert "input:725" in last_neuron.incoming_weights
    assert "input:783" in last_neuron.incoming_weights


def test_build_receptive_field_topology_rejects_invalid_patch_size() -> None:
    with pytest.raises(ValueError, match="patch_size"):
        build_receptive_field_topology(patch_size=29, stride=1, shard_count=1)
