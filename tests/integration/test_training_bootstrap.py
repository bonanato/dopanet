from __future__ import annotations

from dopenet.app.trainer import train
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary


def test_training_bootstrap_emits_prediction_and_updates_vote_weights() -> None:
    brainstem, vote_neurons = train_binary._build_runtime()
    feature_neurons = {
        neuron_id: neuron
        for worker in brainstem.workers.values()
        for neuron_id, neuron in worker.neurons.items()
        if not neuron_id.startswith("vote:")
    }
    feature_neuron_id = sorted(feature_neurons)[0]
    feature_neuron = feature_neurons[feature_neuron_id]
    input_source_id = sorted(feature_neuron.incoming_weights)[0]
    input_index = int(input_source_id.removeprefix("input:"))
    preferred_vote_neuron = max(
        vote_neurons,
        key=lambda neuron: neuron.incoming_weights[feature_neuron_id],
    )
    initial_vote_weights = {
        neuron.neuron_id: dict(neuron.incoming_weights)
        for neuron in vote_neurons
    }

    sample = BinaryFashionMnistSample(
        sample_id="bootstrap-sample",
        label=_parse_vote_class_id(preferred_vote_neuron.neuron_id),
        activations=(
            InputActivation(index=input_index, value=1.0),
        ),
    )

    metrics = train(brainstem=brainstem, samples=[sample], max_iterations=1)

    assert metrics["predictions"][0][1] is not None
    assert metrics["predictions"][0][1] == sample.label
    assert (
        preferred_vote_neuron.incoming_weights[feature_neuron_id]
        > initial_vote_weights[preferred_vote_neuron.neuron_id][feature_neuron_id]
    )
    assert any(
        neuron.incoming_weights[source_id] != initial_vote_weights[neuron.neuron_id][source_id]
        for neuron in vote_neurons
        for source_id in neuron.incoming_weights
    )


def _parse_vote_class_id(neuron_id: str) -> int | str:
    class_id = neuron_id.split(":", maxsplit=1)[1]
    if class_id.isdigit():
        return int(class_id)
    return class_id
