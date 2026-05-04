from __future__ import annotations

from pytest import MonkeyPatch

from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary


def test_in_memory_training_respects_weight_bounds(monkeypatch: MonkeyPatch) -> None:
    experiment_config = train_binary.ExperimentConfig(
        transport="in-memory",
        max_iterations=6,
        epochs=3,
        seed=0,
        max_train_samples=8,
        max_eval_samples=4,
        max_weight=1.0,
    )
    samples = _build_balanced_synthetic_samples(experiment_config)
    monkeypatch.setattr(
        train_binary,
        "_build_samples",
        lambda *, data_dir=None: samples,
    )

    result = train_binary.run_experiment(experiment_config)

    assert result.metrics["epochs"] == 3
    assert result.metrics["total_samples"] > 0
    assert result.vote_weight_min >= experiment_config.min_weight
    assert result.vote_weight_max <= experiment_config.max_weight


def _build_balanced_synthetic_samples(
    experiment_config: train_binary.ExperimentConfig,
) -> tuple[BinaryFashionMnistSample, ...]:
    brainstem, vote_neurons = train_binary._build_runtime(
        experiment_config=experiment_config,
    )
    feature_neurons = {
        neuron_id: neuron
        for worker in brainstem.workers.values()
        for neuron_id, neuron in worker.neurons.items()
        if not neuron_id.startswith("vote:")
    }
    input_index_by_label: dict[int | str, int] = {}

    for feature_neuron_id in sorted(feature_neurons):
        preferred_vote_neuron = max(
            vote_neurons,
            key=lambda neuron: neuron.incoming_weights[feature_neuron_id],
        )
        label = _parse_vote_class_id(preferred_vote_neuron.neuron_id)
        if label in input_index_by_label:
            continue
        input_source_id = sorted(feature_neurons[feature_neuron_id].incoming_weights)[0]
        input_index_by_label[label] = int(input_source_id.removeprefix("input:"))
        if len(input_index_by_label) == len(vote_neurons):
            break

    if len(input_index_by_label) < 2:
        raise AssertionError("Expected at least two classes in the bootstrapped runtime")

    samples: list[BinaryFashionMnistSample] = []
    for label in sorted(input_index_by_label, key=str):
        input_index = input_index_by_label[label]
        for sample_index in range(4):
            samples.append(
                BinaryFashionMnistSample(
                    sample_id=f"{label}-{sample_index}",
                    label=label,
                    activations=(InputActivation(index=input_index, value=1.0),),
                )
            )
    return tuple(samples)


def _parse_vote_class_id(neuron_id: str) -> int | str:
    class_id = neuron_id.split(":", maxsplit=1)[1]
    if class_id.isdigit():
        return int(class_id)
    return class_id
