from __future__ import annotations

import json
from pathlib import Path

from pytest import CaptureFixture, MonkeyPatch

from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary


def test_in_memory_training_supports_margin_support_confidence_scaling(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    disabled_config = train_binary.ExperimentConfig(
        transport="in-memory",
        max_iterations=6,
        epochs=2,
        seed=0,
        patch_size=2,
        stride=4,
        learning_rate=0.2,
        vote_threshold=1.0,
        max_weight=1.5,
        model_selection="best",
        max_train_samples=8,
        max_eval_samples=4,
        confidence_reward_mode="none",
        confidence_strength=0.0,
        confidence_support_bias=2.0,
    )
    enabled_output_path = tmp_path / "confidence-support-run.json"
    enabled_config = train_binary.ExperimentConfig(
        transport="in-memory",
        max_iterations=6,
        epochs=2,
        seed=0,
        patch_size=2,
        stride=4,
        learning_rate=0.2,
        vote_threshold=1.0,
        max_weight=1.5,
        model_selection="best",
        max_train_samples=8,
        max_eval_samples=4,
        confidence_reward_mode="margin_support",
        confidence_strength=0.25,
        confidence_support_bias=2.0,
        output_json=enabled_output_path,
    )
    samples = _build_balanced_synthetic_samples(disabled_config)
    monkeypatch.setattr(
        train_binary,
        "_build_samples",
        lambda *, data_dir=None: samples,
    )

    disabled_result = train_binary.run_experiment(disabled_config)
    enabled_result = train_binary.run_experiment(enabled_config)

    assert disabled_result.metrics["total_samples"] > 0
    assert enabled_result.metrics["total_samples"] > 0
    assert set(disabled_result.metrics) == set(enabled_result.metrics)
    assert set(disabled_result.evaluation_metrics) == set(enabled_result.evaluation_metrics)

    train_binary.main(experiment_config=enabled_config)
    captured = capsys.readouterr().out

    assert "confidence_reward_mode=margin_support" in captured
    assert "confidence_strength=0.250" in captured
    assert "confidence_support_bias=2.000" in captured
    assert enabled_output_path.exists()

    export_payload = json.loads(enabled_output_path.read_text())
    assert export_payload["epoch_metrics"]["confidence_reward_mode"] == "margin_support"
    assert export_payload["epoch_metrics"]["confidence_strength"] == 0.25
    assert export_payload["epoch_metrics"]["confidence_support_bias"] == 2.0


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
