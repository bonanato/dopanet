from __future__ import annotations

from pytest import MonkeyPatch

from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary


def test_in_memory_experiment_selects_best_epoch_by_default(
    monkeypatch: MonkeyPatch,
) -> None:
    samples = _build_samples()
    experiment_config = train_binary.ExperimentConfig(
        transport="in-memory",
        max_iterations=4,
        epochs=3,
        seed=0,
        train_ratio=2 / 3,
        max_train_samples=4,
        max_eval_samples=2,
    )
    monkeypatch.setattr(
        train_binary,
        "_build_samples",
        lambda *, data_dir=None: samples,
    )

    result = train_binary.run_experiment(experiment_config)
    evaluation_accuracies = [
        epoch_metric["evaluation_accuracy"]
        for epoch_metric in result.metrics["epoch_metrics"]
    ]
    expected_best_accuracy = max(evaluation_accuracies)
    expected_best_epoch_index = next(
        epoch_metric["epoch_index"]
        for epoch_metric in result.metrics["epoch_metrics"]
        if epoch_metric["evaluation_accuracy"] == expected_best_accuracy
    )

    assert result.metrics["selected_model"] == "best"
    assert result.metrics["selected_epoch_index"] == expected_best_epoch_index
    assert result.metrics["selected_evaluation_accuracy"] == expected_best_accuracy


def test_in_memory_experiment_stops_early_when_patience_is_exhausted(
    monkeypatch: MonkeyPatch,
) -> None:
    samples = _build_samples()
    experiment_config = train_binary.ExperimentConfig(
        transport="in-memory",
        max_iterations=4,
        epochs=4,
        seed=0,
        train_ratio=2 / 3,
        max_train_samples=4,
        max_eval_samples=2,
        learning_rate=0.0,
        patience=1,
    )
    monkeypatch.setattr(
        train_binary,
        "_build_samples",
        lambda *, data_dir=None: samples,
    )

    result = train_binary.run_experiment(experiment_config)

    assert result.metrics["stopped_early"] is True
    assert result.metrics["stop_reason"] == "no evaluation improvement for 1 consecutive epochs"
    assert len(result.metrics["epoch_metrics"]) < experiment_config.epochs


def _build_samples() -> tuple[BinaryFashionMnistSample, ...]:
    return (
        BinaryFashionMnistSample(
            sample_id="fashion-0",
            label=0,
            activations=(
                InputActivation(index=0, value=1.0),
                InputActivation(index=1, value=1.0),
            ),
        ),
        BinaryFashionMnistSample(
            sample_id="fashion-1",
            label=0,
            activations=(
                InputActivation(index=2, value=1.0),
                InputActivation(index=3, value=1.0),
            ),
        ),
        BinaryFashionMnistSample(
            sample_id="fashion-2",
            label=1,
            activations=(
                InputActivation(index=780, value=1.0),
                InputActivation(index=781, value=1.0),
            ),
        ),
        BinaryFashionMnistSample(
            sample_id="fashion-3",
            label=1,
            activations=(
                InputActivation(index=782, value=1.0),
                InputActivation(index=783, value=1.0),
            ),
        ),
        BinaryFashionMnistSample(
            sample_id="fashion-4",
            label=0,
            activations=(InputActivation(index=4, value=1.0),),
        ),
        BinaryFashionMnistSample(
            sample_id="fashion-5",
            label=1,
            activations=(InputActivation(index=779, value=1.0),),
        ),
    )
