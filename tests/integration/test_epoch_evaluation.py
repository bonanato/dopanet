from __future__ import annotations

from pytest import MonkeyPatch

from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary


def test_in_memory_experiment_reports_per_epoch_evaluation_metrics(
    monkeypatch: MonkeyPatch,
    capsys,
) -> None:
    samples = (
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
    experiment_config = train_binary.ExperimentConfig(
        transport="in-memory",
        max_iterations=4,
        epochs=2,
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
    train_binary._print_experiment_result(result)

    assert len(result.metrics["epoch_metrics"]) == 2
    assert result.metrics["best_epoch_index"] in {0, 1}
    assert isinstance(result.metrics["best_evaluation_accuracy"], float)
    for epoch_metric in result.metrics["epoch_metrics"]:
        assert "training_accuracy" in epoch_metric
        assert "evaluation_accuracy" in epoch_metric
        assert "evaluation_per_class_accuracy" in epoch_metric

    output = capsys.readouterr().out
    assert "best_epoch_index=" in output
    assert "best_evaluation_accuracy=" in output
    assert "epoch_metrics=" in output
