from __future__ import annotations

from dopenet.app.trainer import train
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary


def test_epoch_training_returns_epoch_metrics_and_is_deterministic() -> None:
    first_brainstem, _ = train_binary._build_runtime()
    second_brainstem, _ = train_binary._build_runtime()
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
            label=1,
            activations=(
                InputActivation(index=782, value=1.0),
                InputActivation(index=783, value=1.0),
            ),
        ),
        BinaryFashionMnistSample(
            sample_id="fashion-2",
            label=0,
            activations=(
                InputActivation(index=2, value=1.0),
                InputActivation(index=3, value=1.0),
            ),
        ),
        BinaryFashionMnistSample(
            sample_id="fashion-3",
            label=1,
            activations=(
                InputActivation(index=780, value=1.0),
                InputActivation(index=781, value=1.0),
            ),
        ),
    )

    first_metrics = train(
        brainstem=first_brainstem,
        samples=samples,
        max_iterations=4,
        epochs=2,
        seed=5,
    )
    second_metrics = train(
        brainstem=second_brainstem,
        samples=samples,
        max_iterations=4,
        epochs=2,
        seed=5,
    )

    assert len(first_metrics["epoch_metrics"]) == 2
    assert len(second_metrics["epoch_metrics"]) == 2
    assert first_metrics["predictions"] == second_metrics["predictions"]
    assert first_metrics["epoch_metrics"] == second_metrics["epoch_metrics"]

    for epoch_metric in first_metrics["epoch_metrics"]:
        assert set(epoch_metric) == {
            "epoch_index",
            "total_samples",
            "correct_predictions",
            "training_accuracy",
            "total_spikes",
            "total_reward_events",
        }
