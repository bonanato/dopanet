from __future__ import annotations

from dopenet.app.trainer import evaluate, train
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary


def test_evaluate_returns_accuracy_structure_after_training() -> None:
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
    )

    training_brainstem, _ = train_binary._build_runtime()
    training_metrics = train(
        brainstem=training_brainstem,
        samples=samples[:1],
        max_iterations=1,
    )

    evaluation_metrics = evaluate(
        brainstem=training_brainstem,
        samples=samples[1:],
    )

    assert training_metrics["total_samples"] == 1
    assert training_metrics["total_spikes"] >= 0
    assert training_metrics["total_reward_events"] >= 0
    assert isinstance(evaluation_metrics["accuracy"], float)
    assert evaluation_metrics["per_class_counts"] == {
        0: {"total": 0, "correct": 0},
        1: {"total": 1, "correct": 0},
    }
    assert evaluation_metrics["per_class_accuracy"] == {
        0: None,
        1: 0.0,
    }
    assert evaluation_metrics["confusion_matrix"] == {
        0: {0: 0, 1: 0, None: 0},
        1: {0: 1, 1: 0, None: 0},
    }
    assert len(evaluation_metrics["predictions"]) == 1
    assert evaluation_metrics["predictions"][0][0] == "eval-0"
    assert evaluation_metrics["predictions"][0][2] == 1


def test_experiment_main_prints_evaluation_metrics(capsys) -> None:
    training_brainstem, _ = train_binary._build_runtime()
    del training_brainstem

    original_build_samples = train_binary._build_samples

    def fake_build_samples(*, data_dir=None):
        del data_dir
        return (
            BinaryFashionMnistSample(
                sample_id="fashion-0",
                label=0,
                activations=(InputActivation(index=0, value=1.0),),
            ),
            BinaryFashionMnistSample(
                sample_id="fashion-1",
                label=1,
                activations=(InputActivation(index=783, value=1.0),),
            ),
        )

    train_binary._build_samples = fake_build_samples
    try:
        train_binary.main(max_iterations=1)
    finally:
        train_binary._build_samples = original_build_samples

    output = capsys.readouterr().out

    assert "correct_predictions" in output
    assert "evaluation_accuracy" in output
    assert "evaluation_per_class_accuracy" in output
    assert "evaluation_confusion_matrix" in output
