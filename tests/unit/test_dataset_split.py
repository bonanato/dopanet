from __future__ import annotations

from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.data.fashion_mnist import count_samples_by_label
from dopenet.data.fashion_mnist import stratified_split_samples
from dopenet.domain.events import InputActivation


def test_stratified_split_keeps_both_classes_in_train_and_eval() -> None:
    samples = _build_samples_per_class(sample_count=4)

    training_samples, evaluation_samples = stratified_split_samples(
        samples,
        train_ratio=0.5,
        seed=7,
    )

    assert count_samples_by_label(training_samples) == {0: 2, 1: 2}
    assert count_samples_by_label(evaluation_samples) == {0: 2, 1: 2}


def test_stratified_split_is_deterministic_for_the_same_seed() -> None:
    samples = _build_samples_per_class(sample_count=5)

    first_training_samples, first_evaluation_samples = stratified_split_samples(
        samples,
        train_ratio=0.6,
        seed=11,
    )
    second_training_samples, second_evaluation_samples = stratified_split_samples(
        samples,
        train_ratio=0.6,
        seed=11,
    )

    assert [sample.sample_id for sample in first_training_samples] == [
        sample.sample_id for sample in second_training_samples
    ]
    assert [sample.sample_id for sample in first_evaluation_samples] == [
        sample.sample_id for sample in second_evaluation_samples
    ]


def test_stratified_split_caps_preserve_class_balance() -> None:
    samples = _build_samples_per_class(sample_count=6)

    training_samples, evaluation_samples = stratified_split_samples(
        samples,
        train_ratio=0.5,
        seed=3,
        max_train_samples=4,
        max_eval_samples=2,
    )

    assert count_samples_by_label(training_samples) == {0: 2, 1: 2}
    assert count_samples_by_label(evaluation_samples) == {0: 1, 1: 1}


def _build_samples_per_class(sample_count: int) -> tuple[BinaryFashionMnistSample, ...]:
    samples: list[BinaryFashionMnistSample] = []
    for label in (0, 1):
        for sample_index in range(sample_count):
            samples.append(
                BinaryFashionMnistSample(
                    sample_id=f"sample-{label}-{sample_index}",
                    label=label,
                    activations=(
                        InputActivation(index=(label * 100) + sample_index, value=1.0),
                    ),
                )
            )
    return tuple(samples)
