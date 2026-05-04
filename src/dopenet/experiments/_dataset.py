import random
from collections.abc import Callable

from dopenet.data import fashion_mnist as fashion_mnist_data
from dopenet.data.encoding import encode_sparse_activations
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.data.fashion_mnist import count_samples_by_label
from dopenet.data.fashion_mnist import stratified_split_samples

from dopenet.experiments._types import DatasetSummary
from dopenet.experiments._types import ExperimentConfig


def build_dataset_split(
    experiment_config: ExperimentConfig,
    *,
    build_samples: Callable[..., tuple[BinaryFashionMnistSample, ...]],
) -> tuple[
    tuple[BinaryFashionMnistSample, ...],
    tuple[BinaryFashionMnistSample, ...],
    DatasetSummary,
]:
    samples = build_samples(data_dir=experiment_config.data_dir)
    training_samples, evaluation_samples = split_samples(
        samples,
        experiment_config=experiment_config,
    )
    dataset_summary = build_dataset_summary(
        training_samples=training_samples,
        evaluation_samples=evaluation_samples,
    )
    return training_samples, evaluation_samples, dataset_summary


def load_selected_fashion_mnist(
    *,
    image_bytes: bytes,
    label_bytes: bytes,
    class_ids: tuple[int, ...],
    threshold: float,
) -> tuple[BinaryFashionMnistSample, ...]:
    selected_class_ids = set(class_ids)
    images = fashion_mnist_data._parse_idx_images(image_bytes)
    labels = fashion_mnist_data._parse_idx_labels(label_bytes)
    samples: list[BinaryFashionMnistSample] = []

    for sample_index, (pixels, label) in enumerate(zip(images, labels, strict=True)):
        if label not in selected_class_ids:
            continue
        samples.append(
            BinaryFashionMnistSample(
                sample_id=f"fashion-{sample_index}",
                label=label,
                activations=encode_sparse_activations(pixels, threshold=threshold),
            )
        )

    if not samples:
        raise ValueError("No Fashion-MNIST samples matched the requested class ids")
    return tuple(samples)


def split_samples(
    samples: tuple[BinaryFashionMnistSample, ...],
    *,
    experiment_config: ExperimentConfig,
) -> tuple[tuple[BinaryFashionMnistSample, ...], tuple[BinaryFashionMnistSample, ...]]:
    try:
        return stratified_split_samples(
            samples,
            train_ratio=experiment_config.train_ratio,
            seed=experiment_config.seed,
            max_train_samples=experiment_config.max_train_samples,
            max_eval_samples=experiment_config.max_eval_samples,
        )
    except ValueError:
        if not should_use_tiny_synthetic_split(samples):
            raise
        return split_tiny_synthetic_samples(samples, seed=experiment_config.seed)


def build_dataset_summary(
    *,
    training_samples: tuple[BinaryFashionMnistSample, ...],
    evaluation_samples: tuple[BinaryFashionMnistSample, ...],
) -> DatasetSummary:
    return DatasetSummary(
        train_samples=len(training_samples),
        eval_samples=len(evaluation_samples),
        train_class_counts=count_samples_by_label(training_samples),
        eval_class_counts=count_samples_by_label(evaluation_samples),
    )


def should_use_tiny_synthetic_split(
    samples: tuple[BinaryFashionMnistSample, ...],
) -> bool:
    class_counts = count_samples_by_label(samples)
    return bool(class_counts) and len(samples) <= max(4, 2 * len(class_counts))


def split_tiny_synthetic_samples(
    samples: tuple[BinaryFashionMnistSample, ...],
    *,
    seed: int,
) -> tuple[tuple[BinaryFashionMnistSample, ...], tuple[BinaryFashionMnistSample, ...]]:
    ordered_samples = list(samples)
    random.Random(seed).shuffle(ordered_samples)
    if len(ordered_samples) <= 1:
        return tuple(ordered_samples), ()
    midpoint = max(1, len(ordered_samples) // 2)
    midpoint = min(midpoint, len(ordered_samples) - 1)
    return tuple(ordered_samples[:midpoint]), tuple(ordered_samples[midpoint:])


def resolve_runtime_class_ids(
    samples: tuple[BinaryFashionMnistSample, ...],
    experiment_config: ExperimentConfig,
) -> tuple[int | str, ...]:
    if experiment_config.class_ids is not None:
        return tuple(experiment_config.class_ids)
    return resolve_class_ids(samples)


def resolve_class_ids(
    samples: tuple[BinaryFashionMnistSample, ...],
) -> tuple[int | str, ...]:
    ordered_labels = sorted({sample.label for sample in samples}, key=str)
    return tuple(ordered_labels) if ordered_labels else (0, 1)
