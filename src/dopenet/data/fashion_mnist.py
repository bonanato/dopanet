import random
from collections.abc import Sequence
from dataclasses import dataclass

from dopenet.data.encoding import IMAGE_SIZE, encode_sparse_activations
from dopenet.domain.events import InputActivation

TRAIN_IMAGES_FILENAME = "train-images-idx3-ubyte"
TRAIN_LABELS_FILENAME = "train-labels-idx1-ubyte"
_IMAGE_MAGIC = 2051
_LABEL_MAGIC = 2049
_IMAGE_ROWS = 28
_IMAGE_COLS = 28


@dataclass(frozen=True, slots=True)
class BinaryFashionMnistSample:
    sample_id: str
    label: int
    activations: tuple[InputActivation, ...]


def count_samples_by_label(
    samples: Sequence[BinaryFashionMnistSample],
) -> dict[int, int]:
    counts: dict[int, int] = {}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    return {label: counts[label] for label in sorted(counts)}


def load_binary_fashion_mnist(
    image_bytes: bytes,
    label_bytes: bytes,
    negative_label: int,
    positive_label: int,
    threshold: float = 0.0,
) -> tuple[BinaryFashionMnistSample, ...]:
    if negative_label == positive_label:
        raise ValueError("negative_label and positive_label must differ")

    images = _parse_idx_images(image_bytes)
    labels = _parse_idx_labels(label_bytes)
    if len(images) != len(labels):
        raise ValueError("image and label counts must match")

    samples: list[BinaryFashionMnistSample] = []
    for sample_index, (pixels, label) in enumerate(zip(images, labels, strict=True)):
        if label == negative_label:
            binary_label = 0
        elif label == positive_label:
            binary_label = 1
        else:
            continue

        samples.append(
            BinaryFashionMnistSample(
                sample_id=f"fashion-{sample_index}",
                label=binary_label,
                activations=encode_sparse_activations(pixels, threshold=threshold),
            )
        )
    return tuple(samples)


def stratified_split_samples(
    samples: Sequence[BinaryFashionMnistSample],
    *,
    train_ratio: float,
    seed: int,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> tuple[tuple[BinaryFashionMnistSample, ...], tuple[BinaryFashionMnistSample, ...]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")

    grouped_samples = _group_samples_by_label(samples)
    if not grouped_samples:
        return (), ()

    ordered_labels = tuple(sorted(grouped_samples))
    for label in ordered_labels:
        label_samples = grouped_samples[label]
        if len(label_samples) < 2:
            raise ValueError(
                f"class {label} does not have enough samples for a stratified split; "
                f"need at least 2, got {len(label_samples)}"
            )

    train_groups: dict[int, tuple[BinaryFashionMnistSample, ...]] = {}
    eval_groups: dict[int, tuple[BinaryFashionMnistSample, ...]] = {}
    for label_offset, label in enumerate(ordered_labels):
        shuffled_samples = list(grouped_samples[label])
        random.Random(seed + label_offset).shuffle(shuffled_samples)
        train_count = int(len(shuffled_samples) * train_ratio)
        train_count = min(max(train_count, 1), len(shuffled_samples) - 1)
        train_groups[label] = tuple(shuffled_samples[:train_count])
        eval_groups[label] = tuple(shuffled_samples[train_count:])

    capped_train_groups = _cap_grouped_samples(
        train_groups,
        max_samples=max_train_samples,
        split_name="train",
    )
    capped_eval_groups = _cap_grouped_samples(
        eval_groups,
        max_samples=max_eval_samples,
        split_name="eval",
    )

    _ensure_all_labels_present(capped_train_groups, split_name="train")
    _ensure_all_labels_present(capped_eval_groups, split_name="eval")
    return (
        _interleave_grouped_samples(capped_train_groups),
        _interleave_grouped_samples(capped_eval_groups),
    )


def _group_samples_by_label(
    samples: Sequence[BinaryFashionMnistSample],
) -> dict[int, tuple[BinaryFashionMnistSample, ...]]:
    grouped: dict[int, list[BinaryFashionMnistSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.label, []).append(sample)
    return {label: tuple(grouped[label]) for label in sorted(grouped)}


def _cap_grouped_samples(
    grouped_samples: dict[int, tuple[BinaryFashionMnistSample, ...]],
    *,
    max_samples: int | None,
    split_name: str,
) -> dict[int, tuple[BinaryFashionMnistSample, ...]]:
    if max_samples is None:
        return grouped_samples
    if max_samples <= 0:
        raise ValueError(f"{split_name} sample cap must be greater than 0")

    total_samples = sum(len(label_samples) for label_samples in grouped_samples.values())
    if total_samples <= max_samples:
        return grouped_samples

    ordered_labels = tuple(sorted(grouped_samples))
    if max_samples < len(ordered_labels):
        raise ValueError(
            f"{split_name} sample cap {max_samples} is too small to preserve "
            f"all {len(ordered_labels)} classes"
        )

    capped_samples: dict[int, list[BinaryFashionMnistSample]] = {
        label: []
        for label in ordered_labels
    }
    label_positions = {label: 0 for label in ordered_labels}
    selected_count = 0

    while selected_count < max_samples:
        progress_made = False
        for label in ordered_labels:
            label_samples = grouped_samples[label]
            position = label_positions[label]
            if position >= len(label_samples):
                continue

            capped_samples[label].append(label_samples[position])
            label_positions[label] = position + 1
            selected_count += 1
            progress_made = True
            if selected_count >= max_samples:
                break

        if not progress_made:
            break

    return {
        label: tuple(capped_samples[label])
        for label in ordered_labels
    }


def _ensure_all_labels_present(
    grouped_samples: dict[int, tuple[BinaryFashionMnistSample, ...]],
    *,
    split_name: str,
) -> None:
    missing_labels = [
        label
        for label, label_samples in grouped_samples.items()
        if not label_samples
    ]
    if missing_labels:
        raise ValueError(
            f"{split_name} split does not contain all classes; "
            f"increase the dataset size or the {split_name} sample cap"
        )


def _interleave_grouped_samples(
    grouped_samples: dict[int, tuple[BinaryFashionMnistSample, ...]],
) -> tuple[BinaryFashionMnistSample, ...]:
    ordered_labels = tuple(sorted(grouped_samples))
    label_positions = {label: 0 for label in ordered_labels}
    interleaved_samples: list[BinaryFashionMnistSample] = []

    while True:
        progress_made = False
        for label in ordered_labels:
            label_samples = grouped_samples[label]
            position = label_positions[label]
            if position >= len(label_samples):
                continue

            interleaved_samples.append(label_samples[position])
            label_positions[label] = position + 1
            progress_made = True

        if not progress_made:
            return tuple(interleaved_samples)


def _parse_idx_images(data: bytes) -> tuple[tuple[int, ...], ...]:
    if len(data) < 16:
        raise ValueError("image data is too short")

    magic = int.from_bytes(data[0:4], "big")
    count = int.from_bytes(data[4:8], "big")
    rows = int.from_bytes(data[8:12], "big")
    cols = int.from_bytes(data[12:16], "big")
    if magic != _IMAGE_MAGIC:
        raise ValueError("invalid image file magic number")
    if rows != _IMAGE_ROWS or cols != _IMAGE_COLS:
        raise ValueError("expected 28x28 Fashion-MNIST images")

    expected_size = 16 + (count * rows * cols)
    if len(data) != expected_size:
        raise ValueError("image data size does not match header")

    images: list[tuple[int, ...]] = []
    offset = 16
    for _ in range(count):
        image = tuple(data[offset : offset + IMAGE_SIZE])
        images.append(image)
        offset += IMAGE_SIZE
    return tuple(images)


def _parse_idx_labels(data: bytes) -> tuple[int, ...]:
    if len(data) < 8:
        raise ValueError("label data is too short")

    magic = int.from_bytes(data[0:4], "big")
    count = int.from_bytes(data[4:8], "big")
    if magic != _LABEL_MAGIC:
        raise ValueError("invalid label file magic number")
    if len(data) != 8 + count:
        raise ValueError("label data size does not match header")

    return tuple(data[8:])
