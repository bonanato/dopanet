import pytest

from dopenet.data.encoding import encode_sparse_activations
from dopenet.data.fashion_mnist import load_binary_fashion_mnist


def test_encode_sparse_activations_keeps_only_values_above_threshold() -> None:
    pixels = [0] * (28 * 28)
    pixels[0] = 255
    pixels[10] = 128
    pixels[20] = 25

    activations = encode_sparse_activations(pixels, threshold=0.1)

    assert activations[0].index == 0
    assert activations[0].value == 1.0
    assert activations[1].index == 10
    assert activations[1].value == 128 / 255.0
    assert len(activations) == 2


def test_load_binary_fashion_mnist_filters_and_relabels_samples() -> None:
    image_bytes = _build_image_bytes(
        [
            _pixels({0: 255, 10: 64}),
            _pixels({1: 255}),
            _pixels({2: 128}),
        ]
    )
    label_bytes = _build_label_bytes([7, 3, 9])

    samples = load_binary_fashion_mnist(
        image_bytes=image_bytes,
        label_bytes=label_bytes,
        negative_label=7,
        positive_label=9,
        threshold=0.2,
    )

    assert [sample.sample_id for sample in samples] == ["fashion-0", "fashion-2"]
    assert [sample.label for sample in samples] == [0, 1]
    assert [(activation.index, activation.value) for activation in samples[0].activations] == [
        (0, 1.0),
        (10, 64 / 255.0),
    ]
    assert [(activation.index, activation.value) for activation in samples[1].activations] == [
        (2, 128 / 255.0),
    ]


def test_load_binary_fashion_mnist_rejects_mismatched_counts() -> None:
    image_bytes = _build_image_bytes([_pixels({0: 255})])
    label_bytes = _build_label_bytes([1, 2])

    with pytest.raises(ValueError, match="counts must match"):
        load_binary_fashion_mnist(
            image_bytes=image_bytes,
            label_bytes=label_bytes,
            negative_label=1,
            positive_label=2,
        )


def _build_image_bytes(images: list[list[int]]) -> bytes:
    header = (
        (2051).to_bytes(4, "big")
        + len(images).to_bytes(4, "big")
        + (28).to_bytes(4, "big")
        + (28).to_bytes(4, "big")
    )
    body = bytes(pixel for image in images for pixel in image)
    return header + body


def _build_label_bytes(labels: list[int]) -> bytes:
    return (2049).to_bytes(4, "big") + len(labels).to_bytes(4, "big") + bytes(labels)


def _pixels(values_by_index: dict[int, int]) -> list[int]:
    pixels = [0] * (28 * 28)
    for index, value in values_by_index.items():
        pixels[index] = value
    return pixels
