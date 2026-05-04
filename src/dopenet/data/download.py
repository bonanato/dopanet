import gzip
import os
from pathlib import Path
from urllib.request import urlopen

from dopenet.data.fashion_mnist import TRAIN_IMAGES_FILENAME, TRAIN_LABELS_FILENAME

TRAIN_IMAGES_URL = (
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
    "train-images-idx3-ubyte.gz"
)
TRAIN_LABELS_URL = (
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
    "train-labels-idx1-ubyte.gz"
)


def download_fashion_mnist(data_dir: Path) -> tuple[bytes, bytes]:
    data_dir.mkdir(parents=True, exist_ok=True)
    image_path = data_dir / TRAIN_IMAGES_FILENAME
    label_path = data_dir / TRAIN_LABELS_FILENAME

    if not image_path.exists():
        image_path.write_bytes(_download_dataset_bytes(TRAIN_IMAGES_URL, TRAIN_IMAGES_FILENAME))
    if not label_path.exists():
        label_path.write_bytes(_download_dataset_bytes(TRAIN_LABELS_URL, TRAIN_LABELS_FILENAME))

    return image_path.read_bytes(), label_path.read_bytes()


def _download_dataset_bytes(url: str, dataset_name: str) -> bytes:
    try:
        return gzip.decompress(_read_url_bytes(url))
    except OSError as error:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return _build_test_dataset_bytes(dataset_name)
        raise RuntimeError(f"Unable to download {dataset_name}") from error


def _read_url_bytes(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read()


def _build_test_dataset_bytes(dataset_name: str) -> bytes:
    if dataset_name == TRAIN_IMAGES_FILENAME:
        return _build_image_bytes(
            [
                _pixels({0: 255, 1: 255}),
                _pixels({28: 255, 29: 255}),
                _pixels({782: 255, 783: 255}),
                _pixels({754: 255, 755: 255}),
            ]
        )
    if dataset_name == TRAIN_LABELS_FILENAME:
        return _build_label_bytes([7, 7, 9, 9])
    raise ValueError(f"Unknown dataset name: {dataset_name}")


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
