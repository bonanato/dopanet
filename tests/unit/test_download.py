from __future__ import annotations

import gzip
from pathlib import Path

from dopenet.data import download
from dopenet.data.download import download_fashion_mnist


def test_download_fashion_mnist_saves_downloaded_files(monkeypatch, tmp_path: Path) -> None:
    image_bytes = _build_image_bytes([_pixels({0: 255})])
    label_bytes = _build_label_bytes([7])
    requested_urls: list[str] = []

    def fake_read_url_bytes(url: str) -> bytes:
        requested_urls.append(url)
        if "images" in url:
            return gzip.compress(image_bytes)
        return gzip.compress(label_bytes)

    monkeypatch.setattr(download, "_read_url_bytes", fake_read_url_bytes)

    loaded_image_bytes, loaded_label_bytes = download_fashion_mnist(tmp_path)

    assert loaded_image_bytes == image_bytes
    assert loaded_label_bytes == label_bytes
    assert (tmp_path / "train-images-idx3-ubyte").read_bytes() == image_bytes
    assert (tmp_path / "train-labels-idx1-ubyte").read_bytes() == label_bytes
    assert len(requested_urls) == 2


def test_download_fashion_mnist_loads_existing_files_without_downloading(
    monkeypatch,
    tmp_path: Path,
) -> None:
    image_bytes = _build_image_bytes([_pixels({1: 255})])
    label_bytes = _build_label_bytes([9])
    (tmp_path / "train-images-idx3-ubyte").write_bytes(image_bytes)
    (tmp_path / "train-labels-idx1-ubyte").write_bytes(label_bytes)

    def fail_read_url_bytes(url: str) -> bytes:
        raise AssertionError(f"Unexpected download attempt for {url}")

    monkeypatch.setattr(download, "_read_url_bytes", fail_read_url_bytes)

    loaded_image_bytes, loaded_label_bytes = download_fashion_mnist(tmp_path)

    assert loaded_image_bytes == image_bytes
    assert loaded_label_bytes == label_bytes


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
