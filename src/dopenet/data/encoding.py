from dopenet.domain.events import InputActivation

IMAGE_SIZE = 28 * 28


def encode_sparse_activations(
    pixels: tuple[int, ...] | list[int],
    threshold: float = 0.0,
) -> tuple[InputActivation, ...]:
    if len(pixels) != IMAGE_SIZE:
        raise ValueError(f"Expected {IMAGE_SIZE} pixels, got {len(pixels)}")
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    activations: list[InputActivation] = []
    for index, pixel in enumerate(pixels):
        if pixel < 0 or pixel > 255:
            raise ValueError("pixels must be in the range 0..255")

        value = pixel / 255.0
        if value <= threshold:
            continue
        activations.append(InputActivation(index=index, value=value))
    return tuple(activations)
