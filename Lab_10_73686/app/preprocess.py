
import hashlib

import numpy as np

IMAGE_SIZE = 28
MIN_VALUE = 0.0
MAX_VALUE = 1.0

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


class InputValidationError(ValueError):
    pass


def validate_image(image) -> np.ndarray:
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputValidationError("image must be a 28x28 array of numbers")

    if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise InputValidationError(
            f"image must have shape ({IMAGE_SIZE}, {IMAGE_SIZE}), got {tuple(arr.shape)}"
        )

    if not np.isfinite(arr).all():
        raise InputValidationError(
            "image contains NaN or infinite values (values must be finite)"
        )

    lo, hi = float(arr.min()), float(arr.max())

    if lo < MIN_VALUE or hi > MAX_VALUE:
        raise InputValidationError(
            f"pixel values must be in range [{MIN_VALUE}, {MAX_VALUE}], got [{lo:.3f}, {hi:.3f}]"
        )

    return arr


def to_batch(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        arr, dtype=np.float32
    ).reshape(1, 1, IMAGE_SIZE, IMAGE_SIZE)


def input_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    ).hexdigest()[:16]
