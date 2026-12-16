"""Input validation and preprocessing for the Fashion-MNIST service.

Input schema : 28x28 grayscale image, float32, pixel values normalised to [0, 1].
Output schema: 10 class probabilities (softmax).
"""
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
    """Raised when a request image does not follow the input schema."""


def validate_image(image) -> np.ndarray:
    """Return a float32 array of shape (28, 28) or raise InputValidationError."""
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputValidationError("image must be a 28x28 array of numbers")
    if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise InputValidationError(
            f"image must have shape ({IMAGE_SIZE}, {IMAGE_SIZE}), got {tuple(arr.shape)}"
        )
    if not np.isfinite(arr).all():
        raise InputValidationError("image contains NaN or infinite values (values must be finite)")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < MIN_VALUE or hi > MAX_VALUE:
        raise InputValidationError(
            f"pixel values must be in range [{MIN_VALUE}, {MAX_VALUE}], got [{lo:.3f}, {hi:.3f}]"
        )
    return arr


def to_batch(arr: np.ndarray) -> np.ndarray:
    """(28, 28) -> (1, 1, 28, 28) float32, the layout the model expects."""
    return np.ascontiguousarray(arr, dtype=np.float32).reshape(1, 1, IMAGE_SIZE, IMAGE_SIZE)


def input_hash(arr: np.ndarray) -> str:
    """Short, deterministic fingerprint of an input (raw pixels are not logged)."""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]
