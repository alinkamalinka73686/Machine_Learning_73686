import numpy as np
import pytest

from app.preprocess import InputValidationError, input_hash, to_batch, validate_image


def good_image(value=0.5):
    return np.full((28, 28), value).tolist()


def test_valid_image_becomes_float32_28x28():
    arr = validate_image(good_image())
    assert arr.shape == (28, 28)
    assert arr.dtype == np.float32


def test_range_limits_are_accepted():
    validate_image(good_image(0.0))
    validate_image(good_image(1.0))


@pytest.mark.parametrize("bad", [
    np.zeros((27, 28)).tolist(),
    np.zeros((28, 28, 1)).tolist(),
    np.zeros(784).tolist(),
    [],
])
def test_wrong_shape_is_rejected(bad):
    with pytest.raises(InputValidationError, match="shape|array"):
        validate_image(bad)


def test_value_above_one_is_rejected():
    with pytest.raises(InputValidationError, match="range"):
        validate_image(good_image(1.5))


def test_negative_value_is_rejected():
    with pytest.raises(InputValidationError, match="range"):
        validate_image(good_image(-0.1))


def test_nan_is_rejected():
    image = np.full((28, 28), 0.5)
    image[3, 3] = np.nan
    with pytest.raises(InputValidationError, match="finite"):
        validate_image(image.tolist())


def test_non_numeric_is_rejected():
    image = good_image()
    image[0][0] = "abc"
    with pytest.raises(InputValidationError):
        validate_image(image)


def test_to_batch_layout_and_dtype():
    batch = to_batch(validate_image(good_image()))
    assert batch.shape == (1, 1, 28, 28)
    assert batch.dtype == np.float32


def test_input_hash_is_deterministic_and_input_specific():
    a = validate_image(good_image(0.2))
    b = validate_image(good_image(0.3))
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(b)
