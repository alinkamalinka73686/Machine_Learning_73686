"""Regression test: accuracy of the deployed artifact on 1000 fixed test images."""
from pathlib import Path

import numpy as np

from app.main import MODEL_PATH
from app.model import OnnxClassifier

LAB8_ACCURACY = 0.9189            # accuracy of the Lab 8 baseline model (Fashion-MNIST CNN)
THRESHOLD = LAB8_ACCURACY - 0.02  # 0.8989
DATA = Path(__file__).parent / "data" / "test_1000.npz"


def test_accuracy_on_fixed_1000_images():
    data = np.load(DATA)
    images = data["images"].astype(np.float32) / 255.0
    labels = data["labels"]
    assert images.shape == (1000, 28, 28)

    model = OnnxClassifier(MODEL_PATH)
    probs = model.predict(images[:, None, :, :])
    accuracy = float((probs.argmax(axis=1) == labels).mean())

    assert accuracy >= THRESHOLD, f"accuracy {accuracy:.4f} is below the threshold {THRESHOLD:.4f}"
