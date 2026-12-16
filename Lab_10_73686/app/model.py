"""ONNX Runtime wrapper. The session is created once, at service startup."""
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


class OnnxClassifier:
    load_count = 0  # how many times a model was loaded in this process (used by a test)

    def __init__(self, path, threads=None):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}. Run 'python scripts/train_and_export.py' first."
            )
        threads = int(threads or os.environ.get("ONNX_THREADS", "1"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.path = path
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        OnnxClassifier.load_count += 1
        # Warm-up call so that the first real request does not pay the cold-start cost (see Lab 9).
        self.predict(np.zeros((1, 1, 28, 28), dtype=np.float32))

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """batch: float32 (N, 1, 28, 28) -> probabilities (N, 10)."""
        return self.session.run(None, {self.input_name: batch})[0]
