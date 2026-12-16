"""Locust load test for POST /predict. Every virtual user sends requests back to back (no think time)."""
import json
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "test_1000.npz"
_images = np.load(DATA)["images"].astype(np.float32) / 255.0
# Build the JSON bodies once, so the load generator spends little CPU on serialisation.
PAYLOADS = [json.dumps({"image": img.round(4).tolist()}) for img in _images[:200]]


class PredictUser(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.i = 0

    @task
    def predict(self):
        body = PAYLOADS[self.i % len(PAYLOADS)]
        self.i += 1
        self.client.post("/predict", data=body, headers={"Content-Type": "application/json"}, name="/predict")
