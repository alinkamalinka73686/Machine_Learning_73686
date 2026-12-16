import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import OnnxClassifier


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs the startup (model loading)
        yield c


def good_image(value=0.5):
    return np.full((28, 28), value).tolist()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_ten_probabilities(client):
    r = client.post("/predict", json={"image": good_image()})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert body["predicted_class"] == int(np.argmax(body["probabilities"]))
    assert body["confidence"] == pytest.approx(max(body["probabilities"]))
    assert body["latency_ms"] > 0


def test_model_is_loaded_once(client):
    model_before = client.app.state.model
    loads_before = OnnxClassifier.load_count
    for _ in range(3):
        assert client.post("/predict", json={"image": good_image()}).status_code == 200
    assert client.app.state.model is model_before
    assert OnnxClassifier.load_count == loads_before


def test_wrong_shape_gives_400(client):
    r = client.post("/predict", json={"image": np.zeros((27, 28)).tolist()})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_flat_input_gives_400(client):
    r = client.post("/predict", json={"image": np.zeros(784).tolist()})
    assert r.status_code == 400


def test_out_of_range_gives_400(client):
    r = client.post("/predict", json={"image": good_image(1.5)})
    assert r.status_code == 400
    assert "range" in r.json()["detail"]


def test_negative_value_gives_400(client):
    r = client.post("/predict", json={"image": good_image(-0.2)})
    assert r.status_code == 400


def test_non_numeric_gives_400(client):
    image = good_image()
    image[0][0] = "abc"
    r = client.post("/predict", json={"image": image})
    assert r.status_code == 400


def test_nan_gives_400(client):
    image = np.full((28, 28), 0.5)
    image[0, 0] = np.nan
    body = json.dumps({"image": image.tolist()})  # produces NaN, which Python's JSON parser accepts
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_missing_field_gives_400(client):
    r = client.post("/predict", json={})
    assert r.status_code == 400
    assert "detail" in r.json()


def test_invalid_json_gives_400(client):
    r = client.post("/predict", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_request_is_logged(client, request_log):
    client.post("/predict", json={"image": good_image()})
    lines = request_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in record


def test_rejected_request_is_not_logged(client, request_log):
    client.post("/predict", json={"image": good_image(2.0)})
    assert not request_log.exists()
