# Lab 10: Deployment and MLOps

FastAPI service for the Fashion-MNIST CNN (ONNX Runtime backend), with tests, CI, load test and monitoring.

## Contract
- Input: `POST /predict` with JSON `{"image": [[...28 numbers...] x 28]}`, float32 values normalised to [0, 1].
- Output: `{"probabilities": [10 floats], "predicted_class": int, "predicted_label": str, "confidence": float, "latency_ms": float}`.
- Malformed input (wrong shape, values outside [0, 1], NaN, non-numeric, bad JSON) returns **400** with a `detail` message.
- `GET /health` returns the service status.

## Run
```
pip install -r requirements-dev.txt
python scripts/train_and_export.py          # once: trains, exports models/fashion_cnn.onnx, test data, reference
python -m pytest -v                         # unit, API and regression tests
python -m uvicorn app.main:app --port 8000  # start the service
```

## Monitoring
```
python scripts/simulate_drift.py            # normal traffic, then shifted traffic -> logs/alerts.jsonl
python scripts/check_drift.py               # drift check on the last 500 logged requests
```

## Load test (service must be running, logging to logs/loadtest_requests.jsonl)
```
python loadtest/run_loadtest.py
```

See `docs/RETRAINING_POLICY.md` for the retraining trigger policy.
