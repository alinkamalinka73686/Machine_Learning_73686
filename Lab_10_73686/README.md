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

## Load Testing (Locust)

| Users | Requests | Failures | Req/s | Client p50 (ms) | Client p95 (ms) | Client p99 (ms) | Server p50 (ms) | Server p95 (ms) | Server p99 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6037 | 0 | 206.4 | 4 | 7 | 8 | 0.663 | 1.24 | 1.627 |
| 10 | 13235 | 0 | 449.1 | 21 | 26 | 54 | 0.918 | 1.813 | 2.559 |
| 50 | 13815 | 0 | 468.0 | 100 | 130 | 140 | 1.315 | 3.69 | 4.929 |
| 100 | 13278 | 0 | 449.3 | 220 | 260 | 280 | 1.084 | 3.261 | 5.176 |

Client = measured by Locust (full HTTP round trip). Server = measured inside `/predict` (validation + ONNX inference).

**Comparison with Lab 9 (offline, PyTorch, batch size 1: p50/p95/p99 = 0.33 / 0.72 / 0.77 ms):**
- At 1 user the server-side latency (0.66 / 1.24 / 1.63 ms) is about 2x the offline number, because it also includes input validation, hashing and request logging. The client-side latency (4 / 7 / 8 ms) is another 3-4 ms higher due to HTTP and JSON parsing of a 28×28 payload.
- Throughput saturates at roughly 450-470 req/s already at 10 users (single uvicorn worker, one ONNX thread). Beyond that, extra users only wait in the queue: client latency grows almost linearly (21 → 100 → 220 ms at p50), while the server-side time stays at 1-5 ms. So the online slowdown comes from queueing, not from slower inference.
- Locust ran on the same machine as the service, so both compete for CPU; real numbers on separate machines would be somewhat better.

See `docs/RETRAINING_POLICY.md` for the retraining trigger policy.

## Drift Alert Demonstration
`python scripts/simulate_drift.py` sends 500 normal and 500 brightness-shifted (+0.25) images through the API.
Normal traffic gives `OK`; shifted traffic gives `ALERT` (PSI > 0.2 and KS p < 0.01).
See `logs/alerts.jsonl` and `logs/requests.jsonl`.

## Hidden Technical Debt
1. **Narrow drift monitoring.** Drift is detected only from the mean pixel intensity of each image. Changes that keep the mean the same (rotated or flipped images, a different class mix with similar brightness) can go unnoticed while accuracy drops. The daily check and retraining trigger are also not scheduled automatically. Fix: also monitor the predicted-class distribution and confidence, and run the check as a scheduled job.
2. **Duplicated preprocessing (training/serving skew).** Scaling by `/255` is repeated in the training script, tests, drift simulation and load test, while the service only checks that values are in [0, 1]. An input with a wrong scale or inverted colours can pass validation and give wrong predictions without any error. Fix: keep one shared preprocessing function and version it together with the model.
