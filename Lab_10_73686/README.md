# Lab 10: Deployment and MLOps

**Student ID:** 73686
**Model:** (e.g., CNN from Lab 8)
**Dataset:** (MNIST / Fashion-MNIST)

## 1. Model Artifact and Schemas

- Artifact: `model/model.pt` (replace with your file name)
- Input schema: 28×28 grayscale image, `float32`, normalized to [0, 1]
- Output schema: 10 class probabilities (sum ≈ 1)
- Lab 8 test accuracy: **0.XXXX**
- Regression threshold: 0.XXXX − 0.02 = **0.XXXX**

## 2. Project Structure

```
Lab_10_73686/
├── app/              
├── model/            
├── tests/            
├── logs/             
├── locustfile.py
├── requirements.txt
└── README.md
.github/workflows/ci.yml
```

## 3. Running the Service

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

- `GET /health` returns service status.
- `POST /predict` takes a 28×28 image and returns the prediction, confidence, and probabilities.
- Invalid input (wrong shape or values outside [0, 1]) returns a clear `400` error.

Example request/response: (paste here)

## 4. Tests

Run with `pytest -v`.

- Preprocessing unit tests
- API tests using `TestClient`
- Regression test: accuracy on a fixed set of 1000 test images must be ≥ threshold

Test output: (paste or screenshot)

## 5. Load Testing (Locust)

| Concurrency | p50 (ms) | p95 (ms) | p99
