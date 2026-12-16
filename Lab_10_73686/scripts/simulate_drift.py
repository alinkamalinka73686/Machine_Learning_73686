"""Drift demonstration: normal traffic, then brightness-shifted traffic, through the real API.

Usage (from Lab_10_73686):  python scripts/simulate_drift.py
Result: logs/requests.jsonl (all requests) and logs/alerts.jsonl (drift checks, ALERT/OK).
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LOGS = ROOT / "logs"
os.environ["REQUEST_LOG_PATH"] = str(LOGS / "requests.jsonl")
os.environ["ALERT_LOG_PATH"] = str(LOGS / "alerts.jsonl")
for name in ("requests.jsonl", "alerts.jsonl"):  # start from empty logs so the demo is reproducible
    (LOGS / name).unlink(missing_ok=True)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.monitoring import run_drift_check, should_retrain  # noqa: E402

SHIFT = 0.25   # brightness shift added to every pixel (then clipped to [0, 1])
N = 500

data = np.load(ROOT / "tests" / "data" / "test_1000.npz")
images = data["images"].astype(np.float32) / 255.0


def send(client, batch):
    for img in batch:
        r = client.post("/predict", json={"image": img.tolist()})
        assert r.status_code == 200, r.text


with TestClient(app) as client:
    send(client, images[:N])
    normal = run_drift_check(N, phase="normal traffic")
    send(client, np.clip(images[N:N * 2] + SHIFT, 0.0, 1.0))
    shifted = run_drift_check(N, phase=f"shifted traffic (+{SHIFT} brightness)")

for entry in (normal, shifted):
    print(f"[{entry['level']}] {entry['phase']}: KS p = {entry['ks_p_value']:.3g}, PSI = {entry['psi']:.3f}")
    for reason in entry["reasons"]:
        print(f"    reason: {reason}")

print("\nRetraining policy examples:")
print("  3 alert days in a row :", should_retrain([True, True, True]))
print("  accuracy dropped 6 pts:", should_retrain([False], accuracy_drop=0.06))
print("\nLogs written to:", LOGS)
