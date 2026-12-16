"""Request logging, drift detection, alerting and the retraining policy."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REQUEST_LOG = ROOT / "logs" / "requests.jsonl"
DEFAULT_ALERT_LOG = ROOT / "logs" / "alerts.jsonl"
DEFAULT_REFERENCE = ROOT / "models" / "reference_means.npy"

KS_ALPHA = 0.01        # alert if KS p-value < 0.01
PSI_THRESHOLD = 0.2    # alert if PSI > 0.2
MIN_SAMPLES = 30       # do not test on fewer recent requests than this

_lock = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def request_log_path() -> Path:
    return Path(os.environ.get("REQUEST_LOG_PATH", DEFAULT_REQUEST_LOG))


def alert_log_path() -> Path:
    return Path(os.environ.get("ALERT_LOG_PATH", DEFAULT_ALERT_LOG))


def append_jsonl(path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record)
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_jsonl(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def log_request(record: dict) -> None:
    """One JSON line per request: time, input hash, prediction, confidence, latency."""
    append_jsonl(request_log_path(), record)


# ---------------------------------------------------------------- drift detection

def population_stability_index(reference, recent, bins: int = 10) -> float:
    """PSI between the reference and the recent sample (bins taken from reference quantiles)."""
    reference = np.asarray(reference, dtype=float)
    recent = np.asarray(recent, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(reference.min(), reference.max() + 1e-9, bins + 1)
    inner = edges[1:-1]
    ref_counts = np.bincount(np.searchsorted(inner, reference, side="right"), minlength=len(inner) + 1)
    new_counts = np.bincount(np.searchsorted(inner, recent, side="right"), minlength=len(inner) + 1)
    eps = 1e-6
    ref_p = np.clip(ref_counts / len(reference), eps, None)
    new_p = np.clip(new_counts / len(recent), eps, None)
    return float(np.sum((new_p - ref_p) * np.log(new_p / ref_p)))


def check_drift(reference, recent, alpha: float = KS_ALPHA, psi_threshold: float = PSI_THRESHOLD) -> dict:
    """Compare a recent sample with the reference. Alert if KS p < alpha or PSI > threshold."""
    ks = stats.ks_2samp(reference, recent)
    psi = population_stability_index(reference, recent)
    reasons = []
    if ks.pvalue < alpha:
        reasons.append(f"KS p-value {ks.pvalue:.3g} < {alpha}")
    if psi > psi_threshold:
        reasons.append(f"PSI {psi:.3f} > {psi_threshold}")
    return {
        "ks_statistic": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "psi": psi,
        "alert": bool(reasons),
        "reasons": reasons,
        "n_reference": int(len(reference)),
        "n_recent": int(len(recent)),
    }


def run_drift_check(last_n: int = 500, reference_path=DEFAULT_REFERENCE, phase=None) -> dict:
    """Read the last N logged requests, test their mean pixel intensity against the training
    reference, and write the result to the alert log (level ALERT or OK)."""
    reference = np.load(reference_path)
    records = read_jsonl(request_log_path())
    recent = np.array([r["input_mean"] for r in records[-last_n:] if "input_mean" in r], dtype=float)
    if len(recent) < MIN_SAMPLES:
        return {"status": "insufficient_data", "n_recent": int(len(recent))}
    result = check_drift(reference, recent)
    entry = {
        "time": utc_now(),
        "event": "drift_check",
        "level": "ALERT" if result["alert"] else "OK",
        "phase": phase,
        "feature": "mean pixel intensity per image",
        **result,
    }
    append_jsonl(alert_log_path(), entry)
    return entry


# ---------------------------------------------------------------- retraining policy

def should_retrain(daily_alerts, accuracy_drop=None, consecutive_days: int = 3,
                   max_accuracy_drop: float = 0.05) -> dict:
    """Retraining trigger policy.

    daily_alerts : chronological list of booleans, one per day (True = drift alert that day).
    accuracy_drop: absolute drop of accuracy against the validated baseline, e.g. 0.06 = 6 points
                   (needs labelled feedback; None if unknown).
    Retrain if the last `consecutive_days` days all had a drift alert, or if accuracy_drop > 5 points.
    """
    reasons = []
    last = list(daily_alerts)[-consecutive_days:]
    if len(last) == consecutive_days and all(last):
        reasons.append(f"drift alert on {consecutive_days} consecutive days")
    if accuracy_drop is not None and accuracy_drop > max_accuracy_drop:
        reasons.append(f"accuracy dropped by {accuracy_drop:.3f} (> {max_accuracy_drop})")
    return {"retrain": bool(reasons), "reasons": reasons}
