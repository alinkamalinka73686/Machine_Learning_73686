"""Compare the most recent logged requests with the training reference (KS test and PSI).

Usage (from Lab_10_73686):  python scripts/check_drift.py [--last-n 500]
Writes one line to logs/alerts.jsonl (level OK or ALERT).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.monitoring import run_drift_check  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--last-n", type=int, default=500)
args = parser.parse_args()
print(json.dumps(run_drift_check(args.last_n), indent=2))
