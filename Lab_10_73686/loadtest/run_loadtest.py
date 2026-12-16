"""Run Locust for each concurrency level and write the result table.

1) Start the service in another terminal (from Lab_10_73686), logging to a separate file:
       Windows cmd :  set REQUEST_LOG_PATH=logs\\loadtest_requests.jsonl
                      python -m uvicorn app.main:app --port 8000
2) Run (from Lab_10_73686):   python loadtest/run_loadtest.py

Output: loadtest/results/loadtest_table.md and loadtest/results/loadtest_table.json
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "loadtest" / "results"

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="http://127.0.0.1:8000")
parser.add_argument("--duration", default="30s")
parser.add_argument("--users", type=int, nargs="+", default=[1, 10, 50, 100])
parser.add_argument("--server-log", default=str(ROOT / "logs" / "loadtest_requests.jsonl"))
args = parser.parse_args()

RESULTS.mkdir(parents=True, exist_ok=True)
server_log = Path(args.server_log)


def server_latencies(skip_lines):
    """Server-side latencies (validation + inference, in ms) of the requests logged after skip_lines."""
    if not server_log.exists():
        return [], skip_lines
    lines = server_log.read_text(encoding="utf-8").splitlines()
    values = []
    for line in lines[skip_lines:]:
        try:
            values.append(json.loads(line)["latency_ms"])
        except (json.JSONDecodeError, KeyError):
            pass
    return values, len(lines)


rows = []
logged = len(server_log.read_text(encoding="utf-8").splitlines()) if server_log.exists() else 0
for users in args.users:
    prefix = RESULTS / f"users_{users}"
    print(f"\n=== {users} concurrent users, {args.duration} ===", flush=True)
    subprocess.run([
        sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"),
        "--headless", "-u", str(users), "-r", str(users), "-t", args.duration,
        "--host", args.host, "--csv", str(prefix), "--reset-stats",
    ], check=True)
    with open(f"{prefix}_stats.csv", newline="", encoding="utf-8") as f:
        stats = next(r for r in csv.DictReader(f) if r["Name"] == "/predict")
    server, logged = server_latencies(logged)
    row = {
        "users": users,
        "requests": int(stats["Request Count"]),
        "failures": int(stats["Failure Count"]),
        "rps": round(float(stats["Requests/s"]), 1),
        "client_p50_ms": float(stats["50%"]),
        "client_p95_ms": float(stats["95%"]),
        "client_p99_ms": float(stats["99%"]),
    }
    if server:
        p50, p95, p99 = np.percentile(server, [50, 95, 99])
        row.update(server_p50_ms=round(float(p50), 3), server_p95_ms=round(float(p95), 3),
                   server_p99_ms=round(float(p99), 3))
    rows.append(row)

(RESULTS / "loadtest_table.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
lines = [
    "| Users | Requests | Failures | Req/s | Client p50 (ms) | Client p95 (ms) | Client p99 (ms) "
    "| Server p50 (ms) | Server p95 (ms) | Server p99 (ms) |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for r in rows:
    lines.append(
        f"| {r['users']} | {r['requests']} | {r['failures']} | {r['rps']} | {r['client_p50_ms']:g} "
        f"| {r['client_p95_ms']:g} | {r['client_p99_ms']:g} | {r.get('server_p50_ms', '-')} "
        f"| {r.get('server_p95_ms', '-')} | {r.get('server_p99_ms', '-')} |"
    )
(RESULTS / "loadtest_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n" + "\n".join(lines))
