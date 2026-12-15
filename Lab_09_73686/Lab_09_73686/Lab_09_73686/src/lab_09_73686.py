"""Lab 9, Task 2: single-sample latency of the Fashion-MNIST CNN.

Protocol (see Lab_09_73686 protocol file): seed 42, 10 warm-up runs,
100 timed runs, batch size 1, eval mode, torch.inference_mode.

Run from the src folder:  python lab_09_73686.py
Optional:                 python lab_09_73686.py --threads 1
"""
import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
WARMUP = 10
REPS = 100

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)


class CNN(nn.Module):
    """Same CNN as Lab 7 (3 conv layers + 2 linear layers)."""

    def __init__(self, c1=32, c2=64, c3=128, h=800):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 9, h)
        self.fc2 = nn.Linear(h, 10)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


def ms_since(t0_ns):
    return (time.perf_counter_ns() - t0_ns) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None,
                    help="torch.set_num_threads (default: PyTorch default)")
    args = ap.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = CNN().eval()
    x = torch.randn(1, 1, 28, 28)  # one fixed random sample (latency does not depend on values)

    with torch.inference_mode():
        # Cold start: the very first forward pass, before any warm-up
        t0 = time.perf_counter_ns()
        model(x)
        cold_ms = ms_since(t0)

        for _ in range(WARMUP):
            model(x)

        times = []
        for _ in range(REPS):
            t0 = time.perf_counter_ns()
            model(x)
            times.append(ms_since(t0))

    t = np.array(times)
    p50, p95, p99 = np.percentile(t, [50, 95, 99])
    first10 = float(np.median(t[:10]))
    rest = float(np.median(t[10:]))

    res = {
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": SEED,
        "warmup": WARMUP,
        "reps": REPS,
        "cold_start_ms": round(cold_ms, 4),
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "mean_ms": round(float(t.mean()), 4),
        "std_ms": round(float(t.std(ddof=1)), 4),
        "min_ms": round(float(t.min()), 4),
        "max_ms": round(float(t.max()), 4),
        "cold_over_p50": round(cold_ms / float(p50), 2),
        "median_first10_timed_ms": round(first10, 4),
        "median_remaining90_timed_ms": round(rest, 4),
        "throughput_single_sample_per_s": round(1000.0 / float(p50), 1),
        "latencies_ms": [round(v, 4) for v in times],
    }
    (OUT / "latency.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(t, bins=25, color="#4c78a8", edgecolor="white")
    for v, name, c in [(p50, "p50", "green"), (p95, "p95", "orange"), (p99, "p99", "red")]:
        ax[0].axvline(v, color=c, ls="--", label=f"{name} = {v:.3f} ms")
    ax[0].set_xlabel("latency (ms)")
    ax[0].set_ylabel("count")
    ax[0].set_title(f"Single-sample latency ({REPS} runs)")
    ax[0].legend()

    ax[1].plot(range(1, REPS + 1), t, marker=".", lw=0.8)
    ax[1].axhline(p50, color="green", ls="--", lw=1)
    ax[1].set_xlabel("timed run index")
    ax[1].set_ylabel("latency (ms)")
    ax[1].set_title(f"Run order (cold start = {cold_ms:.2f} ms, not shown)")
    fig.tight_layout()
    fig.savefig(OUT / "latency_hist.png", dpi=150)

    print(f"threads            : {res['threads']}")
    print(f"cold start (1st)   : {cold_ms:.3f} ms  ({res['cold_over_p50']}x p50)")
    print(f"p50 / p95 / p99    : {p50:.3f} / {p95:.3f} / {p99:.3f} ms")
    print(f"mean +- std        : {t.mean():.3f} +- {t.std(ddof=1):.3f} ms")
    print(f"min / max          : {t.min():.3f} / {t.max():.3f} ms")
    print(f"median first 10 vs remaining 90 timed runs: {first10:.3f} vs {rest:.3f} ms")
    print(f"saved: {OUT / 'latency.json'}, {OUT / 'latency_hist.png'}")


if __name__ == "__main__":
    main()
