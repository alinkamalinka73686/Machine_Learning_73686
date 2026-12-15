import os
import time
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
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


WARMUP, REPS, SEED = 10, 100, 42
BATCH_SIZES = [1, 64]
MAX_THREADS = os.cpu_count()
THREADS = sorted(set([1, 2, 4, 8, MAX_THREADS]))

torch.manual_seed(SEED)
np.random.seed(SEED)
model = CNN().eval()

out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)

results = {}
with torch.inference_mode():
    for b in BATCH_SIZES:
        x = torch.randn(b, 1, 28, 28)
        rows = []
        for n in THREADS:
            torch.set_num_threads(n)
            for _ in range(WARMUP):
                model(x)
            times = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                model(x)
                times.append(time.perf_counter() - t0)
            times = np.array(times)
            rows.append({
                "threads": n,
                "median_ms": float(np.median(times)) * 1000,
                "p95_ms": float(np.percentile(times, 95)) * 1000,
                "std_ms": float(np.std(times)) * 1000,
            })
        base = rows[0]["median_ms"]
        for r in rows:
            r["speedup"] = base / r["median_ms"]
            r["efficiency"] = r["speedup"] / r["threads"]
            print(f"batch {b:3d} | threads {r['threads']:2d} | "
                  f"median {r['median_ms']:8.3f} ms | "
                  f"speedup {r['speedup']:5.2f}x | "
                  f"efficiency {r['efficiency'] * 100:5.1f}%")
        results[b] = rows

fig, axes = plt.subplots(1, len(BATCH_SIZES), figsize=(6 * len(BATCH_SIZES), 5))
for ax, b in zip(np.atleast_1d(axes), BATCH_SIZES):
    rows = results[b]
    threads = [r["threads"] for r in rows]
    speedup = [r["speedup"] for r in rows]
    ax.plot(threads, speedup, marker="o", label="Measured speedup")
    ax.plot(threads, threads, ls="--", color="gray", label="Ideal linear speedup")
    ax.set_xticks(threads)
    ax.set_xlabel("Number of threads")
    ax.set_ylabel("Speedup vs 1 thread")
    ax.set_title(f"Batch size {b}")
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("Thread scaling (Fashion-MNIST CNN, CPU)")
fig.tight_layout()
fig.savefig(out / "thread_scaling.png", dpi=150)

with open(out / "task4_threads.json", "w") as f:
    json.dump({
        "warmup": WARMUP,
        "repetitions": REPS,
        "seed": SEED,
        "max_threads": MAX_THREADS,
        "results": {str(b): rows for b, rows in results.items()},
    }, f, indent=2)

print("saved:", out / "thread_scaling.png")
