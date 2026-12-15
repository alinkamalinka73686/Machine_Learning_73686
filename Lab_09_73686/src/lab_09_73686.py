import time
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


torch.manual_seed(42)
np.random.seed(42)
model = CNN().eval()
x = torch.randn(1, 1, 28, 28)

with torch.inference_mode():
    t0 = time.perf_counter()
    model(x)
    cold_ms = (time.perf_counter() - t0) * 1000

    for _ in range(10):
        model(x)

    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)

p50, p95, p99 = np.percentile(times, [50, 95, 99])

print("threads:", torch.get_num_threads())
print(f"cold start: {cold_ms:.3f} ms ({cold_ms / p50:.1f}x p50)")
print(f"p50: {p50:.3f} ms")
print(f"p95: {p95:.3f} ms")
print(f"p99: {p99:.3f} ms")
print(f"mean: {np.mean(times):.3f} ms")

from pathlib import Path
import json

out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)

times = np.array(times)
mean, std = times.mean(), times.std()

plt.figure(figsize=(8, 5))
plt.hist(times, bins=30, color="steelblue", edgecolor="white")
plt.axvline(p50, color="green", ls="--", label=f"p50 = {p50:.2f} ms")
plt.axvline(p95, color="orange", ls="--", label=f"p95 = {p95:.2f} ms")
plt.axvline(p99, color="red", ls="--", label=f"p99 = {p99:.2f} ms")
plt.xlabel("Latency (ms)")
plt.ylabel("Count")
plt.title("Single-sample latency, Fashion-MNIST CNN (100 runs)")
plt.legend()
plt.tight_layout()
plt.savefig(out / "latency_hist.png", dpi=150)

plt.figure(figsize=(8, 4))
plt.plot(times, marker=".", lw=0.8)
plt.axhline(p50, color="green", ls="--", label="p50")
plt.xlabel("Run index")
plt.ylabel("Latency (ms)")
plt.title("Latency per run")
plt.legend()
plt.tight_layout()
plt.savefig(out / "latency_runs.png", dpi=150)

with open(out / "task2_latency.json", "w") as f:
    json.dump({
        "cold_start_ms": cold_ms,
        "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
        "mean_ms": mean, "std_ms": std,
        "min_ms": times.min(), "max_ms": times.max(),
        "threads": torch.get_num_threads(),
    }, f, indent=2)

print(f"std: {std:.3f} ms, min: {times.min():.3f}, max: {times.max():.3f}")
