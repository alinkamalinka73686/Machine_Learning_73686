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
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]

torch.manual_seed(SEED)
np.random.seed(SEED)
model = CNN().eval()

out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)

rows = []
with torch.inference_mode():
    for b in BATCHES:
        x = torch.randn(b, 1, 28, 28)
        for _ in range(WARMUP):
            model(x)
        times = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
        times = np.array(times)
        med = float(np.median(times))
        rows.append({
            "batch": b,
            "median_ms": med * 1000,
            "p95_ms": float(np.percentile(times, 95)) * 1000,
            "throughput": b / med,                            "throughput_std": float(np.std(b / times)),
        })
        print(f"batch {b:4d}: median {med*1000:8.3f} ms | "
              f"throughput {b/med:10.1f} samples/s")

plateau = rows[-1]["batch"]
for i in range(len(rows) - 1):
    if all(rows[j + 1]["throughput"] / rows[j]["throughput"] - 1 < 0.10
           for j in range(i, len(rows) - 1)):
        plateau = rows[i]["batch"]
        break
print("throughput-un artmağı dayandığı batch ölçüsü:",
      plateau if plateau else "dayanmayıb")

bs = [r["batch"] for r in rows]
tp = [r["throughput"] for r in rows]
plt.figure(figsize=(8, 5))
plt.plot(bs, tp, marker="o")
plt.xscale("log", base=2)
plt.xticks(bs, [str(b) for b in bs])
if plateau:
    plt.axvline(plateau, color="red", ls="--", label=f"plato ≈ batch {plateau}")
    plt.legend()
plt.xlabel("Batch size")
plt.ylabel("Throughput (samples/s)")
plt.title("Throughput vs batch size (Fashion-MNIST CNN, CPU)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out / "throughput_vs_batch.png", dpi=150)

with open(out / "task3_throughput.json", "w") as f:
    json.dump({"threads": torch.get_num_threads(),
               "plateau_batch": plateau, "rows": rows}, f, indent=2)
print("saved:", out / "throughput_vs_batch.png")
