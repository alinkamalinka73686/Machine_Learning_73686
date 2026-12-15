import time
import json
import tempfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort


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


WARMUP, REPS, SEED, N_RUNS = 10, 100, 42, 10

torch.manual_seed(SEED)
np.random.seed(SEED)

out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)

model = CNN().eval()
x = torch.randn(1, 1, 28, 28)
x_np = x.numpy()

onnx_path = Path(tempfile.gettempdir()) / "fashion_cnn.onnx"
torch.onnx.export(
    model,
    x,
    str(onnx_path),
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamo=False,
)

opts = ort.SessionOptions()
opts.intra_op_num_threads = torch.get_num_threads()
session = ort.InferenceSession(
    str(onnx_path), opts, providers=["CPUExecutionProvider"]
)

with torch.inference_mode():
    reference = model(x).numpy()
onnx_output = session.run(None, {"input": x_np})[0]
max_abs_diff = float(np.abs(reference - onnx_output).max())
print(f"max abs output difference (PyTorch vs ONNX Runtime): {max_abs_diff:.2e}")


def pt_fn():
    model(x)


def ort_fn():
    session.run(None, {"input": x_np})


def measure(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return np.array(times)


runs = {"PyTorch": [], "ONNX Runtime": []}
with torch.inference_mode():
    for _ in range(N_RUNS):
        runs["PyTorch"].append(measure(pt_fn))
for _ in range(N_RUNS):
    runs["ONNX Runtime"].append(measure(ort_fn))

summary = {}
for name, data in runs.items():
    arr = np.array(data)
    medians = np.median(arr, axis=1)
    summary[name] = {
        "run_medians_ms": medians.tolist(),
        "mean_of_medians_ms": float(medians.mean()),
        "std_of_medians_ms": float(medians.std(ddof=1)),
        "min_of_medians_ms": float(medians.min()),
        "max_of_medians_ms": float(medians.max()),
        "p95_ms": float(np.mean(np.percentile(arr, 95, axis=1))),
        "p99_ms": float(np.mean(np.percentile(arr, 99, axis=1))),
        "pooled_median_ms": float(np.median(arr)),
    }

print(f"threads: {torch.get_num_threads()} | runs per runtime: {N_RUNS} x {REPS} timed calls")
for name, s in summary.items():
    print(f"{name:13s}: p50 {s['mean_of_medians_ms']:.3f} +- {s['std_of_medians_ms']:.3f} ms "
          f"(range {s['min_of_medians_ms']:.3f}-{s['max_of_medians_ms']:.3f}) | "
          f"p95 {s['p95_ms']:.3f} | p99 {s['p99_ms']:.3f}")

pt = summary["PyTorch"]
ox = summary["ONNX Runtime"]
diff = pt["mean_of_medians_ms"] - ox["mean_of_medians_ms"]
noise = max(pt["std_of_medians_ms"], ox["std_of_medians_ms"])
ranges_overlap = not (
    pt["max_of_medians_ms"] < ox["min_of_medians_ms"]
    or ox["max_of_medians_ms"] < pt["min_of_medians_ms"]
)
exceeds = abs(diff) > 2 * noise and not ranges_overlap
speedup = pt["mean_of_medians_ms"] / ox["mean_of_medians_ms"]

print(f"difference in p50 (PyTorch - ONNX Runtime): {diff:.3f} ms")
print(f"ONNX Runtime speedup over PyTorch: {speedup:.2f}x")
print(f"run-to-run std (larger of the two): {noise:.3f} ms")
print(f"run ranges overlap: {ranges_overlap}")
print(f"difference exceeds run-to-run variation: {exceeds}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
all_values = np.concatenate([np.array(d).ravel() for d in runs.values()])
bins = np.linspace(all_values.min(), np.percentile(all_values, 99.5), 50)
for name, data in runs.items():
    axes[0].hist(np.array(data).ravel(), bins=bins, alpha=0.6, label=name)
axes[0].set_xlabel("Latency (ms)")
axes[0].set_ylabel("Count")
axes[0].set_title("Latency distribution (all runs pooled)")
axes[0].legend()
for name, s in summary.items():
    axes[1].plot(range(1, N_RUNS + 1), s["run_medians_ms"], marker="o", label=name)
axes[1].set_xlabel("Run index")
axes[1].set_ylabel("Median latency (ms)")
axes[1].set_title("Run-to-run variation of p50")
axes[1].grid(alpha=0.3)
axes[1].legend()
fig.suptitle("PyTorch vs ONNX Runtime (single-sample, CPU)")
fig.tight_layout()
fig.savefig(out / "pytorch_vs_onnx.png", dpi=150)

with open(out / "task7_onnx.json", "w") as f:
    json.dump({
        "threads": torch.get_num_threads(),
        "warmup": WARMUP,
        "repetitions": REPS,
        "runs": N_RUNS,
        "seed": SEED,
        "max_abs_output_diff": max_abs_diff,
        "summary": summary,
        "difference_ms": diff,
        "speedup": speedup,
        "run_to_run_std_ms": noise,
        "ranges_overlap": ranges_overlap,
        "difference_exceeds_variation": exceeds,
    }, f, indent=2)

print("saved:", out / "pytorch_vs_onnx.png")
