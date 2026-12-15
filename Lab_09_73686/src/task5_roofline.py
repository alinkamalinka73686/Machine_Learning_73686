import time
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

WARMUP, REPS, SEED = 10, 100, 42
MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2**20, 2**22, 2**24, 2**25]
PEAK_GFLOPS = 806.4
PEAK_BW_GBS = 83.2
RIDGE = PEAK_GFLOPS / PEAK_BW_GBS

torch.manual_seed(SEED)
np.random.seed(SEED)

out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)


def bench(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


rows = []

for n in MATMUL_SIZES:
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    c = torch.empty(n, n)
    t = bench(lambda: torch.mm(a, b, out=c))
    gflops = 2 * n**3 / t / 1e9
    ai = 2 * n**3 / (3 * n * n * 4)
    rows.append({
        "workload": f"matmul n={n}",
        "kind": "matmul",
        "size": n,
        "time_ms": t * 1000,
        "achieved_gflops": gflops,
        "pct_of_peak_gflops": gflops / PEAK_GFLOPS * 100,
        "arithmetic_intensity": ai,
        "bound": "compute-bound" if ai > RIDGE else "memory-bound",
    })

for N in ADD_SIZES:
    a = torch.randn(N)
    b = torch.randn(N)
    c = torch.empty(N)
    t = bench(lambda: torch.add(a, b, out=c))
    bw = 3 * 4 * N / t / 1e9
    gflops = N / t / 1e9
    ai = N / (3 * 4 * N)
    rows.append({
        "workload": f"add N={N}",
        "kind": "add",
        "size": N,
        "time_ms": t * 1000,
        "achieved_gflops": gflops,
        "achieved_bw_gbs": bw,
        "pct_of_peak_bw": bw / PEAK_BW_GBS * 100,
        "arithmetic_intensity": ai,
        "bound": "compute-bound" if ai > RIDGE else "memory-bound",
    })

print(f"threads: {torch.get_num_threads()}")
print(f"peak: {PEAK_GFLOPS} GFLOP/s, {PEAK_BW_GBS} GB/s, ridge point: {RIDGE:.2f} FLOP/byte")
for r in rows:
    if r["kind"] == "matmul":
        print(f"{r['workload']:16s} | {r['time_ms']:9.3f} ms | "
              f"{r['achieved_gflops']:8.1f} GFLOP/s "
              f"({r['pct_of_peak_gflops']:5.1f}% of peak) | "
              f"AI {r['arithmetic_intensity']:7.2f} | {r['bound']}")
    else:
        print(f"{r['workload']:16s} | {r['time_ms']:9.3f} ms | "
              f"{r['achieved_bw_gbs']:8.1f} GB/s "
              f"({r['pct_of_peak_bw']:5.1f}% of peak) | "
              f"AI {r['arithmetic_intensity']:7.2f} | {r['bound']}")

x = np.logspace(-2, 3, 200)
roof = np.minimum(PEAK_GFLOPS, PEAK_BW_GBS * x)

plt.figure(figsize=(9, 6))
plt.loglog(x, roof, color="black", label="Roofline (theoretical peak)")
plt.axvline(RIDGE, color="gray", ls=":", label=f"Ridge point = {RIDGE:.1f} FLOP/byte")
mm = [r for r in rows if r["kind"] == "matmul"]
ad = [r for r in rows if r["kind"] == "add"]
plt.scatter([r["arithmetic_intensity"] for r in mm],
            [r["achieved_gflops"] for r in mm],
            color="tab:blue", zorder=3, label="Matrix multiplication")
plt.scatter([r["arithmetic_intensity"] for r in ad],
            [r["achieved_gflops"] for r in ad],
            color="tab:red", marker="s", zorder=3, label="Element-wise add")
for r in mm:
    plt.annotate(f"n={r['size']}", (r["arithmetic_intensity"], r["achieved_gflops"]),
                 textcoords="offset points", xytext=(5, -12), fontsize=8)
plt.xlabel("Arithmetic intensity (FLOP/byte)")
plt.ylabel("Performance (GFLOP/s)")
plt.title("Roofline-style analysis (Intel Core i5-13420H, FP32)")
plt.grid(alpha=0.3, which="both")
plt.legend()
plt.tight_layout()
plt.savefig(out / "roofline.png", dpi=150)

with open(out / "task5_roofline.json", "w") as f:
    json.dump({
        "threads": torch.get_num_threads(),
        "warmup": WARMUP,
        "repetitions": REPS,
        "seed": SEED,
        "peak_gflops": PEAK_GFLOPS,
        "peak_bw_gbs": PEAK_BW_GBS,
        "ridge_point": RIDGE,
        "rows": rows,
    }, f, indent=2)

print("saved:", out / "roofline.png")
