"""Task 5, step A: corruption test + error-slice analysis for the project model
(Fashion-MNIST CNN, ONNX, from Lab 10).

Run from Lab_11_73686/ :   python src/task5_project_analysis.py
Needs: numpy, pandas, matplotlib, onnxruntime  (no torch needed).

By default it uses the 1000 fixed test images stored in Lab 10. Use --full to evaluate on the
whole 10,000-image Fashion-MNIST test set (needs torchvision to load it).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAB10 = ROOT.parent / "Lab_10_73686"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
SEED = 0
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_data(full):
    if full:
        from torchvision import datasets
        ds = datasets.FashionMNIST(str(ROOT / "data"), train=False, download=True)
        return ds.data.numpy().astype(np.float32) / 255.0, ds.targets.numpy()
    d = np.load(LAB10 / "tests" / "data" / "test_1000.npz")
    return d["images"].astype(np.float32) / 255.0, d["labels"]


def predict(sess, x):
    name = sess.get_inputs()[0].name
    out = [sess.run(None, {name: x[i:i + 500, None]})[0] for i in range(0, len(x), 500)]
    return np.concatenate(out)


# ---------------- corruptions (x: N x 28 x 28 in [0,1]) ----------------
def noise(x, s, rng):
    return np.clip(x + s * rng.standard_normal(x.shape), 0, 1).astype(np.float32)


def blur(x, r, rng=None):
    if r == 0:
        return x
    k = np.exp(-(np.arange(-2 * r, 2 * r + 1) ** 2) / (2 * r ** 2))
    k /= k.sum()
    p = 2 * r
    xp = np.pad(x, ((0, 0), (p, p), (0, 0)))
    t = sum(k[i] * xp[:, i:i + 28, :] for i in range(len(k)))
    xp = np.pad(t, ((0, 0), (0, 0), (p, p)))
    return sum(k[i] * xp[:, :, i:i + 28] for i in range(len(k))).astype(np.float32)


def bright(x, f, rng=None):
    return np.clip(x * f, 0, 1).astype(np.float32)


def shift(x, px, rng=None):
    return np.roll(np.roll(x, px, axis=1), px, axis=2) if px else x


def occlude(x, size, rng):
    if size == 0:
        return x
    out = x.copy()
    for i in range(len(out)):
        r, c = rng.integers(0, 28 - size + 1, 2)
        out[i, r:r + size, c:c + size] = 0
    return out


EXPERIMENTS = {
    "Gaussian noise (sigma)": ([0, 0.1, 0.2, 0.3, 0.5], noise),
    "Blur (radius)": ([0, 1, 2, 3], blur),
    "Brightness (factor)": ([0.25, 0.5, 0.75, 1.0, 1.25, 1.5], bright),
    "Shift (pixels)": ([0, 1, 2, 3, 4], shift),
    "Occlusion (square px)": ([0, 6, 10, 14], occlude),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--model", default=str(LAB10 / "models" / "fashion_cnn.onnx"))
    args = ap.parse_args()

    x, y = load_data(args.full)
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    print(f"{len(x)} test images, model: {args.model}")

    # ---- 1. corruption test ----
    rows = []
    fig, axes = plt.subplots(1, len(EXPERIMENTS), figsize=(4 * len(EXPERIMENTS), 3.6))
    for ax, (name, (levels, fn)) in zip(axes, EXPERIMENTS.items()):
        accs = []
        for lv in levels:
            rng = np.random.default_rng(SEED)
            acc = float((predict(sess, fn(x, lv, rng)).argmax(1) == y).mean())
            accs.append(acc)
            rows.append({"corruption": name, "level": lv, "accuracy": round(acc, 4)})
            print(f"{name} = {lv}: {acc:.4f}")
        ax.plot(levels, accs, marker="o")
        ax.set_title(name, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy")
    plt.tight_layout()
    plt.savefig(RES / "task5_corruption_curves.png", dpi=150)
    pd.DataFrame(rows).to_csv(RES / "task5_corruption_results.csv", index=False)

    # ---- 2. error-slice analysis (clean data) ----
    probs = predict(sess, x)
    pred, conf = probs.argmax(1), probs.max(1)
    wrong = pred != y

    per_class = pd.DataFrame({
        "class": CLASSES,
        "n": [int((y == c).sum()) for c in range(10)],
        "accuracy": [float((pred[y == c] == c).mean()) for c in range(10)],
        "mean_confidence_when_wrong": [float(conf[(y == c) & wrong].mean()) if ((y == c) & wrong).any() else np.nan
                                       for c in range(10)],
    }).round(4).sort_values("accuracy")
    per_class.to_csv(RES / "task5_per_class.csv", index=False)

    cm = np.zeros((10, 10), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    pairs = [(CLASSES[t], CLASSES[p], int(cm[t, p])) for t in range(10) for p in range(10) if t != p and cm[t, p]]
    pairs = pd.DataFrame(pairs, columns=["true", "predicted", "count"]).sort_values("count", ascending=False)
    pairs.to_csv(RES / "task5_top_confusions.csv", index=False)

    mean_int = x.mean(axis=(1, 2))
    q = pd.qcut(mean_int, 4, labels=["darkest 25%", "dark-mid", "bright-mid", "brightest 25%"])
    by_int = pd.DataFrame({"slice": q, "correct": ~wrong}).groupby("slice", observed=True)["correct"].agg(["count", "mean"])
    by_int.columns = ["n", "accuracy"]
    by_int.round(4).to_csv(RES / "task5_intensity_slices.csv")

    # per-class accuracy under the worst corruptions
    worst = {"blur r=2": blur(x, 2), "noise s=0.3": noise(x, 0.3, np.random.default_rng(SEED)),
             "shift 3px": shift(x, 3), "occlusion 10px": occlude(x, 10, np.random.default_rng(SEED))}
    cc = pd.DataFrame({"class": CLASSES, "clean": per_class.set_index("class").loc[CLASSES, "accuracy"].values})
    for k, xc in worst.items():
        pc = predict(sess, xc).argmax(1)
        cc[k] = [float((pc[y == c] == c).mean()) for c in range(10)]
    cc.round(4).to_csv(RES / "task5_per_class_under_corruption.csv", index=False)

    print("\n=== per-class accuracy (clean), worst first ===")
    print(per_class.to_string(index=False))
    print("\n=== top 8 confusions ===")
    print(pairs.head(8).to_string(index=False))
    print("\n=== accuracy by image-brightness slice ===")
    print(by_int.round(4))
    print("\n=== per-class accuracy under corruption ===")
    print(cc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
