"""Task 5, step B: harden the project model (Fashion-MNIST CNN from Lab 10).

Weakness found in step A (task5_project_analysis.py): accuracy collapses under Gaussian noise,
blur and shifts. Fix: retrain the same CNN from scratch with random corruption augmentation
(each training sample is clean, noisy, blurred or shifted with equal probability), then compare
the baseline (Lab 10 ONNX model) and the hardened model on the full 10,000-image test set.

Run from Lab_11_73686/ :   python src/task5_hardening.py [--epochs 10]
Needs: torch, torchvision, onnxruntime, numpy, pandas, matplotlib.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task5_project_analysis as t5  # reuse the same corruption functions and experiment grid

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
SEED = 42


class CNN(nn.Module):
    """Same architecture as the Lab 10 model (Lab 7/8/9 CNN)."""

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


# ---------------- training-time augmentation (torch, x: N x 1 x 28 x 28 in [0,1]) ----------------
def blur_t(x, r):
    """Separable Gaussian blur, kernel size 4r+1, sigma r, zero padding (same as t5.blur)."""
    k = torch.exp(-(torch.arange(-2 * r, 2 * r + 1, dtype=torch.float32) ** 2) / (2 * r ** 2))
    k = k / k.sum()
    p = 2 * r
    x = F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, p))
    return F.conv2d(x, k.view(1, 1, -1, 1), padding=(p, 0))


def augment(x):
    """Each sample: 25% clean, 25% noise (sigma 0.05-0.3), 25% blur (radius 1-2), 25% shift (+-3 px)."""
    mode = torch.randint(0, 4, (x.shape[0],))
    out = x.clone()
    i = mode == 1
    if i.any():
        s = torch.empty(int(i.sum()), 1, 1, 1).uniform_(0.05, 0.3)
        out[i] = (x[i] + s * torch.randn_like(x[i])).clamp(0, 1)
    i = mode == 2
    if i.any():
        out[i] = blur_t(x[i], int(torch.randint(1, 3, (1,))))
    i = mode == 3
    if i.any():
        dy, dx = (int(v) for v in torch.randint(-3, 4, (2,)))
        out[i] = torch.roll(x[i], shifts=(dy, dx), dims=(2, 3))
    return out


def acc_torch(model, x, y):
    model.eval()
    with torch.inference_mode():
        pred = torch.cat([model(torch.from_numpy(x[i:i + 1000, None])).argmax(1)
                          for i in range(0, len(x), 1000)]).numpy()
    return float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--model", default=str(t5.LAB10 / "models" / "fashion_cnn.onnx"))
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train = datasets.FashionMNIST(args.data_dir, train=True, download=True)
    test = datasets.FashionMNIST(args.data_dir, train=False, download=True)
    xtr = train.data.float().div(255).unsqueeze(1)
    ytr = train.targets
    xte = test.data.numpy().astype(np.float32) / 255.0
    yte = test.targets.numpy()

    # ---- train hardened model ----
    model = CNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            loss = F.cross_entropy(model(augment(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        print(f"epoch {ep + 1}/{args.epochs}  train loss {total / len(xtr):.4f}  "
              f"clean test acc {acc_torch(model, xte, yte):.4f}")
    torch.save(model.state_dict(), RES / "task5_hardened_model.pt")

    # ---- compare baseline (ONNX) and hardened on the full test set ----
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    rows = []
    fig, axes = plt.subplots(1, len(t5.EXPERIMENTS), figsize=(4 * len(t5.EXPERIMENTS), 3.6))
    for ax, (name, (levels, fn)) in zip(axes, t5.EXPERIMENTS.items()):
        base, hard = [], []
        for lv in levels:
            xc = fn(xte, lv, np.random.default_rng(t5.SEED))
            b = float((t5.predict(sess, xc).argmax(1) == yte).mean())
            h = acc_torch(model, xc, yte)
            base.append(b)
            hard.append(h)
            rows.append({"corruption": name, "level": lv,
                         "baseline_acc": round(b, 4), "hardened_acc": round(h, 4),
                         "gain": round(h - b, 4)})
        ax.plot(levels, base, marker="o", label="baseline")
        ax.plot(levels, hard, marker="s", label="hardened")
        ax.set_title(name, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy (10,000 test images)")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(RES / "task5_hardening_curves.png", dpi=150)

    df = pd.DataFrame(rows)
    df.to_csv(RES / "task5_hardening_comparison.csv", index=False)
    print("\n=== baseline vs hardened (full 10,000-image test set) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
