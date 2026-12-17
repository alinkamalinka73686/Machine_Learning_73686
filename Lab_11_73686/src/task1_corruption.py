import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

torch.manual_seed(0)
np.random.seed(0)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RES_DIR = os.path.join(ROOT, "results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def get_loaders(batch=128):
    tf = transforms.ToTensor()
    train = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    return (DataLoader(train, batch_size=batch, shuffle=True),
            DataLoader(test, batch_size=1000, shuffle=False))


def train_model(model, loader, epochs=3):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for ep in range(epochs):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        print(f"epoch {ep + 1}/{epochs} done")
    return model


@torch.no_grad()
def accuracy(model, loader, corrupt=None):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        if corrupt is not None:
            x = corrupt(x)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def gaussian_noise(sigma):
    def f(x):
        return (x + sigma * torch.randn_like(x)).clamp(0, 1)
    return f


def gaussian_blur(radius):
    def f(x):
        if radius == 0:
            return x
        k = 2 * radius + 1
        ax = torch.arange(k, dtype=torch.float32, device=x.device) - radius
        g = torch.exp(-(ax ** 2) / (2 * radius ** 2))
        g = g / g.sum()
        kernel = (g[:, None] * g[None, :])[None, None]
        return F.conv2d(x, kernel, padding=radius)
    return f


def brightness(factor):
    def f(x):
        return (x * factor).clamp(0, 1)
    return f


if __name__ == "__main__":
    os.makedirs(RES_DIR, exist_ok=True)
    train_loader, test_loader = get_loaders()

    model = CNN().to(DEVICE)
    model = train_model(model, train_loader, epochs=3)
    torch.save(model.state_dict(), os.path.join(RES_DIR, "mnist_cnn.pt"))

    experiments = {
        "Gaussian noise (sigma)": ([0, 0.05, 0.1, 0.2], gaussian_noise),
        "Blur (radius)": ([0, 1, 2], gaussian_blur),
        "Brightness (factor)": ([0.5, 0.75, 1.0, 1.25, 1.5], brightness),
    }

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, (levels, make)) in zip(axes, experiments.items()):
        accs = []
        for lv in levels:
            acc = accuracy(model, test_loader, make(lv))
            accs.append(acc)
            rows.append({"corruption": name, "level": lv, "accuracy": round(acc, 4)})
            print(f"{name} = {lv}: acc = {acc:.4f}")
        ax.plot(levels, accs, marker="o")
        ax.set_xlabel(name)
        ax.set_ylabel("Test accuracy")
        ax.set_title(name)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "task1_robustness_curves.png"), dpi=150)
    pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, "task1_corruption_results.csv"), index=False)
    print("Saved: results/task1_robustness_curves.png and task1_corruption_results.csv")