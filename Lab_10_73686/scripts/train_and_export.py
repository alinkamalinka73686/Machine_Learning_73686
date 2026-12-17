"""Train the Fashion-MNIST CNN, export it to ONNX and create all files the service and tests need.

Run once from the Lab_10_73686 folder:   python scripts/train_and_export.py

Creates:
  models/fashion_cnn.onnx        final model artifact (input 1x1x28x28 float32 in [0,1] -> 10 probabilities)
  models/metadata.json           schema, accuracy, threshold, file hash
  models/reference_means.npy     training reference for drift detection (mean pixel intensity per image)
  tests/data/test_1000.npz       the fixed 1000 test images used by the regression test
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
LAB8_ACCURACY = 0.9189
THRESHOLD = round(LAB8_ACCURACY - 0.02, 4)


class CNN(nn.Module):  # same architecture as Lab 7 / 8 / 9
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


class WithSoftmax(nn.Module):
    """The exported model returns probabilities, so the service needs no extra post-processing."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return F.softmax(self.model(x), dim=1)


def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.inference_mode():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    to_tensor = transforms.ToTensor()  # pixels / 255 -> float32 in [0, 1]
    train_ds = datasets.FashionMNIST(args.data_dir, train=True, download=True, transform=to_tensor)
    test_ds = datasets.FashionMNIST(args.data_dir, train=False, download=True, transform=to_tensor)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512)

    model = CNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        print(f"epoch {epoch + 1}/{args.epochs}  test accuracy {evaluate(model, test_loader):.4f}", flush=True)
    model.eval()

    # ---- export to ONNX
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    onnx_path = models_dir / "fashion_cnn.onnx"
    torch.onnx.export(
        WithSoftmax(model), torch.zeros(1, 1, 28, 28), str(onnx_path),
        input_names=["input"], output_names=["probabilities"],
        dynamic_axes={"input": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    # ---- fixed 1000 test images for the regression test (first 1000 images of the test set)
    data_dir = ROOT / "tests" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    images_u8 = test_ds.data[:1000].numpy().astype(np.uint8)
    labels = test_ds.targets[:1000].numpy().astype(np.int64)
    np.savez_compressed(data_dir / "test_1000.npz", images=images_u8, labels=labels)

    # ---- reference distribution for drift detection (mean pixel intensity of 10 000 training images)
    idx = np.random.default_rng(42).choice(len(train_ds), 10000, replace=False)
    reference = (train_ds.data[idx].float() / 255.0).mean(dim=(1, 2)).numpy().astype(np.float32)
    np.save(models_dir / "reference_means.npy", reference)

    # ---- verify the ONNX file: parity with PyTorch and accuracy
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    model.eval()
    sample = (torch.from_numpy(images_u8[:256]).float() / 255.0).unsqueeze(1)
    with torch.inference_mode():
        torch_probs = F.softmax(model(sample), dim=1).numpy()
    onnx_probs = session.run(None, {"input": sample.numpy()})[0]
    max_diff = float(np.abs(torch_probs - onnx_probs).max())

    full_probs = np.concatenate([
        session.run(None, {"input": x.numpy()})[0] for x, _ in test_loader
    ])
    full_acc = float((full_probs.argmax(1) == test_ds.targets.numpy()).mean())
    imgs = (images_u8.astype(np.float32) / 255.0)[:, None, :, :]
    acc_1000 = float((session.run(None, {"input": imgs})[0].argmax(1) == labels).mean())

    metadata = {
        "model": "Fashion-MNIST CNN (Lab 7/8/9 architecture), ONNX",
        "seed": 42,
        "epochs": args.epochs,
        "torch": torch.__version__,
        "input": {"shape": [1, 1, 28, 28], "dtype": "float32", "range": [0.0, 1.0]},
        "output": {"shape": [1, 10], "meaning": "class probabilities (softmax)"},
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 3),
        "max_abs_diff_torch_vs_onnx": max_diff,
        "accuracy_full_test_set": round(full_acc, 4),
        "accuracy_fixed_1000": round(acc_1000, 4),
        "lab8_reference_accuracy": LAB8_ACCURACY,
        "regression_threshold": THRESHOLD,
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps(metadata, indent=2))
    if acc_1000 < THRESHOLD:
        print(f"\nWARNING: accuracy on the fixed 1000 images ({acc_1000:.4f}) is below the "
              f"regression threshold ({THRESHOLD}). Run the script again or train for more epochs.")
    else:
        print(f"\nOK: accuracy on the fixed 1000 images ({acc_1000:.4f}) >= threshold ({THRESHOLD}).")


if __name__ == "__main__":
    main()
