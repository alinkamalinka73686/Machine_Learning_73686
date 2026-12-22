"""Model and training code for the keyword-spotting project model (needs torch).
Data, features and corruptions are in kws_common.py."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kws_common as kc

BATCH = 128


class KWSNet(nn.Module):
    """Small CNN on 40 x 101 log-mel features, about 95k parameters."""

    def __init__(self, n_classes=len(kc.CLASSES), c=32):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, c), block(c, 2 * c), block(2 * c, 4 * c))
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(4 * c, n_classes)

    def forward(self, x):
        x = self.features(x).mean(dim=(2, 3))
        return self.fc(self.drop(x))


def to_input(wav, stats):
    mean, std = stats
    return torch.from_numpy((kc.logmel(wav) - mean) / std)


def predict_probs(model, wav, stats, bs=256):
    """wav: N x 16000 float32 in [-1, 1] -> N x 12 class probabilities (numpy)."""
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(wav), bs):
            out.append(F.softmax(model(to_input(wav[i:i + bs], stats)), dim=1).numpy())
    return np.concatenate(out)


def accuracy(model, x_int16, y, stats):
    probs = predict_probs(model, x_int16.astype(np.float32) / 32768, stats)
    return float((probs.argmax(1) == y).mean())


def train(x_train, y_train, x_val, y_val, stats, epochs, augment=None, seed=kc.SEED):
    """Train a KWSNet. `augment(wav, rng)` is applied to every training batch (waveform level).
    Returns the model with the best validation accuracy."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = KWSNet()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(x_train))
        total = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            wav = x_train[idx].astype(np.float32) / 32768
            if augment is not None:
                wav = augment(wav, rng)
            loss = F.cross_entropy(model(to_input(wav, stats)), torch.from_numpy(y_train[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val_acc = accuracy(model, x_val, y_val, stats)
        print(f"epoch {ep + 1}/{epochs}  train loss {total / len(order):.4f}  val acc {val_acc:.4f}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"best validation accuracy: {best_acc:.4f}")
    return model


def save(model, path, stats):
    torch.save({"state": model.state_dict(), "stats": stats}, path)


def load(path):
    ckpt = torch.load(path, map_location="cpu")
    model = KWSNet()
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, tuple(ckpt["stats"])


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))
