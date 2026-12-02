# Lab 8: Quantization and export

import os, copy, time, json, platform, warnings
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
warnings.filterwarnings("ignore")

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| training on", device)

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.286,), (0.353,))])
train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=tf)
test_ds = datasets.FashionMNIST("./data", train=False, download=True, transform=tf)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=1000)

class CNN(nn.Module):
    def __init__(self, c1=32, c2=64, c3=128, h=800):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.fc1 = nn.Linear(c3 * 9, h)
        self.relu4 = nn.ReLU()
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(h, 10)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = F.max_pool2d(self.relu1(self.conv1(x)), 2)
        x = F.max_pool2d(self.relu2(self.conv2(x)), 2)
        x = F.max_pool2d(self.relu3(self.conv3(x)), 2)
        x = torch.flatten(x, 1)
        x = self.drop(self.relu4(self.fc1(x)))
        x = self.fc2(x)
        return self.dequant(x)

def n_params(model):
    return sum(p.numel() for p in model.parameters())

@torch.no_grad()
def evaluate(model, dev="cpu"):
    model.eval()
    correct = 0
    for x, y in test_loader:
        pred = model(x.to(dev)).argmax(1)
        correct += (pred == y.to(dev)).sum().item()
    return correct / len(test_ds)

def train(model, epochs, lr=1e-3, teacher=None, T=4, alpha=0.5):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = F.cross_entropy(out, y)
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(x)
                kl = F.kl_div(F.log_softmax(out / T, 1), F.softmax(t_out / T, 1), reduction="batchmean")
                loss = alpha * loss + (1 - alpha) * T * T * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {epoch+1}/{epochs}  accuracy {evaluate(model, device):.4f}")
    model.cpu().eval()
    return model

def size_mb(model):
    torch.save(model.state_dict(), "tmp.pt")
    size = os.path.getsize("tmp.pt") / 1e6
    os.remove("tmp.pt")
    return size

@torch.no_grad()
def time_ms(run, n=100):
    for _ in range(10):
        run()
    times = []
    for _ in range(n):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1000)
    return times

def latency(model):
    """Median time (ms) for one image, 1 CPU thread."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    x = torch.randn(1, 1, 28, 28)
    result = float(np.median(time_ms(lambda: model(x), 300)))
    torch.set_num_threads(old)
    return result

EPOCHS = 10
FT_EPOCHS = 3

baseline = CNN()
if os.path.exists("baseline.pt"):
    baseline.load_state_dict(torch.load("baseline.pt", map_location="cpu"))
    baseline.eval()
else:
    train(baseline, EPOCHS)
    torch.save(baseline.state_dict(), "baseline.pt")
print("baseline:", evaluate(baseline), n_params(baseline))

def prune_half(model):
    keep = []
    for conv in [model.conv1, model.conv2, model.conv3]:
        norms = conv.weight.detach().flatten(1).norm(dim=1)
        best = norms.argsort(descending=True)[:len(norms) // 2]
        keep.append(best.sort().values)
    k1, k2, k3 = keep
    small = CNN(16, 32, 64, 800)
    with torch.no_grad():
        small.conv1.weight.copy_(model.conv1.weight[k1])
        small.conv1.bias.copy_(model.conv1.bias[k1])
        small.conv2.weight.copy_(model.conv2.weight[k2][:, k1])
        small.conv2.bias.copy_(model.conv2.bias[k2])
        small.conv3.weight.copy_(model.conv3.weight[k3][:, k2])
        small.conv3.bias.copy_(model.conv3.bias[k3])
        fc = model.fc1.weight.view(800, 128, 9)[:, k3, :]
        small.fc1.weight.copy_(fc.reshape(800, -1))
        small.fc1.bias.copy_(model.fc1.bias)
        small.fc2.load_state_dict(model.fc2.state_dict())
    return small

if os.path.exists("pruned.pt"):
    pruned = CNN(16, 32, 64, 800)
    pruned.load_state_dict(torch.load("pruned.pt", map_location="cpu"))
    pruned.eval()
else:
    pruned = train(prune_half(baseline), FT_EPOCHS, lr=5e-4)
    torch.save(pruned.state_dict(), "pruned.pt")
print("pruned:", evaluate(pruned), n_params(pruned))

torch.manual_seed(1)
distilled = CNN(8, 16, 32, 320)
if os.path.exists("distilled.pt"):
    distilled.load_state_dict(torch.load("distilled.pt", map_location="cpu"))
    distilled.eval()
else:
    teacher = copy.deepcopy(baseline).to(device).eval()
    train(distilled, EPOCHS, teacher=teacher)
    torch.save(distilled.state_dict(), "distilled.pt")
print("distilled:", evaluate(distilled), n_params(distilled))

## Task 1: Manual quantization of one weight tensor (`conv2.weight`)


def quantize(W, bits, per_channel=False):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        biggest = W.abs().flatten(1).max(dim=1).values
        scale = (biggest / qmax).view(-1, *[1] * (W.dim() - 1))
    else:
        scale = W.abs().max() / qmax
    scale = scale.clamp(min=1e-12)
    q = torch.clamp(torch.round(W / scale), -qmax, qmax).to(torch.int8)
    W_back = q.float() * scale
    return q, W_back

W = baseline.conv2.weight.detach()
print("tensor shape:", tuple(W.shape))
manual = []
for bits in [8, 4, 2]:
    for per_channel in [False, True]:
        q, W_back = quantize(W, bits, per_channel)
        mse = ((W - W_back) ** 2).mean().item()
        name = "per-channel" if per_channel else "per-tensor"
        m = copy.deepcopy(baseline)
        with torch.no_grad():
            for layer in [m.conv1, m.conv2, m.conv3, m.fc1, m.fc2]:
                layer.weight.copy_(quantize(layer.weight, bits, per_channel)[1])
        acc = evaluate(m)
        manual.append({"bits": bits, "scaling": name, "mse": mse,
                       "levels_used": len(q.unique()), "accuracy_all_weights": acc})
        print(f"{bits}-bit {name:12s} MSE {mse:.3e}  levels used {len(q.unique()):3d}  accuracy (all weights) {acc:.4f}")

plt.figure(figsize=(6, 4))
for name in ["per-tensor", "per-channel"]:
    rows = [r for r in manual if r["scaling"] == name]
    plt.semilogy([r["bits"] for r in rows], [r["mse"] for r in rows], "o-", label=name)
plt.xticks([2, 4, 8]); plt.xlabel("bits"); plt.ylabel("MSE (log scale)")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("manual_mse.png", dpi=150, bbox_inches="tight"); plt.show()

## Task 2: Post-training dynamic quantization


machine = platform.machine().lower()
BACKEND = "fbgemm" if machine in ("x86_64", "amd64") else "qnnpack"
torch.backends.quantized.engine = BACKEND
print("machine:", machine, "| backend:", BACKEND)

def dynamic_quant(model):
    m = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)

dyn = dynamic_quant(baseline)
print(f"dynamic: accuracy {evaluate(dyn):.4f}  size {size_mb(dyn):.2f} MB  latency {latency(dyn):.3f} ms")

"""## Task 3: Static quantization (calibration on 500 random training images)"""

rng = np.random.default_rng(0)
calib_idx = rng.choice(len(train_ds), 500, replace=False)
calib_loader = DataLoader(Subset(train_ds, calib_idx.tolist()), batch_size=50)
labels = train_ds.targets[calib_idx.tolist()]
print("calibration images per class:", torch.bincount(labels, minlength=10).tolist())

def static_quant(model, loader=calib_loader):
    m = copy.deepcopy(model).cpu().eval()
    torch.ao.quantization.fuse_modules(m, [["conv1", "relu1"], ["conv2", "relu2"],
                                           ["conv3", "relu3"], ["fc1", "relu4"]], inplace=True)
    m.qconfig = torch.ao.quantization.get_default_qconfig(BACKEND)
    torch.ao.quantization.prepare(m, inplace=True)
    with torch.no_grad():
        for x, _ in loader:
            m(x)
    torch.ao.quantization.convert(m, inplace=True)
    return m

stat = static_quant(baseline)
print(f"static: accuracy {evaluate(stat):.4f}  size {size_mb(stat):.2f} MB  latency {latency(stat):.3f} ms")

fake = torch.randn(500, 1, 28, 28) * 0.1
bad_loader = [(fake[i:i+50], None) for i in range(0, 500, 50)]
bad = static_quant(baseline, bad_loader)
calib_real, calib_noise = evaluate(stat), evaluate(bad)
print(f"calibrated with real images: {calib_real:.4f}")
print(f"calibrated with noise      : {calib_noise:.4f}")

"""## Task 4: Export to ONNX and check the outputs"""

import onnx, onnxruntime as ort

dummy = torch.randn(1, 1, 28, 28)
torch.onnx.export(baseline.eval(), (dummy,), "baseline.onnx",
                  input_names=["input"], output_names=["output"],
                  dynamic_shapes=({0: torch.export.Dim("batch")},),
                  dynamo=True, external_data=False)
onnx.checker.check_model(onnx.load("baseline.onnx"))

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession("baseline.onnx", options, providers=["CPUExecutionProvider"])

max_diff, correct = 0.0, 0
with torch.no_grad():
    for x, y in test_loader:
        torch_out = baseline(x).numpy()
        onnx_out = session.run(None, {"input": x.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(torch_out - onnx_out).max()))
        correct += int((onnx_out.argmax(1) == y.numpy()).sum())
onnx_acc = correct / len(test_ds)
print(f"max difference: {max_diff:.2e}  ->  {'PASS' if max_diff < 1e-4 else 'FAIL'} (limit 1e-4)")
print(f"ONNX accuracy: {onnx_acc:.4f}  size: {os.path.getsize('baseline.onnx')/1e6:.2f} MB")

one = dummy.numpy()
onnx_lat = float(np.median(time_ms(lambda: session.run(None, {"input": one}), 300)))
print(f"ONNX Runtime latency: {onnx_lat:.3f} ms   (PyTorch: {latency(baseline):.3f} ms)")

"""## Task 5: Combine and compare all variants"""

variants = {
    "baseline": baseline,
    "pruned": pruned,
    "distilled": distilled,
    "dynamic quant": dyn,
    "static quant": stat,
    "pruned + quant": static_quant(pruned),
    "distilled + quant": static_quant(distilled),
}

torch.set_num_threads(1)
x = torch.randn(1, 1, 28, 28)
times = {name: [] for name in variants}
for round_ in range(5):
    for name, m in variants.items():
        times[name] += time_ms(lambda: m(x), 100)

table = []
for name, m in variants.items():
    table.append({"variant": name, "accuracy": evaluate(m), "size_mb": size_mb(m),
                  "latency_ms": float(np.median(times[name]))})

print(f"{'variant':20s}{'accuracy':>10s}{'size MB':>10s}{'latency ms':>12s}")
for r in table:
    print(f"{r['variant']:20s}{r['accuracy']:10.4f}{r['size_mb']:10.2f}{r['latency_ms']:12.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
markers = ["o", "s", "^", "D", "v", "P", "X"]
for ax, key, label in [(axes[0], "latency_ms", "latency (ms)"), (axes[1], "size_mb", "size (MB)")]:
    for r, mk in zip(table, markers):
        ax.scatter(r[key], r["accuracy"], marker=mk, s=80, label=r["variant"])
    ax.set_xlabel(label); ax.grid(alpha=0.3)
axes[0].set_ylabel("test accuracy")
axes[1].legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig("variants.png", dpi=150); plt.show()


results = {"torch": torch.__version__, "machine": machine, "backend": BACKEND, "train_device": device,
           "manual": manual, "calibration": {"real": calib_real, "noise": calib_noise},
           "onnx": {"max_diff": max_diff, "accuracy": onnx_acc, "latency_ms": onnx_lat,
                    "size_mb": os.path.getsize("baseline.onnx") / 1e6},
           "variants": table}
with open("lab8_results.json", "w") as f:
    json.dump(results, f, indent=2)

try:
    from google.colab import files
    for name in ["lab8_results.json", "manual_mse.png", "variants.png"]:
        files.download(name)
except ImportError:
    print("Files are saved in the current folder.")
