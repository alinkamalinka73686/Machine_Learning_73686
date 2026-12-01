import time, os, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.286,), (0.353,))])
train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=tf)
test_ds = datasets.FashionMNIST("./data", train=False, download=True, transform=tf)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=1000)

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


def n_params(m):
    return sum(p.numel() for p in m.parameters())

def n_nonzero(m):
    return sum((p != 0).sum().item() for p in m.parameters())

@torch.no_grad()
def evaluate(m):
    m.eval().to(device)
    ok = 0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        ok += (m(x).argmax(1) == y).sum().item()
    return ok / len(test_ds)

def apply_masks(m, masks):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in masks:
                p.mul_(masks[n].to(p.device))

def train(m, epochs, lr=1e-3, masks=None, verbose=True):
    m.to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for ep in range(epochs):
        m.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(m(x), y).backward()
            opt.step()
            if masks:
                apply_masks(m, masks)
        if verbose:
            print(f"epoch {ep+1}/{epochs} acc {evaluate(m):.4f}")
    return m

def size_mb(m):
    torch.save(m.state_dict(), "tmp.pt")
    s = os.path.getsize("tmp.pt") / 1e6
    os.remove("tmp.pt")
    return s

@torch.no_grad()
def latency(m, bs=1, runs=200):
    torch.set_num_threads(1)
    m = copy.deepcopy(m).cpu().eval()
    x = torch.randn(bs, 1, 28, 28)
    for _ in range(30):
        m(x)
    t = []
    for _ in range(runs):
        a = time.perf_counter()
        m(x)
        t.append((time.perf_counter() - a) * 1000)
    return float(np.median(t))

def macs(m):
    pos = {"conv1": 28 * 28, "conv2": 14 * 14, "conv3": 7 * 7}
    total = 0
    for n, mod in m.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            total += (mod.weight != 0).sum().item() * pos.get(n, 1)
    return total

baseline = CNN()
print("params:", n_params(baseline))
train(baseline, 10)
torch.save(baseline.state_dict(), "baseline.pt")

res = {}
res["baseline"] = dict(acc=evaluate(baseline), params=n_params(baseline),
                       size=size_mb(baseline),
                       lat1=latency(baseline, 1), lat128=latency(baseline, 128, 30))
print(res["baseline"])

def weight_names(m):
    return [n for n, p in m.named_parameters() if n.endswith("weight")]

def make_masks(m, s, mode):
    ps = dict(m.named_parameters())
    names = weight_names(m)
    masks = {}
    if s == 0:
        return {n: torch.ones_like(ps[n]) for n in names}
    if mode == "global":
        allw = torch.cat([ps[n].detach().abs().flatten() for n in names])
        thr = allw.kthvalue(int(s * allw.numel())).values
        for n in names:
            masks[n] = (ps[n].detach().abs() > thr).float()
    else:
        for n in names:
            w = ps[n].detach().abs()
            thr = w.flatten().kthvalue(max(1, int(s * w.numel()))).values
            masks[n] = (w > thr).float()
    return masks

def real_sparsity(m):
    ws = [p for n, p in m.named_parameters() if n.endswith("weight")]
    z = sum((p == 0).sum().item() for p in ws)
    return z / sum(p.numel() for p in ws)

sparsities = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
pruned = {}
curve = {"global": [], "layer": []}

for mode in ["global", "layer"]:
    for s in sparsities:
        m = copy.deepcopy(baseline)
        masks = make_masks(m, s, mode)
        apply_masks(m, masks)
        before = evaluate(m)
        train(m, 3, lr=5e-4, masks=masks, verbose=False)
        after = evaluate(m)
        pruned[(mode, s)] = m
        curve[mode].append(after)
        print(f"{mode:6s} s={s:.2f} real={real_sparsity(m):.3f} "
              f"before_ft={before:.4f} after_ft={after:.4f}")

conv_names = ["conv1", "conv2", "conv3"]

def filter_masks(m, frac):
    masks = {}
    for n in conv_names:
        conv = getattr(m, n)
        norms = conv.weight.detach().flatten(1).norm(dim=1)
        k = int(frac * len(norms))
        wm = torch.ones_like(conv.weight)
        bm = torch.ones_like(conv.bias)
        if k > 0:
            drop = norms.argsort()[:k]
            wm[drop] = 0
            bm[drop] = 0
        masks[n + ".weight"] = wm
        masks[n + ".bias"] = bm
    return masks

def shrink(m):
    m = copy.deepcopy(m).cpu()
    k1, k2, k3 = [(getattr(m, n).weight.detach().flatten(1).abs().sum(1) > 0).nonzero().flatten()
                  for n in conv_names]
    new = CNN(len(k1), len(k2), len(k3), 800)
    with torch.no_grad():
        new.conv1.weight.copy_(m.conv1.weight[k1]);                new.conv1.bias.copy_(m.conv1.bias[k1])
        new.conv2.weight.copy_(m.conv2.weight[k2][:, k1]);         new.conv2.bias.copy_(m.conv2.bias[k2])
        new.conv3.weight.copy_(m.conv3.weight[k3][:, k2]);         new.conv3.bias.copy_(m.conv3.bias[k3])
        w = m.fc1.weight.view(800, 128, 9)[:, k3, :].reshape(800, -1)
        new.fc1.weight.copy_(w);                                   new.fc1.bias.copy_(m.fc1.bias)
        new.fc2.weight.copy_(m.fc2.weight);                        new.fc2.bias.copy_(m.fc2.bias)
    return new

fracs = [0.10, 0.25, 0.50]
struct_acc, struct_models, shrunk_models = [], {}, {}

for f in fracs:
    m = copy.deepcopy(baseline)
    masks = filter_masks(m, f)
    apply_masks(m, masks)
    before = evaluate(m)
    train(m, 3, lr=5e-4, masks=masks, verbose=False)
    after = evaluate(m)
    small = shrink(m)
    struct_acc.append(after)
    struct_models[f] = m
    shrunk_models[f] = small
    print(f"filters removed {f:.2f} before_ft={before:.4f} after_ft={after:.4f} "
          f"shrunk_acc={evaluate(small):.4f} shrunk_params={n_params(small)}")

plt.figure(figsize=(7, 4))
plt.plot(sparsities, curve["global"], "o-", label="unstructured, global")
plt.plot(sparsities, curve["layer"], "s-", label="unstructured, layer-wise")
plt.plot(fracs, struct_acc, "^-", label="structured (fraction of filters removed)")
plt.axhline(res["baseline"]["acc"], color="gray", ls="--", label="baseline")
plt.xlabel("sparsity / fraction removed")
plt.ylabel("test accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("sparsity_curve.png", dpi=150)
plt.show()

def sparse_size_mb(m):
    d = {}
    for n, p in m.named_parameters():
        p = p.detach().cpu()
        if n.endswith("weight"):
            c = p.flatten(1).to_sparse_csr()
            d[n] = (c.crow_indices().int(), c.col_indices().int(), c.values())
        else:
            d[n] = p
    torch.save(d, "tmp_s.pt")
    s = os.path.getsize("tmp_s.pt") / 1e6
    os.remove("tmp_s.pt")
    return s

print(f"baseline dense: {size_mb(baseline):.2f} MB")
for mode in ["global", "layer"]:
    for s in sparsities:
        m = pruned[(mode, s)]
        print(f"{mode:6s} s={s:.2f}  dense={size_mb(m):.2f} MB  sparse={sparse_size_mb(m):.2f} MB")

cands = {
    "baseline": baseline,
    "global 90% masked": pruned[("global", 0.9)],
    "layer 90% masked": pruned[("layer", 0.9)],
    "structured 50% masked": struct_models[0.5],
    "structured 50% shrunk": shrunk_models[0.5],
}
for name, m in cands.items():
    print(f"{name:26s} bs1={latency(m,1):.3f}  bs128={latency(m,128,30):.2f}")

w = pruned[("global", 0.95)].fc1.weight.detach().cpu()
x = torch.randn(1152, 1)
ws = w.to_sparse_csr()
print("fc1 sparsity:", (w == 0).float().mean().item())

def tm(f, n=300):
    for _ in range(20): f()
    t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append((time.perf_counter() - a) * 1000)
    return float(np.median(t))

print("dense :", tm(lambda: w @ x), "ms")
try:
    print("sparse:", tm(lambda: ws @ x), "ms")
except Exception as e:
    print("sparse matmul failed:", e)

def distill(student, epochs=10, T=4, alpha=0.5):
    teacher = copy.deepcopy(baseline).to(device).eval()
    student.to(device)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    for ep in range(epochs):
        student.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t = teacher(x)
            s = student(x)
            ce = F.cross_entropy(s, y)
            kl = F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="batchmean")
            loss = alpha * ce + (1 - alpha) * T * T * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {ep+1}/{epochs} acc {evaluate(student):.4f}")
    return student

torch.manual_seed(1)
plain = CNN(8, 16, 32, 320)
print("student params:", n_params(plain))
print("--- without teacher ---")
train(plain, 10)

torch.manual_seed(1)
distilled = CNN(8, 16, 32, 320)
print("--- with teacher (T=4, alpha=0.5) ---")
distill(distilled, 10, T=4, alpha=0.5)

for name, m in [("plain student", plain), ("distilled student", distilled)]:
    print(f"{name}: acc={evaluate(m):.4f} params={n_params(m)} size={size_mb(m):.2f}MB "
          f"lat1={latency(m,1):.3f}ms lat128={latency(m,128,30):.2f}ms")

rows = [
    ("baseline", baseline, False),
    ("global 90%", pruned[("global", 0.9)], True),
    ("layer-wise 90%", pruned[("layer", 0.9)], True),
    ("structured 50% (shrunk)", shrunk_models[0.5], False),
    ("student plain", plain, False),
    ("student distilled", distilled, False),
]
base_macs = macs(baseline)
print(f"{'model':26s}{'acc':>7s}{'nonzero':>10s}{'disk MB':>9s}{'lat1 ms':>9s}{'MACs rel':>10s}")
for name, m, sp in rows:
    disk = sparse_size_mb(m) if sp else size_mb(m)
    print(f"{name:26s}{evaluate(m):7.4f}{n_nonzero(m):10d}{disk:9.2f}"
          f"{latency(m,1):9.3f}{macs(m)/base_macs:10.2f}")

for s in [0.5, 0.75, 0.9, 0.95]:
    w = pruned[("global", s)].fc1.weight.detach().cpu()
    ws = w.to_sparse_csr()
    print(s, round((w == 0).float().mean().item(), 3),
          "dense", round(tm(lambda: w @ x), 3),
          "sparse", round(tm(lambda: ws @ x), 3))
