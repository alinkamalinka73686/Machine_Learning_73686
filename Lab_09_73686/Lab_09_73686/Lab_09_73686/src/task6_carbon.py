import time
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from codecarbon import EmissionsTracker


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


SEED = 42
EPOCHS = 1
BATCH = 128
INFERENCE_RUNS = 20000

torch.manual_seed(SEED)
np.random.seed(SEED)

root = Path(__file__).resolve().parent.parent
out = root / "results"
out.mkdir(exist_ok=True)

train_set = datasets.FashionMNIST(
    str(root / "data"), train=True, download=True, transform=transforms.ToTensor()
)
loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)

model = CNN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def train():
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()


def infer():
    model.eval()
    x = torch.randn(1, 1, 28, 28)
    with torch.inference_mode():
        for _ in range(10):
            model(x)
        for _ in range(INFERENCE_RUNS):
            model(x)


def run_tracked(name, fn):
    tracker = EmissionsTracker(
        project_name=name,
        output_dir=str(out),
        output_file=f"{name}_emissions.csv",
        measure_power_secs=1,
        log_level="error",
        save_to_file=True,
    )
    tracker.start()
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    co2_kg = tracker.stop()
    data = tracker.final_emissions_data
    return {
        "name": name,
        "duration_s": elapsed,
        "energy_kwh": float(data.energy_consumed),
        "cpu_energy_kwh": float(data.cpu_energy),
        "ram_energy_kwh": float(data.ram_energy),
        "co2_kg": float(co2_kg),
        "country": data.country_name,
        "cpu_model": data.cpu_model,
    }


train_res = run_tracked("training", train)
infer_res = run_tracked("inference", infer)

energy_per_inference_j = infer_res["energy_kwh"] * 3.6e6 / INFERENCE_RUNS
equivalent_inferences = (
    train_res["energy_kwh"] / infer_res["energy_kwh"] * INFERENCE_RUNS
    if infer_res["energy_kwh"] > 0 else float("nan")
)

print(f"threads: {torch.get_num_threads()}")
print(f"country: {train_res['country']} | cpu: {train_res['cpu_model']}")
print(f"training  ({EPOCHS} epoch): {train_res['duration_s']:8.1f} s | "
      f"{train_res['energy_kwh'] * 1000:10.4f} Wh | "
      f"{train_res['co2_kg'] * 1000:10.4f} g CO2eq")
print(f"inference ({INFERENCE_RUNS} runs): {infer_res['duration_s']:8.1f} s | "
      f"{infer_res['energy_kwh'] * 1000:10.4f} Wh | "
      f"{infer_res['co2_kg'] * 1000:10.4f} g CO2eq")
print(f"energy per single inference: {energy_per_inference_j:.6f} J")
print(f"one training run ~ {equivalent_inferences:,.0f} single-sample inferences")

with open(out / "task6_carbon.json", "w") as f:
    json.dump({
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "inference_runs": INFERENCE_RUNS,
        "training": train_res,
        "inference": infer_res,
        "energy_per_inference_j": energy_per_inference_j,
        "equivalent_inferences_per_training": equivalent_inferences,
    }, f, indent=2)

print("saved:", out / "task6_carbon.json")
