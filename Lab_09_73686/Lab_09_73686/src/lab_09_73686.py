import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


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


torch.manual_seed(42)
np.random.seed(42)
model = CNN().eval()
x = torch.randn(1, 1, 28, 28)

with torch.inference_mode():
    t0 = time.perf_counter()
    model(x)
    cold_ms = (time.perf_counter() - t0) * 1000

    for _ in range(10):
        model(x)

    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)

p50, p95, p99 = np.percentile(times, [50, 95, 99])

print("threads:", torch.get_num_threads())
print(f"cold start: {cold_ms:.3f} ms ({cold_ms / p50:.1f}x p50)")
print(f"p50: {p50:.3f} ms")
print(f"p95: {p95:.3f} ms")
print(f"p99: {p99:.3f} ms")
print(f"mean: {np.mean(times):.3f} ms")
