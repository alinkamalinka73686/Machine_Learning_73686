# Benchmark Protocol

- Workload: single-sample inference, Fashion-MNIST CNN
- Metrics: latency percentiles (p50, p95, p99) and throughput
- Warm-up: 10 runs
- Repetitions: 100
- Seed: 42
- Controlled conditions: other apps closed, laptop plugged in
- Hardware/software: CPU model Intel Core i5-13420H, OS Windows 11, PyTorch 2.14.1+cpu
- Limitations: results are specific to this machine and may vary between runs
