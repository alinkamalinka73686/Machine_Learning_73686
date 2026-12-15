# Lab 9: Benchmarking and acceleration concepts

Machine: Intel Core i5-13420H (4 P-cores + 4 E-cores, 12 logical threads), Windows, Python 3.11.9, PyTorch 2.14.1+cpu. PyTorch used 8 intra-op threads by default unless stated otherwise. All results are specific to this laptop and to the runs described below.

## 1. Benchmark protocol (written before measuring)

| Item | Setting |
|---|---|
| Workload | Single-sample inference (batch = 1, input 1x1x28x28) of the Fashion-MNIST CNN, eval mode, `torch.inference_mode()` |
| Metrics | Latency percentiles (p50, p95, p99) and throughput (samples/s) |
| Warm-up | 10 untimed calls |
| Repetitions | 100 timed calls per measurement |
| Seed | 42 (`torch.manual_seed`, `np.random.seed`) |
| Timer | `time.perf_counter()`, one call timed individually |
| Controlled conditions | Other applications closed, laptop plugged in |
| Recorded environment | CPU model, OS, Python/PyTorch versions, thread count (stored in the result JSON files) |
| Reporting | Percentiles and spread, not a single run; the cold-start call is recorded separately from the warm-up |
| Known limitations | Windows scheduler noise, hybrid P/E cores, possible frequency scaling and thermal effects; results may vary between runs |

## 2. Single-sample latency

![Latency histogram](results/latency_hist.png)

| Statistic | Value |
|---|---|
| p50 | 0.332 ms |
| p95 | 0.716 ms |
| p99 | 0.770 ms |
| mean ± std | 0.394 ± 0.135 ms |
| min / max | 0.299 / 0.927 ms |
| Cold start (first call, no warm-up) | 36.06 ms (about 109x the p50) |

Cold-start effect: the very first call is two orders of magnitude slower than steady state. Likely causes are one-time initialisation (thread pool creation, memory allocation, first-touch of weights, lazy kernel setup). After the 10 warm-up calls the effect is gone: the median of the first 10 timed calls (0.322 ms) and of the remaining 90 (0.336 ms) are practically equal, so 10 warm-up calls were enough. The slower tail (0.5 to 0.9 ms) appears in short bursts, which suggests OS scheduling or frequency changes rather than the model itself; this was not isolated with a separate measurement.

## 3. Throughput vs batch size

![Throughput vs batch size](results/throughput_vs_batch.png)

The experiment was run twice (same protocol):

| Batch | Run A (samples/s) | Run B (samples/s) |
|---|---|---|
| 1 | 3116 | 2973 |
| 2 | 2643 | 2358 |
| 4 | 3974 | 3442 |
| 8 | 5461 | 5285 |
| 16 | 6563 | 5069 |
| 32 | 5210 | 5160 |
| 64 | 5447 | 5503 |
| 128 | 5429 | 5623 |

Throughput rises until batch 8 to 16 and then stays around 5000 to 5600 samples/s. The script's plateau rule (a doubling that gains less than 10% counts as no improvement) reported batch 16 in run A and batch 8 in run B. The position of the peak differs between runs (batch 16 in A, batch 128 in B), and the differences beyond batch 8 are within the run-to-run variation (throughput std was roughly 300 to 700 samples/s), so the honest conclusion is: no reliable improvement beyond batch 8 to 16. Batch 2 is slower than batch 1 in both runs, so that effect is reproducible; a possible explanation is that small batches add per-call overhead (a different kernel path) without enough work to amortise it. This explanation was not tested. Beyond the plateau the cores are already kept busy, so larger batches only increase latency per call.

## 4. CPU thread scaling

![Thread scaling](results/thread_scaling.png)

| Threads | Batch 1 median (ms) | Speedup | Batch 64 median (ms) | Speedup |
|---|---|---|---|---|
| 1 | 0.777 | 1.00 | 45.97 | 1.00 |
| 2 | 0.695 | 1.12 | 21.25 | 2.16 |
| 4 | 0.403 | 1.93 | 15.21 | 3.02 |
| 8 | 0.335 | 2.32 | 11.33 | 4.06 |
| 12 (max) | 0.642 | 1.21 | 9.57 | 4.80 |

Scaling is clearly below the ideal linear speedup. For batch 1 the work per call (about 0.3 ms) is so small that thread synchronisation overhead dominates; the best result is 2.3x at 8 threads, and 12 threads is slower than 8 (oversubscription of the 8 physical cores, with 4 slower E-cores). For batch 64 there is more work to share, so scaling is better (4.8x at 12 threads, 40% efficiency), but it is still far from 12x, which is expected because the 4 E-cores are slower than the P-cores and memory bandwidth is shared. The 2-thread value for batch 64 (efficiency 1.08) is slightly super-linear, probably because of cache effects or measurement noise.

## 5. Roofline-style experiment

![Roofline](results/roofline.png)

Published peaks used (theoretical, FP32): **806.4 GFLOP/s** (4 P-cores at 4.6 GHz with 32 FLOP/cycle plus 4 E-cores at 3.4 GHz with 16 FLOP/cycle, AVX2 FMA) and **83.2 GB/s** memory bandwidth (DDR5-5200, dual channel, as listed on Intel ARK). Ridge point = 806.4 / 83.2 = 9.69 FLOP/byte. Sources: Intel product page for the i5-13420H (https://www.intel.com/content/www/us/en/products/sku/232173/x/specifications.html), which lists memory support up to DDR5-5200 MT/s. Bandwidth = 2 channels x 8 bytes x 5200 MT/s = 83.2 GB/s (the third-party site eatyourbytes.com lists the same value). The 806.4 GFLOP/s peak is my own calculation from core counts and maximum clocks, assuming AVX2 FMA throughput of 32 FLOP/cycle per P-core and 16 FLOP/cycle per E-core, not a number published by Intel.

| Workload | Time | Achieved | % of peak | Arithmetic intensity | Class |
|---|---|---|---|---|---|
| matmul n=128 | 0.029 ms | 146.9 GFLOP/s | 18.2% | 21.3 | compute-bound |
| matmul n=256 | 0.099 ms | 340.5 GFLOP/s | 42.2% | 42.7 | compute-bound |
| matmul n=512 | 0.715 ms | 375.3 GFLOP/s | 46.5% | 85.3 | compute-bound |
| matmul n=1024 | 6.326 ms | 339.5 GFLOP/s | 42.1% | 170.7 | compute-bound |
| matmul n=2048 | 63.512 ms | 270.5 GFLOP/s | 33.5% | 341.3 | compute-bound |
| add N=2^20 | 0.124 ms | 101.3 GB/s | 121.8% | 0.083 | memory-bound |
| add N=2^22 | 1.181 ms | 42.6 GB/s | 51.2% | 0.083 | memory-bound |
| add N=2^24 | 4.707 ms | 42.8 GB/s | 51.4% | 0.083 | memory-bound |
| add N=2^25 | 9.580 ms | 42.0 GB/s | 50.5% | 0.083 | memory-bound |

Classification: all matrix multiplications have arithmetic intensity above the ridge point, so they are compute-bound; the element-wise add has an intensity of 1/12 FLOP/byte, far below the ridge point, so it is memory-bound. The matmuls reach only 18% to 47% of the theoretical peak, which is plausible because the peak assumes all cores at maximum turbo frequency and perfect FMA utilisation; the small size (n=128) is also dominated by overhead. The drop at n=2048 may be due to power or thermal limits or cache effects; this was not measured.

The add at N=2^20 shows 121.8% of peak bandwidth. That is not a measurement error: the three arrays (12 MB) fit in the CPU cache, so the benchmark measured cache bandwidth, not DRAM. For the larger sizes (arrays well beyond the cache) the sustained bandwidth is about 42 GB/s, roughly half of the theoretical DRAM peak, which is typical for a single-process streaming kernel.

## 6. Energy and carbon (CodeCarbon)

| | Duration | Energy | CO2 |
|---|---|---|---|
| Training (1 epoch, batch 128) | 29.1 s | 0.000252 kWh (0.252 Wh) | 0.149 g |
| Inference (20,000 calls) | 8.1 s | 0.0000765 kWh (0.0765 Wh) | 0.045 g |

Energy per inference call is about 0.0138 J; one training run corresponds to roughly 66,000 inference calls. Tracked region: Poland (grid carbon intensity from CodeCarbon's data), CPU-only, no GPU.

These are estimates, not measurements, because: CodeCarbon does not read a wall-power meter; CPU power (about 16 to 21 W) is modelled from the CPU type and utilisation, and RAM power is a fixed assumption (10 W); the carbon intensity is an average value for the country and not the real-time mix; background processes on the laptop are included in the measurement; and the tracker itself adds overhead (the CSV reports a longer duration than the JSON for the inference run). Only one training and one inference run were measured, so no variance is available.

## 7. PyTorch vs ONNX Runtime

![PyTorch vs ONNX Runtime](results/pytorch_vs_onnx.png)

Same protocol for both: single sample, 8 threads, 10 warm-up calls, 100 timed calls per run, 10 independent runs per runtime. The ONNX model was exported from the same PyTorch model; the maximum absolute output difference is 4.5e-08, so both compute the same function.

| Runtime | p50 (mean of 10 run medians ± std) | Range of run medians |
|---|---|---|
| PyTorch, all 10 runs | 0.708 ± 0.723 ms | 0.331 to 2.137 ms |
| PyTorch, excluding first 2 runs (**post-hoc**) | 0.365 ± 0.025 ms | 0.331 to 0.406 ms |
| ONNX Runtime | 0.129 ± 0.002 ms | 0.124 to 0.132 ms |

PyTorch run medians: 2.137, 2.019, 0.339, 0.349, 0.331, 0.384, 0.378, 0.369, 0.367, 0.406 ms.

Does the difference exceed run-to-run variation?

- **All 10 runs: no, not by the pre-set criterion** (difference 0.579 ms, 5.5x, versus a PyTorch std of 0.723 ms). The ranges of the two runtimes do not overlap, but the PyTorch spread is dominated by two slow runs at the start of the session.
- **Excluding the first 2 runs: yes** (difference 0.237 ms, 2.8x, about 9 times the PyTorch std of 0.025 ms). This exclusion was decided after looking at the data, so it is shown as a labelled secondary analysis and not as the main result. The slow start is possibly the CPU not yet at full speed, but this was not verified.

Conclusion: ONNX Runtime was faster than PyTorch in every one of the 10 runs and also much more stable. The size of the speedup depends on the analysis: 2.8x on the steady-state runs, 5.5x if the two slow runs are included. A first version of this experiment, which interleaved PyTorch and ONNX runs, gave 1.25 ms for PyTorch (7.8x), so the absolute factor is sensitive to measurement order and system state and should not be quoted as exact. This is a single-sample, small-model result on one machine.

## 8. Limitations

- One machine, hybrid CPU, Windows, no control over frequency scaling or background services.
- Latency distributions have bursts of slower calls; more sessions at different times would be needed for a firm conclusion.
- Results of Tasks 3 and 7 changed between repeated runs, which shows the level of run-to-run noise; conclusions are therefore stated as ranges.
- Peak FLOP/s and bandwidth are theoretical values from specifications, not measured ceilings.
- Energy and carbon values are model-based estimates (see Section 6).
