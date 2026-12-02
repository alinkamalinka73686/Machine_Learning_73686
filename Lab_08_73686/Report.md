# Lab 8: Quantization and export

Alina Muradova, 73686

## What I did

In this lab I took the small CNN from Lab 7 (FashionMNIST) and made it smaller and faster in different ways. First I quantized a weight tensor by hand to see what quantization really does. Then I used PyTorch dynamic and static quantization, exported the model to ONNX, and compared seven versions of the model. At the end I added the project baseline model.

All numbers come from one run on a Colab machine (x86_64, backend `fbgemm`, one CPU thread for latency). Latency numbers are small and a bit noisy so I read them as a rough guide and not as exact values.

## 1. Quantizing one weight tensor by hand

I used the weight tensor of `conv2`. For symmetric quantization the scale is `max(abs(W)) / qmax` and the zero-point is 0 (qmax is 127 for 8-bit, 7 for 4-bit and 1 for 2-bit). I rounded the weights to integers, mapped them back to floats, and measured the MSE. I did this with one scale for the whole tensor (per-tensor) and with one scale for each output channel (per-channel).

The last column is a bonus check. I quantized all weights of the model the same way and measured test accuracy (the baseline model has 0.9189).

| Bits | Scaling | MSE (conv2) | Levels used | Accuracy, all weights |
|---|---|---|---|---|
| 8 | per-tensor | 2.23e-06 | 142 | 0.9180 |
| 8 | per-channel | 5.26e-07 | 252 | 0.9184 |
| 4 | per-tensor | 7.38e-04 | 12 | 0.9125 |
| 4 | per-channel | 1.73e-04 | 15 | 0.9165 |
| 2 | per-tensor | 7.67e-03 | 3 | 0.0969 |
| 2 | per-channel | 5.42e-03 | 3 | 0.2661 |

![MSE for each bit width](results/manual_mse.png)

**What I see.** Per-channel scaling gives about 4 times lower MSE at 8 and 4 bits. This makes sense in per-tensor, one big weight sets the scale for everything, so most weights use only a few levels (142 of 255 at 8-bit). In per-channel every channel uses almost the full range (252 levels).

Going from 8 to 4 bits makes the MSE about 330 times bigger, but accuracy drops only about half a point. At 2 bits there are only three values (-1, 0, +1). Accuracy falls to 9.7% with per-tensor, which is the same as random guessing for 10 classes, and to 26.6% with per-channel. So 2 bits does not work for this model with plain rounding.

## 2. Dynamic quantization

I used `quantize_dynamic` on the `Linear` layers with int8. The machine is x86_64, so the backend is **fbgemm** (qnnpack is for Apple Silicon).

| Model | Accuracy | Size (MB) | Latency (ms) |
|---|---|---|---|
| baseline | 0.9189 | 4.10 | 1.259 |
| dynamic quant | 0.9193 | 1.31 | 1.249 |

Accuracy stayed the same (even 0.04 points higher, which is just noise) and the file is about 3 times smaller. Latency did not improve. I think this is because only the Linear layers are quantized and the three convolutions, which do most of the work, stay in float.

## 3. Static quantization

For static quantization I fused conv+ReLU (and fc1+ReLU), ran 500 random training images through the model to record activation ranges, and then converted it. Accuracy is 0.9169, size is 1.05 MB and latency is 0.81 ms. That is 0.2 points less accuracy than the baseline, 4 times less size, and about 35% less time.

**Why the calibration images must look like real data.** Static quantization decides the scale and zero-point of every activation *before* the model is used, and it takes them from the calibration images. If these images look different from real inputs, the ranges are wrong. Values that are too big get clipped, or the integer levels are wasted on a range that real data never uses.

To check this, I also calibrated with random noise instead of images. Accuracy went from **0.9169** (real images) down to **0.8377** (noise), so it lost almost 8 points just because of bad calibration data. My 500 images were chosen at random from the training set, so they cover all classes.

## 4. ONNX export

I exported the baseline model with `torch.onnx.export` (with a dynamic batch size) and checked the file with the ONNX checker. Then I ran the whole test set through both PyTorch and ONNX Runtime and compared the outputs.

| Check | Result |
|---|---|
| Max difference between PyTorch and ONNX outputs | 1.14e-5 (limit is 1e-4): PASS |
| ONNX Runtime accuracy | 0.9189 (same as PyTorch) |
| ONNX file size | 4.11 MB |
| Latency, ONNX Runtime (1 thread) | 0.384 ms |
| Latency, PyTorch (1 thread) | 1.259 ms |

The outputs match and the model is about 3.3 times faster in ONNX Runtime than in PyTorch, with no change in accuracy. This was the biggest speed-up in the whole lab, and it needed no quantization at all.

## 5. Comparing all variants

Pruned = half of the filters removed and fine-tuned for 3 epochs. Distilled = a small student (8/16/32 filters) trained with the baseline as teacher. The quant variants use static quantization, except "dynamic quant".

| Variant | Accuracy | Size (MB) | Latency (ms) |
|---|---|---|---|
| baseline | 0.9189 | 4.10 | 1.259 |
| pruned | 0.9185 | 1.98 | 0.705 |
| distilled | 0.8975 | 0.41 | 0.427 |
| dynamic quant | 0.9193 | 1.31 | 1.249 |
| static quant | 0.9169 | 1.05 | 0.812 |
| pruned + quant | 0.9174 | 0.52 | 0.711 |
| distilled + quant | 0.8964 | 0.12 | 0.622 |

![Accuracy vs latency and size](results/variants.png)

**Things I noticed.** Pruning half of the filters cost almost nothing (0.9189 to 0.9185) and halved the size. Pruned + quant is the best balance: 0.9174 accuracy in 0.52 MB, which is about 8 times smaller than the baseline. The distilled student is the smallest (0.118 MB after quantization, about 35 times smaller) but loses about 2.3 points of accuracy.

Two results surprised me: distilled + quant (0.62 ms) is slower than the distilled model without quantization (0.43 ms), and pruned + quant is not faster than pruned. I think for very small models the extra work of converting between float and int8 is as big as the savings.

### Which variant would I deploy?

| Platform | Choice | Why |
|---|---|---|
| Cloud | Baseline or dynamic quant, served with ONNX Runtime | Memory is not a problem, so I would keep the best accuracy (0.919). ONNX Runtime gives the lowest latency (0.38 ms) for free. |
| Edge | Pruned + quant | 0.9174 accuracy, only 0.52 MB and 0.71 ms. It loses just 0.15 points compared with the baseline. |
| Mobile | Static quant or pruned + quant (qnnpack backend) | Phones have ARM CPUs, so the backend must be qnnpack, not fbgemm. Both are small and keep accuracy above 0.917. |
| TinyML | Distilled + quant | Memory is the main limit, and at 0.118 MB this is the only model that is really small. The price is about 2 points of accuracy. On a real microcontroller I would still need to convert it to a format such as TFLite Micro. |

## 6. Project milestone: baseline model

I committed the baseline for my project. The script `train_baseline.py` reads the processed data from the Lab 4 pipeline (UCI Adult), builds a scikit-learn pipeline (StandardScaler + OneHotEncoder + LogisticRegression), trains it, and saves the model and `metrics.json`.

| Item | Value |
|---|---|
| Model | LogisticRegression |
| Train / test rows | 34,165 / 14,653 |
| Accuracy | 0.8578 |
| F1 (class >50K) | 0.6696 |
| scikit-learn version | 1.6.1 |
| Data SHA-256 | c107b49e...d76ead (full hash is in `metrics.json`) |

Files in the repo: `src/train_baseline.py`, `results/baseline_model.joblib` and `results/metrics.json`. The data pipeline itself is in `Lab_04_73686`.

## Conclusion

The most useful things I learned. Per-channel scaling is clearly better than per-tensor scaling; 2-bit weights are too small for this model; calibration data really matters for static quantization; and exporting to ONNX gave a bigger speed up than quantization on this small CNN. Combining pruning with quantization gave the best size-to-accuracy trade-off for most platforms.
