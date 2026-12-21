# Project Hardening Notes (Task 5)

**Project model:** Fashion-MNIST CNN from Lab 10 (`Lab_10_73686/models/fashion_cnn.onnx`, 10 epochs, seed 42, clean accuracy 92.38% on the full 10,000-image test set).

## 1. Corruption test and error-slice analysis

Script: `src/task5_project_analysis.py`. It uses the 1,000 fixed test images from Lab 10 (clean accuracy 93.2%).
Results: `results/task5_corruption_results.csv`, `results/task5_corruption_curves.png`, `results/task5_per_class.csv`, `results/task5_top_confusions.csv`, `results/task5_intensity_slices.csv`, `results/task5_per_class_under_corruption.csv`.

| Corruption | Level | Accuracy |
|---|---|---|
| Gaussian noise (sigma) | 0.1 / 0.2 / 0.3 / 0.5 | 86.3% / 60.2% / 37.7% / 22.4% |
| Blur (radius) | 1 / 2 / 3 | 83.2% / 45.6% / 25.0% |
| Shift (pixels) | 1 / 2 / 3 / 4 | 86.9% / 71.7% / 49.8% / 35.6% |
| Brightness (factor) | 0.25 / 0.5 / 1.5 | 79.2% / 84.4% / 91.6% |
| Occlusion (square px) | 6 / 10 / 14 | 86.1% / 76.5% / 62.0% |

Error slices (clean data):
- Weakest classes: Shirt (83.5%), Pullover (89.2%), T-shirt/top (89.7%). The most frequent confusions are T-shirt/top → Shirt (8), Shirt → Pullover (6) and Coat → Pullover (6).
- Brighter images are harder: 95.6% on the darkest quarter of images, 89.2% on the brightest quarter.
- Under corruption, whole classes collapse: Shirt drops to 0% at blur radius 2, Pullover to 0.9% and Sneaker to 1.1% at noise sigma 0.3.

## 2. Most serious weakness

The model is very brittle to **Gaussian noise, blur and small shifts**. Accuracy falls by 30-50 points at sigma = 0.2-0.3, blur radius 2, or a 3-pixel shift, which are mild changes that a human would barely notice. Brightness and occlusion are less severe. The same corruption levels barely affected the MNIST CNN, so the problem is specific to this model: it was trained only on clean, centered images.

## 3. Fix: corruption augmentation during training

Script: `src/task5_hardening.py`. The same CNN architecture is retrained from scratch (10 epochs, Adam, learning rate 0.001, batch size 128, seed 42). In every batch each sample is, with equal probability, left clean, given Gaussian noise (sigma uniform in 0.05-0.3), blurred (radius 1 or 2) or shifted (up to ±3 pixels). Occlusion and brightness were not used in training.

Results: `results/task5_hardening_comparison.csv`, `results/task5_hardening_curves.png`, `results/task5_hardened_model.pt`. Both models are evaluated on the full 10,000-image test set.

| Corruption | Level | Baseline | Hardened | Change |
|---|---|---|---|---|
| None (clean) | - | 92.38% | 90.92% | -1.46 |
| Gaussian noise | 0.2 | 59.33% | 87.84% | +28.51 |
| Gaussian noise | 0.3 | 38.08% | 85.02% | +46.94 |
| Gaussian noise | 0.5 | 23.12% | 73.70% | +50.58 |
| Blur | 2 | 47.04% | 85.97% | +38.93 |
| Blur | 3 | 25.99% | 74.92% | +48.93 |
| Shift | 2 | 71.99% | 86.88% | +14.89 |
| Shift | 3 | 50.40% | 85.34% | +34.94 |
| Shift | 4 | 36.11% | 77.89% | +41.78 |
| Brightness | 0.25 | 80.18% | 77.78% | -2.40 |
| Occlusion | 10 px | 76.73% | 74.54% | -2.19 |
| Occlusion | 14 px | 62.06% | 57.90% | -4.16 |

## 4. Trade-offs and remaining weaknesses

- **Clean accuracy drops by 1.46 points** (92.38% → 90.92%). The augmented model sees fewer clean examples, and the hardened model may also still be undertrained after 10 epochs (its clean accuracy was still rising at epoch 9-10).
- **Gains are large inside the trained range** (noise up to 0.3, blur up to radius 2, shift up to ±3 px) and still substantial beyond it (noise 0.5, blur radius 3, shift 4 px), although accuracy there stays well below clean accuracy.
- **Occlusion and low brightness got slightly worse** (up to -4.2 points) because they were not part of the augmentation. They are the next candidates for hardening.
- **The Shirt / T-shirt / Pullover / Coat confusion is not addressed.** It is a clean-data weakness (limited visual difference between these classes) and needs a different fix, such as a stronger model or more training.
- The hardened model has **not been exported to ONNX or deployed** in the Lab 10 service. Before replacing the service model, it would need to pass the Lab 10 regression test and be re-exported with the same preprocessing.

## 5. Limitations of this analysis

- One training run with one seed; differences of about 1 point may be within run-to-run variation.
- The error-slice analysis (section 1) uses 1,000 images, so per-class numbers (about 90-115 images per class) are noisy. The before/after comparison uses all 10,000 images.
- Corruptions are synthetic; real camera noise, lighting and positioning may behave differently.

## 6. Reproduce

```
python src/task5_project_analysis.py
python src/task5_hardening.py
```
