# Project Hardening Notes (Task 5)

**Project:** Keyword spotting on a small budget (individual project proposal, Alina Muradova, 73686).
**Project model for this task:** a small log-mel CNN (94,444 parameters, 0.39 MB) trained for the 12-class keyword-spotting task: 10 commands + `silence` + `unknown`.

**Important limitation:** the Azerbaijani recordings of the proposal have not been collected yet. This task therefore uses Google Speech Commands v2 (English). The ten commands are represented by their English counterparts in that dataset: bəli = yes, xeyr = no, yuxarı = up, aşağı = down, sol = left, sağ = right, yandır = on, söndür = off, dayan = stop, get = go. This corresponds to the "pretrain on Speech Commands" stage of the proposal. The robustness findings should be re-checked on the Azerbaijani data when it exists.

## 1. Setup

- Data: Speech Commands v2, official speaker-disjoint validation and test lists. Training set: at most 1,500 clips per class (18,000 clips). Validation: 4,443 clips. Test: 4,888 clips (about 400-425 per class, 12 classes).
- `silence` clips are 1-second pieces of the dataset's background-noise recordings, `unknown` clips are the other 25 words of the dataset.
- Features: 40-band log-mel spectrogram (16 kHz, 512-point FFT, hop 160), normalized with the training-set mean and standard deviation.
- Model: three conv blocks (32-64-128 channels, batch norm, max-pool), global average pooling, one linear layer. Adam (learning rate 0.002, cosine schedule), 15 epochs, batch size 128, seed 42. The checkpoint with the best validation accuracy is kept.
- Code: `src/kws_common.py` (data, features, corruptions), `src/kws_model.py` (model, training), `src/task5_kws_baseline.py`, `src/task5_kws_analysis.py`, `src/task5_kws_hardening.py`.

**Baseline result (clean test set):** accuracy 88.15%, macro-F1 88.06%. This is below the 90% target of the proposal. Validation accuracy was still rising at epoch 15, so the model is probably undertrained.

## 2. Corruption test

Script: `src/task5_kws_analysis.py`. Results: `results/task5_kws_corruption_results.csv`, `results/task5_kws_corruption_curves.png`. All numbers are test accuracy on the 4,888 test clips.

| Corruption | Level | Baseline accuracy |
|---|---|---|
| White noise (SNR) | 30 / 20 / 10 / 5 / 0 dB | 85.0% / 67.3% / 28.0% / 12.7% / 8.3% |
| Background noise (SNR) | 30 / 20 / 10 / 5 / 0 dB | 85.1% / 74.3% / 51.6% / 37.2% / 23.1% |
| Low-pass filter (cutoff) | 4000 / 2000 / 1000 / 500 Hz | 69.6% / 58.4% / 32.4% / 16.4% |
| Time shift | 100 / 200 / 300 / 400 ms | 85.5% / 81.9% / 74.6% / 64.8% |
| Volume (gain) | 0.1 / 0.25 / 2 / 4 | 80.9% / 86.0% / 85.8% / 80.8% |

Background noise is real recorded noise from the dataset (test part of the recordings). Time shift moves the clip left or right and fills with zeros. The low-pass filter imitates a poor phone microphone.

## 3. Error-slice analysis (clean test set)

Results: `results/task5_kws_per_class.csv`, `results/task5_kws_top_confusions.csv`, `results/task5_kws_loudness_slices.csv`, `results/task5_kws_per_class_under_corruption.csv`.

- **Weakest classes:** `unknown` (64.6%), `go` (82.1%), `down` (85.5%), `off` (85.6%). The best are `silence` (97.3%) and `stop` (95.9%).
- **Most frequent confusions:** go → no (36 clips), right → unknown (28), off → up (25), unknown → no (24), unknown → go (22), down → no (20).
- **Loudness:** accuracy is 85.4% for the quietest quarter of the clips, 88.9% and 91.9% for the middle quarters, and 83.1% for the loudest quarter (silence excluded).
- **Under corruption, classes fail very unevenly.** At white noise 5 dB, `silence` stays at 100% while almost every command is near 0%. At 5 dB background noise the accuracy of the ten commands is between 21% and 53%. With a 1000 Hz low-pass filter `stop`, `right` and `left` fall to 0-5%, while `go` (85.8%) and `on` (83.8%) survive.
- The white-noise accuracy at 0 dB (8.33%) is exactly the share of the `silence` class. This suggests that the baseline labels almost every noisy clip as `silence`. This is an interpretation of the numbers and was not checked directly with a confusion matrix of the noisy data.

## 4. Most serious weakness

**Noise.** At 10 dB SNR, which is still easy for a human, accuracy drops from 88.2% to 28.0% (white noise) and 51.6% (recorded background noise). The proposal says that a model that only works in a quiet room is not useful, so this is the main problem. A second serious weakness is a narrow frequency band (low-pass filter below 4 kHz), a third is a time shift of 300 ms or more. Volume changes are a minor problem.

## 5. Fix: waveform augmentation during training

Script: `src/task5_kws_hardening.py`. The same network is trained from scratch with the same settings (15 epochs, seed 42, same feature normalization as the baseline). Every training clip is, with equal probability (20% each), left clean or given exactly one of:

- noise: SNR uniform in 0-20 dB, white or recorded background noise (50/50),
- gain: random factor between 0.1 and 4,
- time shift: up to 300 ms to the left or right,
- low-pass filter: cutoff uniform in 500-4000 Hz.

Results: `results/task5_kws_hardening_comparison.csv`, `results/task5_kws_hardening_curves.png`, `results/task5_kws_hardening_summary.json`, `results/task5_kws_hardened.pt`.

| Corruption | Level | Baseline | Hardened | Change (points) |
|---|---|---|---|---|
| None (clean) | - | 88.15% | 85.80% | -2.35 |
| White noise | 20 dB | 67.27% | 83.14% | +15.87 |
| White noise | 10 dB | 27.97% | 80.54% | +52.57 |
| White noise | 5 dB | 12.68% | 78.31% | +65.63 |
| White noise | 0 dB | 8.33% | 72.20% | +63.87 |
| Background noise | 20 dB | 74.30% | 82.77% | +8.47 |
| Background noise | 10 dB | 51.55% | 78.83% | +27.28 |
| Background noise | 5 dB | 37.23% | 73.92% | +36.69 |
| Background noise | 0 dB | 23.14% | 63.65% | +40.51 |
| Low-pass | 4000 Hz | 69.64% | 83.92% | +14.28 |
| Low-pass | 2000 Hz | 58.41% | 81.94% | +23.53 |
| Low-pass | 1000 Hz | 32.39% | 62.83% | +30.44 |
| Low-pass | 500 Hz | 16.43% | 32.96% | +16.53 |
| Time shift | 300 ms | 74.59% | 75.43% | +0.84 |
| Time shift | 400 ms | 64.79% | 65.04% | +0.25 |
| Volume | 0.1 | 80.85% | 82.28% | +1.43 |
| Volume | 4 | 80.75% | 78.76% | -1.99 |

Clean macro-F1 went from 88.06% to 85.54%.

## 6. Trade-offs and remaining weaknesses

- **Clean accuracy drops by 2.35 points** (88.15% → 85.80%). Part of the loss may come from too few epochs: the harder augmented training data slows learning, and the validation accuracy of the hardened model was still rising at epoch 15 (87.1% at the end). Training longer (for example `--epochs 30`) is the first thing to try. The training losses of the two models (0.45 and 0.70) cannot be compared directly, because the hardened model is trained on corrupted clips.
- **Noise and narrow-band robustness improved a lot,** especially at the levels where the baseline had collapsed (10 dB white noise: 28.0% → 80.5%).
- **Time shift did not improve** (+0.8 and +0.3 points at 300 and 400 ms), although shifts up to 300 ms were in the training augmentation. A likely reason (not tested) is that a large shift pushes part of the word out of the 1-second window, and this information cannot be recovered. A model that is not tied to a fixed window position would be a different fix.
- **Very hard conditions are still weak:** background noise at 0 dB (63.7%) and a 500 Hz low-pass filter (33.0%) remain far below clean accuracy.
- **Volume got slightly worse in the middle range** (about -0.7 to -2 points) and for gain 4 (-2.0). These changes are small and the model was not trained to be better there than the baseline.
- **The clean-data errors were not addressed:** `unknown` is still the weakest class and the confusions between short similar words (go / no, down / no) need a stronger model or more data, not augmentation.
- **The 90% accuracy target of the proposal is not met** by either model (88.15% baseline, 85.80% hardened). The deployment targets (latency 50 ms including mel computation, size 5 MB) were not measured in this task. The model file is 0.39 MB.

## 7. Limitations of this analysis

- One training run per model with one seed. Differences of about 1 point (volume, time shift) may be within run-to-run variation.
- The background-noise test uses the held-out last 15% of the same six noise recordings that were used for training augmentation (first 70%), so it is the same kind of noise. The real-world gain against noise types not seen in training is probably smaller than the numbers above. A noise corpus that is not part of Speech Commands should be used for the final test.
- White noise, gain, shift and low-pass are synthetic corruptions. Real microphones, rooms and speakers may behave differently.
- English Speech Commands stands in for the Azerbaijani commands (see the limitation at the top).
- The augmentation mix was not tuned: it uses all four augmentations with equal probability, and no ablation (one augmentation at a time) was run. `task5_kws_hardening.py --aug noise` runs the noise-only variant for that comparison.

## 8. Reproduce

```
python src/task5_kws_baseline.py
python src/task5_kws_analysis.py
python src/task5_kws_hardening.py
```

The first script needs the Speech Commands v2 archive (`data/speech_commands_v0.02.tar.gz`, about 2.3 GB). It downloads it automatically; if the download fails, place the file there by hand.

## Appendix: earlier exercise on the Lab 10 demo model

Before the project model was available, the same kind of analysis was run on the Fashion-MNIST CNN that is deployed in the Lab 10 service (`src/task5_project_analysis.py`, `src/task5_hardening.py`, results in `results/task5_corruption_*.csv`, `task5_per_class*.csv`, `task5_top_confusions.csv`, `task5_intensity_slices.csv`, `task5_hardening_*`). This model is the Lab 10 deployment exercise and is **not** the project model.

| Fashion-MNIST CNN (full 10,000 test images) | Baseline | Augmented |
|---|---|---|
| Clean | 92.38% | 90.92% |
| Gaussian noise, sigma 0.2 | 59.33% | 87.84% |
| Blur, radius 2 | 47.04% | 85.97% |
| Shift, 3 px | 50.40% | 85.34% |
| Occlusion, 14 px | 62.06% | 57.90% |

The pattern is the same as for the keyword-spotting model: the model trained only on clean data collapses under mild noise, blur or shifts, augmentation recovers most of the accuracy at a cost of 1-2 points of clean accuracy, and corruptions that were not in the augmentation (occlusion) get slightly worse.
