# Lab 11: Robust, secure and responsible AI

Alina Muradova, 73686

The code is in `src`, the results are in `results`. Run every script from this folder (`Lab_11_73686/`).

## Contents

| Task | Description | Script | Main outputs |
|---|---|---|---|
| 1 | Corruption test (noise, blur, brightness) on the MNIST CNN | `src/task1_corruption.py` | `results/task1_corruption_results.csv`, `results/task1_robustness_curves.png` |
| 2 | FGSM attack and adversarial training | `src/task2_fgsm.py` | `results/task2_fgsm_results.csv`, `results/task2_tradeoff.csv`, `results/task2_fgsm_curves.png`, `results/mnist_cnn.pt`, `results/mnist_cnn_adv.pt` |
| 3 | Fairness on the Adult dataset (sex, race), per-group thresholds | `src/task3_fairness.py` | `results/task3_group_metrics.csv`, `results/task3_fairness_summary.csv` |
| 4 | Model card | - | `model_card.md` |
| 5 | Project hardening (keyword-spotting model of my project) | `src/task5_kws_baseline.py`, `src/task5_kws_analysis.py`, `src/task5_kws_hardening.py` (helpers: `kws_common.py`, `kws_model.py`) | `project_hardening_notes.md`, `results/task5_kws_*`, `results/kws_baseline.pt` |
| 5 (appendix) | Same analysis on the Fashion-MNIST CNN of the Lab 10 service | `src/task5_project_analysis.py`, `src/task5_hardening.py` | `results/task5_*` (without `kws`) |

## Key results

- **Corruptions (MNIST CNN):** accuracy 98.82% clean; blur radius 2 is the most damaging (96.46%); noise and brightness changes have almost no effect in the tested range.
- **FGSM:** accuracy at epsilon = 0.1 is 84.56% for the standard model and 91.93% for the adversarially trained model. At epsilon = 0.03, clean vs. robust accuracy is 98.82% / 97.35% (standard) and 98.74% / 97.63% (adversarial training).
- **Fairness (Adult, per-group thresholds):** for `sex`, the equalized odds difference falls from 0.133 to 0.054 and the demographic parity difference from 0.180 to 0.150, at a cost of about 0.2 points of overall accuracy. For `race` the improvement is small.
- **Project hardening (keyword-spotting CNN, 12 classes, Speech Commands v2 as a stand-in for the Azerbaijani data that is not collected yet):** the baseline reaches 88.15% test accuracy but collapses under noise (27.97% at 10 dB white noise, 51.55% at 10 dB background noise) and under a narrow frequency band (69.64% with a 4 kHz low-pass filter). Training with noise, gain, shift and low-pass augmentation raises these to 80.54%, 78.83% and 83.92%, at a cost of 2.35 points of clean accuracy (88.15% → 85.80%). Time shift did not improve. The 90% target of the proposal is not reached. Details and limitations are in `project_hardening_notes.md`. The same analysis on the Fashion-MNIST CNN of Lab 10 is kept as an appendix.

See `model_card.md` for intended use, data, metrics, limitations and ethical considerations.

## Setup

```
pip install -r requirements.txt
```

The appendix of Task 5 reads the Lab 10 model and test images from `../Lab_10_73686/`, so the repository must be cloned as a whole. The datasets (MNIST, Fashion-MNIST, Adult) are downloaded automatically on the first run into `data/` or fetched from OpenML (internet needed). The keyword-spotting scripts need Speech Commands v2 (`data/speech_commands_v0.02.tar.gz`, about 2.3 GB); they download it on the first run, or you can place the file there by hand.

## Run

```
python src/task1_corruption.py
python src/task2_fgsm.py
python src/task3_fairness.py
python src/task5_kws_baseline.py
python src/task5_kws_analysis.py
python src/task5_kws_hardening.py
python src/task5_project_analysis.py   # appendix: Fashion-MNIST model of Lab 10
python src/task5_hardening.py          # appendix
```

The random seed is fixed (0 for Tasks 1-3, 42 for the project model), but results can differ slightly across machines and library versions.
