# Model Card – MNIST CNN (robustness) and Adult Income Logistic Regression (fairness)

This card documents the two models evaluated in Lab 11:

1. **MNIST CNN** (standard and adversarially trained) – used for robustness and security experiments.
2. **Adult Income Logistic Regression** – used for the fairness evaluation.

## 1. Model Overview

### 1.1 MNIST CNN
- Task: classify handwritten digits (10 classes, 0–9)
- Model type: Convolutional Neural Network (CNN)
- Framework: PyTorch
- Input shape: 1 × 28 × 28, pixel values in [0, 1]
- Optimizer: Adam, learning rate 0.001
- Training epochs: 3
- Random seed: 0
- Two variants:
  - **Standard model** (`results/mnist_cnn.pt`)
  - **Adversarially trained model** (`results/mnist_cnn_adv.pt`): every batch is 50% clean and 50% FGSM examples generated with epsilon = 0.03

### 1.2 Adult Income Logistic Regression
- Task: predict whether annual income is above 50K (binary classification)
- Model type: scikit-learn `LogisticRegression` (max_iter = 1000) inside a pipeline
- Preprocessing: median imputation and standard scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features
- Sensitive attributes `sex` and `race` are **removed from the input features** and used for evaluation only
- Train/test split with random seed 0; the test set contains 14,653 samples

## 2. Intended Use

Both models are intended for **educational and experimental purposes**:
- Studying CNN robustness under image corruption and adversarial attacks
- Studying the clean-versus-robust accuracy trade-off of adversarial training
- Measuring group-level performance and fairness metrics and evaluating a simple mitigation

**Out of scope:** Neither model should be used in high-risk or safety-critical settings. The Adult model must not be used for real decisions about people, such as hiring, lending, insurance, or housing.

## 3. Data

### 3.1 MNIST
- Grayscale images of handwritten digits 0–9
- Preprocessing: `ToTensor()`, pixel values in [0, 1]
- Training and test sets are loaded separately using the standard split

### 3.2 Adult (Census Income)
- Source: OpenML `adult` (version 2)
- Target: income > 50K (1) or ≤ 50K (0)
- Missing values (`?`) are treated as missing and imputed
- Sensitive attributes used for evaluation only: `sex`, `race`
- The data reflects historical census patterns and contains real societal biases (see Section 7)

## 4. Evaluation Metrics

### 4.1 Corruption robustness (MNIST CNN, standard model)

Metric: test accuracy at each corruption severity.
Results: `results/task1_corruption_results.csv`, `results/task1_robustness_curves.png`

| Corruption | Level | Accuracy |
|---|---|---|
| Gaussian noise (sigma) | 0.0 | 98.82% |
| | 0.05 | 98.89% |
| | 0.1 | 98.88% |
| | 0.2 | 98.43% |
| Blur (radius) | 0 | 98.82% |
| | 1 | 98.53% |
| | 2 | 96.46% |
| Brightness (factor) | 0.5 | 98.56% |
| | 0.75 | 98.81% |
| | 1.0 | 98.82% |
| | 1.25 | 98.89% |
| | 1.5 | 98.81% |

Blur is the most damaging corruption: accuracy drops by about 2.4 percentage points at radius 2. Noise and brightness changes have almost no effect in the tested range.

### 4.2 FGSM attack and adversarial training (MNIST CNN)

Attack: `x_adv = clip(x + epsilon * sign(grad), 0, 1)`
Results: `results/task2_fgsm_results.csv`, `results/task2_tradeoff.csv`, `results/task2_fgsm_curves.png`

| Epsilon | Standard | Adversarial training |
|---|---|---|
| 0.0 | 98.82% | 98.74% |
| 0.01 | 98.42% | 98.36% |
| 0.02 | 97.93% | 98.02% |
| 0.05 | 95.30% | 96.67% |
| 0.1 | 84.56% | 91.93% |

Clean vs. robust accuracy trade-off (robust = FGSM with epsilon = 0.03):

| Model | Clean accuracy | Robust accuracy (eps = 0.03) |
|---|---|---|
| Standard | 98.82% | 97.35% |
| Adversarial training | 98.74% | 97.63% |

Adversarial training costs only 0.08 points of clean accuracy and improves robustness, with the gain growing as epsilon increases (+7.4 points at epsilon = 0.1). The trade-off is small on MNIST; it can be larger on harder datasets.

### 4.3 Fairness (Adult Income Logistic Regression)

Metrics per group: accuracy, positive rate, TPR, FPR.
Fairness metrics:
- Demographic parity (DP) difference = max positive rate − min positive rate
- Equalized odds (EO) difference = max(TPR difference, FPR difference)

Mitigation: **per-group decision thresholds**.
Results: `results/task3_group_metrics.csv`, `results/task3_fairness_summary.csv`

| Attribute | Stage | Accuracy | DP difference | EO difference |
|---|---|---|---|---|
| sex | baseline | 85.14% | 0.1803 | 0.1334 |
| sex | per-group thresholds | 84.95% | 0.1500 | 0.0541 |
| race | baseline | 85.14% | 0.1586 | 0.1509 |
| race | per-group thresholds | 84.97% | 0.1432 | 0.1434 |

Selected group results (baseline → per-group thresholds):

| Group | n | Positive rate | TPR | FPR |
|---|---|---|---|---|
| Female | 4907 | 0.0703 → 0.1019 | 0.4743 → 0.5882 | 0.0199 → 0.0413 |
| Male | 9746 | 0.2506 → 0.2519 | 0.6077 → 0.6104 | 0.0946 → 0.0954 |

**Trade-off:** For `sex`, per-group thresholds reduce the EO difference from 0.133 to 0.054 and the DP difference from 0.180 to 0.150, at a cost of about 0.2 points of overall accuracy. For `race`, the improvement is small (EO 0.151 → 0.143, DP 0.159 → 0.143). The mitigation helps, but does not remove the disparities.

## 5. Security and Robustness Summary

- The standard CNN is fairly robust to noise and brightness changes but sensitive to blur and to FGSM attacks at larger epsilon (84.56% at epsilon = 0.1).
- Adversarial training with epsilon = 0.03 improves FGSM robustness across all tested epsilons above 0.01 with almost no loss in clean accuracy.
- Model files (`.pt`) are loaded with PyTorch; they should only be loaded from trusted sources.

## 6. Limitations

**MNIST CNN**
- Trained and tested only on MNIST; real-world handwriting, different image formats, or different resolutions may perform worse.
- Trained for only 3 epochs with one random seed; results were not averaged over multiple runs.
- Only three corruption types were tested, and only in a limited range.
- FGSM is a weak, single-step attack. Robustness to FGSM does not guarantee robustness to stronger attacks (for example PGD). Adversarial training used a single epsilon (0.03).
- Hardware faults and bit flips in quantized weights were not evaluated.

**Adult Logistic Regression**
- Small groups (Amer-Indian-Eskimo n = 135, Other n = 118) give noisy metrics; their differences should not be over-interpreted.
- Removing `sex` and `race` from the features does not remove bias, because other features (occupation, relationship, marital status, etc.) can act as proxies.
- Only one mitigation (per-group thresholds) was tested, and only on a single train/test split.
- Per-group thresholds require access to the sensitive attribute at prediction time, which may not be allowed or appropriate in real deployments.
- The dataset is old census data and may not reflect the current population.

## 7. Ethical Considerations

- Both models are for educational use only; predictions can be wrong and must not be the sole basis for important decisions.
- The Adult dataset reflects historical inequalities in income between gender and race groups. A model trained on it can reproduce and reinforce those inequalities.
- Fairness metrics (demographic parity and equalized odds) can conflict with each other and with accuracy; choosing which one to prioritize is a social and legal decision, not only a technical one.
- Using sensitive attributes for evaluation is necessary to detect bias, but using them to set decision thresholds raises legal and ethical questions (different treatment of groups).
- Lower measured error for a group does not mean the model is fair to that group, especially when group sizes are small.
- Any real deployment would need a broader fairness review, testing on current data, monitoring after deployment, and human oversight.

## 8. Reproducibility

- Code: `src/task1_corruption.py`, `src/task2_fgsm.py`, `src/task3_fairness.py`
- Results: `results/`
- Dependencies: `requirements.txt`
- Random seed: 0
