\# Model Card: Lab 11 Models



This card covers two models: (A) an MNIST CNN, evaluated for robustness (Tasks 1-2), and (B) a logistic regression on the Adult dataset, evaluated for fairness (Task 3).



\## Intended Use



\*\*Model A (MNIST CNN):\*\* Educational demonstration of robustness evaluation and adversarial training for handwritten digit classification. Not intended for production, e.g. reading cheques or forms.



\*\*Model B (Adult logistic regression):\*\* Educational demonstration of group fairness metrics and mitigation. Not intended for real decisions about income, credit, hiring or any other decision affecting people.



\## Data



\*\*Model A:\*\* MNIST, 60,000 training and 10,000 test grayscale 28x28 images, pixels scaled to \[0,1]. No validation split was used.



\*\*Model B:\*\* Adult (OpenML, version 2), about 48,800 records from the 1994 US Census, target: income >50K. Split: 30% test (14,653), the rest split 75/25 into train and validation (stratified, seed 0). The sensitive attributes `sex` and `race` were removed from the model inputs and used only for evaluation and for fitting group thresholds. Missing values ("?") were imputed.



\## Models and Training



\*\*Model A:\*\* 2 conv layers (32, 64 filters) + 2 fully connected layers, Adam (lr 1e-3), 3 epochs. A second model was trained with FGSM adversarial training (epsilon 0.03, each batch 50% clean + 50% adversarial).



\*\*Model B:\*\* One-hot encoding + standardization + logistic regression (max\_iter 1000). Mitigation: per-group decision thresholds chosen on the validation set so that each group's TPR matches the overall baseline TPR. Groups with fewer than 50 positive validation examples keep the default 0.5 threshold.



\## Metrics and Results



\*\*Model A: corruption (test accuracy):\*\* clean 98.82%. Gaussian noise sigma 0.2: 98.43%. Blur radius 2: 96.46%. Brightness 0.5-1.5: 98.56-98.89%.



\*\*Model A: FGSM:\*\*



| epsilon | Standard | Adversarial training |

|---|---|---|

| 0 | 98.82 | 98.74 |

| 0.01 | 98.42 | 98.36 |

| 0.02 | 97.93 | 98.02 |

| 0.05 | 95.30 | 96.67 |

| 0.1 | 84.56 | 91.93 |



Adversarial training cost 0.08 points of clean accuracy and gained 7.4 points at epsilon 0.1.



\*\*Model B: fairness (test set):\*\*



| Attribute | Stage | Accuracy | DP diff | EO diff |

|---|---|---|---|---|

| sex | baseline | 85.14 | 0.1803 | 0.1334 |

| sex | per-group thresholds | 84.95 | 0.1500 | 0.0541 |

| race | baseline | 85.14 | 0.1586 | 0.1509 |

| race | per-group thresholds | 84.97 | 0.1432 | 0.1434 |



DP diff = max positive rate - min positive rate. EO diff = max(TPR gap, FPR gap). Per-group accuracy, positive rate, TPR and FPR are in `results/task3\_group\_metrics.csv`.



\## Limitations



\- Model A: only FGSM (a single-step, white-box attack) was tested. Robustness to stronger attacks such as PGD is not established. FGSM-trained models can suffer from gradient masking.

\- Model A: MNIST is an easy dataset, so differences are small. Results come from a single seed and 3 epochs, so differences of a few tenths of a point (e.g. 97.35 vs 97.63 at epsilon 0.03) are within noise.

\- Model A: only the listed corruption levels were tested; real-world shifts (rotation, different pen styles, backgrounds) were not.

\- Model B: the Adult data is from 1994 and does not reflect today's population or labour market.

\- Model B: removing sex and race does not remove proxies such as relationship, marital status and occupation, so bias can remain.

\- Model B: small groups (Other n=118, Amer-Indian-Eskimo n=135 in the test set) give very uncertain metrics. A first attempt that applied thresholds to all groups made the race EO difference worse (0.151 to 0.443) because thresholds estimated from very few positives were noisy. Small groups were therefore left unadjusted, which is why the race improvement is small.

\- Model B: demographic parity and equalized odds cannot both be fully satisfied when base rates differ between groups. Neither metric reached zero.

\- Race and sex were analysed separately; intersectional groups were not evaluated.



\## Ethical Considerations



\- Per-group thresholds need the sensitive attribute at prediction time. This conflicts with "evaluation only" use and may be restricted by law in some jurisdictions (treating people differently by protected attribute).

\- Fairness mitigation shifts errors between groups (here a small accuracy loss for a TPR gain for women). Which fairness definition is appropriate depends on the context and affected stakeholders, not only on the numbers.

\- Group labels are coarse, self-reported census categories and do not capture the full diversity of individuals.

\- Model B must not be used to make real decisions about individuals.

\- Model A's vulnerability to adversarial inputs means it must not be used in security-sensitive settings without stronger defences and testing.



\## Reproducibility



Code is in `src/` (`task1\_corruption.py`, `task2\_fgsm.py`, `task3\_fairness.py`), results in `results/`, seed 0, packages in `requirements.txt`.

