# Retraining trigger policy

The service logs every request (`logs/requests.jsonl`). Once per day a drift check compares the
mean pixel intensity of the last requests with the training reference (`models/reference_means.npy`)
using the two-sample KS test and the PSI.

| Signal | Alert condition |
|---|---|
| Input drift (daily check) | KS p-value < 0.01 **or** PSI > 0.2 |

**Retrain when any of these is true:**

1. A drift alert occurred on **3 consecutive days**.
2. Accuracy on labelled feedback data dropped by **more than 5 percentage points** compared with the
   validated baseline (Lab 8 model: 0.9189).

**What happens after a trigger**

1. Open a ticket and freeze the current model version.
2. Retrain on the old training data plus the newly labelled recent data (same code, same seed policy).
3. The new model must pass the CI regression test (accuracy on the fixed 1000 images >= threshold)
   and should not be worse than the current model on a held-out recent sample.
4. Deploy the new artifact; keep the previous one for rollback.

A single day with an alert is only logged and watched, because one noisy day (a different mix of
products, a test traffic burst) should not cause a retraining run. The rule is implemented in
`app/monitoring.py` (`should_retrain`) and tested in `tests/test_monitoring.py`.
