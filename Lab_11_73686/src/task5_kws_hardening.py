"""Task 5, project model, step 3: harden the keyword-spotting model.

Retrains the same network from scratch with waveform augmentation (noise, gain, shift, low-pass, any
subset) and compares it with the baseline on all corruptions of the analysis.

Run from Lab_11_73686/ :   python src/task5_kws_hardening.py [--aug noise gain] [--epochs 15]
By default all four augmentations are used. Pick the ones that fix the weaknesses found in the analysis.
"""
import argparse
import json

import numpy as np

import kws_common as kc
import kws_model as km


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", nargs="+", default=["noise", "gain", "shift", "lowpass"],
                    choices=["noise", "gain", "shift", "lowpass"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--data-dir", default=str(kc.DATA))
    args = ap.parse_args()
    print("augmentations:", args.aug)

    d = kc.build_dataset(args.data_dir, args.per_class)
    base, stats = km.load(kc.RES / "kws_baseline.pt")  # same feature normalization for both models

    augment = kc.make_augment(args.aug, d["noise_train"])
    hard = km.train(d["x_train"], d["y_train"], d["x_val"], d["y_val"], stats, args.epochs, augment=augment)
    km.save(hard, kc.RES / "task5_kws_hardened.pt", stats)

    wav = d["x_test"].astype(np.float32) / 32768
    y = d["y_test"]
    noise = d["noise_test"].astype(np.float32) / 32768
    predictors = {"baseline": lambda w: km.predict_probs(base, w, stats),
                  "hardened": lambda w: km.predict_probs(hard, w, stats)}

    grid = kc.run_grid(predictors, wav, y, kc.make_experiments(noise))
    grid["gain"] = (grid["hardened"] - grid["baseline"]).round(4)
    grid.to_csv(kc.RES / "task5_kws_hardening_comparison.csv", index=False)
    kc.plot_grid(grid, ["baseline", "hardened"], kc.RES / "task5_kws_hardening_curves.png")

    summary = {"augmentations": args.aug, "epochs": args.epochs}
    for name, predict in predictors.items():
        pred = predict(wav).argmax(1)
        summary[name] = {"clean_accuracy": round(float((pred == y).mean()), 4),
                         "clean_macro_f1": round(kc.macro_f1(y, pred), 4)}
    (kc.RES / "task5_kws_hardening_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== baseline vs hardened (test set) ===")
    print(grid.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
