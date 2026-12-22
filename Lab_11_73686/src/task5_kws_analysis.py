"""Task 5, project model, step 2: corruption test + error-slice analysis of the keyword-spotting baseline.

Run from Lab_11_73686/ :   python src/task5_kws_analysis.py   (after task5_kws_baseline.py)
"""
import argparse

import numpy as np
import pandas as pd

import kws_common as kc
import kws_model as km


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--data-dir", default=str(kc.DATA))
    args = ap.parse_args()

    d = kc.build_dataset(args.data_dir, args.per_class)
    model, stats = km.load(kc.RES / "kws_baseline.pt")
    wav = d["x_test"].astype(np.float32) / 32768
    y = d["y_test"]
    noise = d["noise_test"].astype(np.float32) / 32768

    def predict(w):
        return km.predict_probs(model, w, stats)

    probs = predict(wav)
    pred, conf = probs.argmax(1), probs.max(1)
    wrong = pred != y
    print(f"{len(y)} test clips: accuracy {(~wrong).mean():.4f}, macro-F1 {kc.macro_f1(y, pred):.4f}\n")

    # ---- 1. corruption test ----
    grid = kc.run_grid({"baseline": predict}, wav, y, kc.make_experiments(noise))
    grid.rename(columns={"baseline": "accuracy"}).to_csv(kc.RES / "task5_kws_corruption_results.csv", index=False)
    kc.plot_grid(grid, ["baseline"], kc.RES / "task5_kws_corruption_curves.png")

    # ---- 2. error-slice analysis (clean data) ----
    per_class = pd.DataFrame({
        "class": kc.CLASSES,
        "n": [int((y == c).sum()) for c in range(12)],
        "accuracy": [float((pred[y == c] == c).mean()) for c in range(12)],
        "mean_confidence_when_wrong": [float(conf[(y == c) & wrong].mean()) if ((y == c) & wrong).any() else np.nan
                                       for c in range(12)],
    }).round(4).sort_values("accuracy")
    per_class.to_csv(kc.RES / "task5_kws_per_class.csv", index=False)

    cm = np.zeros((12, 12), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    pairs = pd.DataFrame([(kc.CLASSES[t], kc.CLASSES[p], int(cm[t, p]))
                          for t in range(12) for p in range(12) if t != p and cm[t, p]],
                         columns=["true", "predicted", "count"]).sort_values("count", ascending=False)
    pairs.to_csv(kc.RES / "task5_kws_top_confusions.csv", index=False)

    # loudness slices (silence excluded: it is quiet by definition)
    rms = np.sqrt((wav ** 2).mean(axis=1))
    keep = y != kc.SILENCE
    q = pd.qcut(rms[keep], 4, labels=["quietest 25%", "quiet-mid", "loud-mid", "loudest 25%"])
    by_loud = pd.DataFrame({"slice": q, "correct": ~wrong[keep]}).groupby("slice", observed=True)["correct"].agg(["count", "mean"])
    by_loud.columns = ["n", "accuracy"]
    by_loud.round(4).to_csv(kc.RES / "task5_kws_loudness_slices.csv")

    # per-class accuracy under one bad condition of each corruption
    rng = lambda: np.random.default_rng(kc.SEED)  # noqa: E731
    worst = {
        "white noise 5 dB": kc.add_white_noise(wav, 5, rng()),
        "bg noise 5 dB": kc.add_bg_noise(wav, 5, rng(), noise),
        "gain 0.1": kc.apply_gain(wav, 0.1),
        "shift 300 ms": kc.time_shift(wav, 300, rng()),
        "low-pass 1000 Hz": kc.lowpass(wav, 1000),
    }
    cc = pd.DataFrame({"class": kc.CLASSES,
                       "clean": [float((pred[y == c] == c).mean()) for c in range(12)]})
    for name, xc in worst.items():
        pc = predict(xc).argmax(1)
        cc[name] = [float((pc[y == c] == c).mean()) for c in range(12)]
    cc.round(4).to_csv(kc.RES / "task5_kws_per_class_under_corruption.csv", index=False)

    print("\n=== per-class accuracy (clean), worst first ===")
    print(per_class.to_string(index=False))
    print("\n=== top 8 confusions ===")
    print(pairs.head(8).to_string(index=False))
    print("\n=== accuracy by loudness slice (without silence) ===")
    print(by_loud.round(4))
    print("\n=== per-class accuracy under corruption ===")
    print(cc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
