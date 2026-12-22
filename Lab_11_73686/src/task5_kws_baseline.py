"""Task 5, project model, step 1: train the keyword-spotting baseline.

Run from Lab_11_73686/ :   python src/task5_kws_baseline.py
Needs: torch, numpy, scipy, pandas, matplotlib. The first run downloads Speech Commands v2 (about 2.3 GB)
into data/ and builds a cache, so it takes a while. Quick check of the whole code path:
python src/task5_kws_baseline.py --epochs 1   (still needs the download)
"""
import argparse
import json

import numpy as np

import kws_common as kc
import kws_model as km


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=1500, help="max training clips per class")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--data-dir", default=str(kc.DATA))
    args = ap.parse_args()

    d = kc.build_dataset(args.data_dir, args.per_class)
    stats = kc.feature_stats(d["x_train"])
    print(f"feature mean/std: {stats[0]:.3f} / {stats[1]:.3f}")

    model = km.train(d["x_train"], d["y_train"], d["x_val"], d["y_val"], stats, args.epochs)
    path = kc.RES / "kws_baseline.pt"
    km.save(model, path, stats)

    probs = km.predict_probs(model, d["x_test"].astype(np.float32) / 32768, stats)
    pred, y = probs.argmax(1), d["y_test"]
    metrics = {
        "test_accuracy": round(float((pred == y).mean()), 4),
        "test_macro_f1": round(kc.macro_f1(y, pred), 4),
        "n_test": int(len(y)),
        "n_params": km.n_params(model),
        "model_size_mb": round(path.stat().st_size / 1e6, 3),
        "epochs": args.epochs,
        "per_class_train": args.per_class,
        "seed": kc.SEED,
    }
    (kc.RES / "task5_kws_baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
