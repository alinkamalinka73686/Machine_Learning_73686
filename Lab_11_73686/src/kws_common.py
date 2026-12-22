"""Shared code for the individual-project model of Lab 11, Task 5: keyword spotting.

Data: Google Speech Commands v2 (English). The 10 commands of the project proposal
(beli, xeyr, yuxari, asagi, sol, sag, yandir, sondur, dayan, get) are represented here by their
English counterparts in this dataset (yes, no, up, down, left, right, on, off, stop, go), because
the Azerbaijani recordings of the proposal have not been collected yet. Plus "silence" and
"unknown" = 12 classes, as in the proposal.

This file needs only numpy, scipy, pandas and matplotlib (no torch). The model is in kws_model.py.
"""
import tarfile
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data"
RES.mkdir(exist_ok=True)

URL = "https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SR = 16000
SEED = 42
COMMANDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CLASSES = COMMANDS + ["silence", "unknown"]
SILENCE, UNKNOWN = 10, 11


# ---------------------------------------------------------------- data
def ensure_dataset(data_dir=DATA):
    """Download (about 2.3 GB) and extract Speech Commands v2 if it is not there yet."""
    data_dir = Path(data_dir)
    root = data_dir / "speech_commands_v0.02"
    if (root / "testing_list.txt").exists():
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / "speech_commands_v0.02.tar.gz"
    if not tar_path.exists():
        print(f"downloading {URL} (about 2.3 GB) ...", flush=True)

        def hook(block, size, total):
            if total > 0 and block % 3000 == 0:
                print(f"  {min(100, block * size * 100 / total):.0f}%", flush=True)

        part = Path(str(tar_path) + ".part")
        urllib.request.urlretrieve(URL, part, hook)
        part.replace(tar_path)
    print("extracting (this takes a few minutes, about 105,000 small files) ...", flush=True)
    root.mkdir(exist_ok=True)
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(root, filter="data")
        except TypeError:  # older Python without the filter argument
            tf.extractall(root)
    return root


def read_wav(path):
    sr, x = wavfile.read(path)
    assert sr == SR, f"{path}: expected {SR} Hz, got {sr}"
    if x.dtype != np.int16:
        x = (x.astype(np.float32) * 32767).astype(np.int16)
    out = np.zeros(SR, np.int16)
    n = min(len(x), SR)
    out[:n] = x[:n]
    return out


def build_dataset(data_dir=DATA, per_class=1500, seed=SEED):
    """Return a dict of arrays: x_train/x_val/x_test (int16, N x 16000), y_* (int64) and
    noise_train/noise_val/noise_test (int16, 1-D background noise for each split).

    Train: at most `per_class` clips for each of the 10 commands, "unknown" and "silence".
    Val/test: all command clips of the official (speaker-disjoint) lists, "unknown" and "silence"
    with as many clips as an average command class. Cached in data/kws_cache_<per_class>.npz.
    """
    data_dir = Path(data_dir)
    cache = data_dir / f"kws_cache_{per_class}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    root = ensure_dataset(data_dir)
    rng = np.random.default_rng(seed)
    val_set = set((root / "validation_list.txt").read_text().split())
    test_set = set((root / "testing_list.txt").read_text().split())

    labels = list(range(10)) + [UNKNOWN]
    paths = {s: {c: [] for c in labels} for s in ("train", "val", "test")}
    words = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    for w in words:
        label = COMMANDS.index(w) if w in COMMANDS else UNKNOWN
        for f in sorted((root / w).glob("*.wav")):
            rel = f"{w}/{f.name}"
            split = "test" if rel in test_set else "val" if rel in val_set else "train"
            paths[split][label].append(f)

    # background noise: first 70% of each file for training, next 15% validation, last 15% test
    noise = {"train": [], "val": [], "test": []}
    for f in sorted((root / "_background_noise_").glob("*.wav")):
        sr, x = wavfile.read(f)
        assert sr == SR
        n = len(x)
        a, b = int(0.7 * n), int(0.85 * n)
        noise["train"].append(x[:a])
        noise["val"].append(x[a:b])
        noise["test"].append(x[b:])

    def make_silence(split, n):
        out = []
        for _ in range(n):
            piece = noise[split][rng.integers(len(noise[split]))]
            s = int(rng.integers(0, len(piece) - SR))
            out.append((piece[s:s + SR].astype(np.float32) * rng.uniform(0.05, 1.0)).astype(np.int16))
        return out

    out = {}
    for split in ("train", "val", "test"):
        if split == "train":
            n_other = per_class
        else:
            n_other = int(round(np.mean([len(paths[split][c]) for c in range(10)])))
        xs, ys = [], []
        for c in labels:
            files = paths[split][c]
            cap = per_class if split == "train" else (len(files) if c < 10 else n_other)
            if len(files) > cap:
                files = [files[i] for i in sorted(rng.choice(len(files), cap, replace=False))]
            for f in files:
                xs.append(read_wav(f))
                ys.append(c)
        for x in make_silence(split, n_other):
            xs.append(x)
            ys.append(SILENCE)
        out[f"x_{split}"] = np.stack(xs)
        out[f"y_{split}"] = np.array(ys, np.int64)
        out[f"noise_{split}"] = np.concatenate(noise[split]).astype(np.int16)
        print(f"{split}: {len(xs)} clips, per class {np.bincount(ys, minlength=12).tolist()}")

    np.savez(cache, **out)
    return out


# ---------------------------------------------------------------- features (numpy only)
N_FFT, HOP, N_MELS = 512, 160, 40


def _mel_filterbank():
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    hz = mel2hz(np.linspace(hz2mel(20.0), hz2mel(7600.0), N_MELS + 2))
    bins = np.fft.rfftfreq(N_FFT, 1 / SR)
    fb = np.zeros((N_MELS, len(bins)), np.float32)
    for i in range(N_MELS):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)))
    return fb


_FB = _mel_filterbank()
_WIN = np.hanning(N_FFT).astype(np.float32)


def logmel(x):
    """x: N x 16000 float32 in [-1, 1]  ->  N x 1 x 40 x 101 log-mel features."""
    xp = np.pad(x, ((0, 0), (N_FFT // 2, N_FFT // 2)))
    frames = np.lib.stride_tricks.sliding_window_view(xp, N_FFT, axis=1)[:, ::HOP]
    spec = np.fft.rfft(frames * _WIN, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ _FB.T
    return np.log(mel + 1e-6).transpose(0, 2, 1)[:, None].astype(np.float32)


def feature_stats(x_train):
    """Mean and std of the log-mel features of (a subset of) the clean training clips."""
    idx = np.linspace(0, len(x_train) - 1, min(2000, len(x_train))).astype(int)
    f = logmel(x_train[idx].astype(np.float32) / 32768)
    return float(f.mean()), float(f.std())


def macro_f1(y, pred, k=len(CLASSES)):
    scores = []
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(scores))


# ---------------------------------------------------------------- corruptions (x: N x 16000 float32)
def _scale_noise(x, noise, snr_db):
    p_sig = (x ** 2).mean(axis=1, keepdims=True) + 1e-10
    p_noi = (noise ** 2).mean(axis=1, keepdims=True) + 1e-10
    scale = np.sqrt(p_sig / (p_noi * 10 ** (snr_db / 10)))
    return np.clip(x + scale * noise, -1, 1).astype(np.float32)


def add_white_noise(x, snr_db, rng):
    if np.ndim(snr_db) == 0 and snr_db >= 100:  # 100 = "clean"
        return x
    return _scale_noise(x, rng.standard_normal(x.shape).astype(np.float32), snr_db)


def add_bg_noise(x, snr_db, rng, noise):
    """Mix random 1-second pieces of recorded background noise (1-D float array) at the given SNR."""
    if np.ndim(snr_db) == 0 and snr_db >= 100:
        return x
    starts = rng.integers(0, len(noise) - SR, len(x))
    n = np.stack([noise[s:s + SR] for s in starts])
    return _scale_noise(x, n, snr_db)


def apply_gain(x, g):
    return np.clip(x * g, -1, 1).astype(np.float32)


def time_shift(x, ms, rng):
    """Move every clip by `ms` milliseconds, to the left or to the right (random), zero-filled."""
    if ms == 0:
        return x
    n = int(ms * SR / 1000)
    out = np.zeros_like(x)
    left = rng.random(len(x)) < 0.5
    out[left, :SR - n] = x[left, n:]
    out[~left, n:] = x[~left, :SR - n]
    return out


def lowpass(x, cutoff):
    if cutoff >= SR // 2:
        return x
    spec = np.fft.rfft(x, axis=1)
    spec[:, np.fft.rfftfreq(x.shape[1], 1 / SR) > cutoff] = 0
    return np.fft.irfft(spec, n=x.shape[1], axis=1).astype(np.float32)


def make_experiments(noise):
    """name -> (levels, fn(x, level, rng)). `noise` = 1-D float32 background noise of the test split."""
    return {
        "White noise (SNR dB)": ([100, 30, 20, 10, 5, 0], lambda x, v, r: add_white_noise(x, v, r)),
        "Background noise (SNR dB)": ([100, 30, 20, 10, 5, 0], lambda x, v, r: add_bg_noise(x, v, r, noise)),
        "Volume (gain)": ([0.1, 0.25, 0.5, 1.0, 2.0, 4.0], lambda x, v, r: apply_gain(x, v)),
        "Time shift (ms)": ([0, 100, 200, 300, 400], time_shift),
        "Low-pass (cutoff Hz)": ([8000, 4000, 2000, 1000, 500], lambda x, v, r: lowpass(x, v)),
    }


def run_grid(predictors, wav, y, experiments, seed=SEED):
    """predictors: name -> fn(wav) -> probabilities. Returns a table with one accuracy column per name."""
    rows = []
    for name, (levels, fn) in experiments.items():
        for lv in levels:
            xc = fn(wav, lv, np.random.default_rng(seed))
            row = {"corruption": name, "level": lv}
            for m, predict in predictors.items():
                row[m] = round(float((predict(xc).argmax(1) == y).mean()), 4)
            rows.append(row)
            print(name, lv, {m: row[m] for m in predictors}, flush=True)
    return pd.DataFrame(rows)


def plot_grid(df, models, path):
    names = list(dict.fromkeys(df["corruption"]))
    fig, axes = plt.subplots(1, len(names), figsize=(3.8 * len(names), 3.6))
    for ax, n in zip(axes, names):
        sub = df[df["corruption"] == n]
        pos = list(range(len(sub)))
        for m in models:
            ax.plot(pos, sub[m], marker="o", label=m)
        ax.set_xticks(pos)
        ax.set_xticklabels(["clean" if lv == 100 else f"{lv:g}" for lv in sub["level"]], fontsize=8)
        ax.set_title(n, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    if len(models) > 1:
        axes[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- training-time augmentation
def _shift_each(x, rng, max_ms):
    out = np.zeros_like(x)
    for i in range(len(x)):
        n = int(rng.integers(0, int(max_ms * SR / 1000) + 1))
        if rng.random() < 0.5:
            out[i, :SR - n] = x[i, n:]
        else:
            out[i, n:] = x[i, :SR - n]
    return out


def make_augment(kinds, noise_train):
    """Return augment(wav, rng). Every sample is left clean or gets ONE of the chosen augmentations,
    all options with equal probability. kinds: subset of noise, gain, shift, lowpass.
    noise: SNR 0-20 dB, white or recorded background noise.  gain: x0.1 - x4.
    shift: up to 300 ms.  lowpass: cutoff 500-4000 Hz."""
    nz = noise_train.astype(np.float32) / 32768

    def augment(x, rng):
        mode = rng.integers(0, len(kinds) + 1, len(x))
        out = x.copy()
        for k, kind in enumerate(kinds, start=1):
            sel = np.where(mode == k)[0]
            if len(sel) == 0:
                continue
            sub = x[sel]
            if kind == "noise":
                snr = rng.uniform(0, 20, (len(sel), 1)).astype(np.float32)
                if rng.random() < 0.5:
                    sub = _scale_noise(sub, rng.standard_normal(sub.shape).astype(np.float32), snr)
                else:
                    sub = add_bg_noise(sub, snr, rng, nz)
            elif kind == "gain":
                sub = apply_gain(sub, (10 ** rng.uniform(-1, 0.6, (len(sel), 1))).astype(np.float32))
            elif kind == "shift":
                sub = _shift_each(sub, rng, 300)
            elif kind == "lowpass":
                sub = lowpass(sub, float(rng.uniform(500, 4000)))
            out[sel] = sub
        return out

    return augment
