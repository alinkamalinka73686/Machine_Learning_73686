import os
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(RES_DIR, exist_ok=True)

SEED = 0
SENSITIVE = ["sex", "race"]


def load_adult():
    d = fetch_openml("adult", version=2, as_frame=True, data_home=DATA_DIR)
    X = d.data.copy()
    y = (d.target.astype(str).str.strip().str.startswith(">50K")).astype(int)
    X = X.replace("?", np.nan)
    return X, y


def build_pipeline(X):
    feats = X.drop(columns=SENSITIVE)
    num = feats.select_dtypes(include=["number"]).columns.tolist()
    cat = [c for c in feats.columns if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def group_metrics(y_true, y_pred, groups):
    rows = []
    for g in sorted(pd.unique(groups)):
        m = groups == g
        yt, yp = y_true[m], y_pred[m]
        pos, neg = yt == 1, yt == 0
        rows.append({
            "group": g,
            "n": int(m.sum()),
            "accuracy": (yt == yp).mean(),
            "positive_rate": yp.mean(),
            "TPR": yp[pos].mean() if pos.any() else np.nan,
            "FPR": yp[neg].mean() if neg.any() else np.nan,
        })
    return pd.DataFrame(rows)


def fairness_summary(df):
    dp = df["positive_rate"].max() - df["positive_rate"].min()
    eo = max(df["TPR"].max() - df["TPR"].min(), df["FPR"].max() - df["FPR"].min())
    return dp, eo


def fit_group_thresholds(scores, y_true, groups, target_tpr, min_pos=50):
    th = {}
    for g in pd.unique(groups):
        m = groups == g
        s_pos = scores[m & (y_true == 1)]
        th[g] = np.quantile(s_pos, 1 - target_tpr) if len(s_pos) >= min_pos else 0.5
    return th


def apply_thresholds(scores, groups, th):
        return np.array([int(s >= th.get(g, 0.5)) for s, g in zip(scores, groups)])


if __name__ == "__main__":
    X, y = load_adult()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    Xtr, Xval, ytr, yval = train_test_split(Xtr, ytr, test_size=0.25, random_state=SEED, stratify=ytr)

    model = build_pipeline(X)
    model.fit(Xtr, ytr)

    s_val = model.predict_proba(Xval)[:, 1]
    s_te = model.predict_proba(Xte)[:, 1]
    yte_a = yte.to_numpy()
    yval_a = yval.to_numpy()

    base_pred = (s_te >= 0.5).astype(int)
    base_acc = (base_pred == yte_a).mean()

    all_rows = []
    summary = []

    for attr in SENSITIVE:
        gte = Xte[attr].astype(str).to_numpy()
        gval = Xval[attr].astype(str).to_numpy()

        before = group_metrics(yte_a, base_pred, gte)
        before.insert(0, "stage", "baseline")
        before.insert(1, "attribute", attr)
        dp0, eo0 = fairness_summary(before)

        overall_tpr = base_pred[yte_a == 1].mean()
        th = fit_group_thresholds(s_val, yval_a, gval, target_tpr=overall_tpr)
        mit_pred = apply_thresholds(s_te, gte, th)
        mit_acc = (mit_pred == yte_a).mean()

        after = group_metrics(yte_a, mit_pred, gte)
        after.insert(0, "stage", "per-group thresholds")
        after.insert(1, "attribute", attr)
        dp1, eo1 = fairness_summary(after)

        all_rows += [before, after]
        summary.append({"attribute": attr, "stage": "baseline", "accuracy": base_acc, "DP_diff": dp0, "EO_diff": eo0})
        summary.append({"attribute": attr, "stage": "per-group thresholds", "accuracy": mit_acc, "DP_diff": dp1, "EO_diff": eo1})

    table = pd.concat(all_rows, ignore_index=True).round(4)
    summ = pd.DataFrame(summary).round(4)

    table.to_csv(os.path.join(RES_DIR, "task3_group_metrics.csv"), index=False)
    summ.to_csv(os.path.join(RES_DIR, "task3_fairness_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print()
    print(summ.to_string(index=False))