import hashlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LAB8 = Path(__file__).resolve().parents[1]
LAB4 = LAB8.parent / "Lab_04_73686"
sys.path.insert(0, str(LAB4 / "src"))

from clean import CAT_COLS, NUM_COLS
from features import NEW_COLS

data_file = LAB4 / "results" / "processed.csv"
df = pd.read_csv(data_file)
train = df[df["split"] == "train"]
test = df[df["split"] == "test"]
features = NUM_COLS + NEW_COLS + CAT_COLS

model = Pipeline([
    ("pre", ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS + NEW_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(train[features], train["income"])
pred = model.predict(test[features])

results = LAB8 / "results"
results.mkdir(exist_ok=True)
joblib.dump(model, results / "baseline_model.joblib")

metrics = {
    "model": "LogisticRegression",
    "dataset": "UCI Adult (Lab 4 pipeline)",
    "train_rows": len(train),
    "test_rows": len(test),
    "accuracy": round(accuracy_score(test["income"], pred), 4),
    "f1": round(f1_score(test["income"], pred, pos_label=">50K"), 4),
    "data_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
    "sklearn_version": sklearn.__version__,
}
(results / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
