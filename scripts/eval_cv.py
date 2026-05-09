import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.common.dataset_io import load_and_standardize_csv
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

from app.common.text_clean import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "review-data.csv"
OUT_PATH = ROOT / "models" / "cv_metrics.json"

def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2)),
        ("clf", LinearSVC(class_weight="balanced"))
    ])

def main():
    df = pd.read_csv(DATA_PATH)
    X = df["text"].astype(str).map(clean_text).tolist()
    y = df["target"].astype(str).tolist()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accs, f1s = [], []
    for train_idx, test_idx in skf.split(X, y):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test  = [X[i] for i in test_idx]
        y_test  = [y[i] for i in test_idx]

        model = build_model()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        accs.append(accuracy_score(y_test, pred))
        f1s.append(f1_score(y_test, pred, average="macro"))

    out = {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
        "n_splits": 5
    }

    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", OUT_PATH)

if __name__ == "__main__":
    main()