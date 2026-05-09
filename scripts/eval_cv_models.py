import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.common.dataset_io import load_and_standardize_csv
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

from app.common.text_clean import clean_text
from app.ml.model_specs import SPECS, build_pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "review-data.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

CV_REGISTRY_PATH = MODELS_DIR / "cv_registry.json"


def main(n_splits: int = 5, seed: int = 42) -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Put dataset at data/review-data.csv")

    df, _cfg = load_and_standardize_csv(DATA_PATH)

    X = df["text"].astype(str).map(clean_text).tolist()
    y = df["target"].astype(str).tolist()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    registry = {
        "n_total": len(df),
        "n_splits": n_splits,
        "seed": seed,
        "models": [],
        "best_by_f1_macro": None,
    }

    best_name = None
    best_f1 = -1.0

    for spec in SPECS:
        accs, f1_macros, f1_pos, f1_neg = [], [], [], []

        for train_idx, test_idx in skf.split(X, y):
            X_train = [X[i] for i in train_idx]
            y_train = [y[i] for i in train_idx]
            X_test = [X[i] for i in test_idx]
            y_test = [y[i] for i in test_idx]

            model = build_pipeline(spec)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            accs.append(accuracy_score(y_test, pred))
            f1_macros.append(f1_score(y_test, pred, average="macro"))
            # per-class F1 (helps interpret imbalance)
            f1_pos.append(f1_score(y_test, pred, labels=["positive"], average="macro"))
            f1_neg.append(f1_score(y_test, pred, labels=["negative"], average="macro"))

        out = {
            "model_name": spec.name,
            "model_description": spec.description,
            "n_splits": n_splits,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "f1_macro_mean": float(np.mean(f1_macros)),
            "f1_macro_std": float(np.std(f1_macros)),
            "f1_positive_mean": float(np.mean(f1_pos)),
            "f1_positive_std": float(np.std(f1_pos)),
            "f1_negative_mean": float(np.mean(f1_neg)),
            "f1_negative_std": float(np.std(f1_neg)),
        }

        # save per-model CV file
        per_path = MODELS_DIR / f"cv_{spec.name}.json"
        per_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

        registry["models"].append({
            "name": spec.name,
            "description": spec.description,
            "cv_file": per_path.name,
            "accuracy_mean": out["accuracy_mean"],
            "accuracy_std": out["accuracy_std"],
            "f1_macro_mean": out["f1_macro_mean"],
            "f1_macro_std": out["f1_macro_std"],
            "f1_positive_mean": out["f1_positive_mean"],
            "f1_negative_mean": out["f1_negative_mean"],
        })

        if out["f1_macro_mean"] > best_f1:
            best_f1 = out["f1_macro_mean"]
            best_name = spec.name

    registry["best_by_f1_macro"] = best_name
    CV_REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Saved:", CV_REGISTRY_PATH)
    print("Best by CV macro-F1:", best_name, best_f1)


if __name__ == "__main__":
    main()