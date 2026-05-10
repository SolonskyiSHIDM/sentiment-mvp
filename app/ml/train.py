import json
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

from app.common.dataset_io import load_and_standardize_csv
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from app.common.text_clean import clean_text
from app.ml.model_specs import SPECS, build_pipeline

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODELS_DIR.mkdir(exist_ok=True)

REGISTRY_PATH = MODELS_DIR / "registry.json"
ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.txt"


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "text_raw": df["text"].astype(str),
        "text_clean": df["text"].astype(str).map(clean_text),
        "target": df["target"].astype(str),
    })


def train_all_from_csv(csv_path: Path, test_size: float = 0.2, seed: int = 42) -> Dict:
    df_std, _cfg = load_and_standardize_csv(csv_path)
    data = _prepare_df(df_std)

    train_df, test_df = train_test_split(
        data, test_size=test_size, random_state=seed, stratify=data["target"]
    )

    registry = {
        "n_total": int(len(data)),
        "test_size": float(test_size),
        "seed": int(seed),
        "models": [],
        "best_model": None,
    }

    best_name = None
    best_f1 = -1.0

    for spec in SPECS:
        model = build_pipeline(spec)
        model.fit(train_df["text_clean"], train_df["target"])

        pred = model.predict(test_df["text_clean"])

        # decision scores if available (for sorting errors)
        if hasattr(model, "decision_function"):
            scores = model.decision_function(test_df["text_clean"])
        else:
            # for logreg: use proba as "score-like"
            proba = model.predict_proba(test_df["text_clean"])
            # score = proba(positive) - proba(negative)
            scores = (proba[:, 1] - proba[:, 0])

        abs_scores = pd.Series(scores).abs().to_numpy()

        model_path = MODELS_DIR / f"{spec.name}.joblib"
        metrics_path = MODELS_DIR / f"metrics_{spec.name}.json"
        errors_path = MODELS_DIR / f"errors_{spec.name}.csv"

        # save errors
        err_df = test_df.copy()
        err_df["pred"] = pred
        err_df["score"] = scores
        err_df["abs_score"] = abs_scores
        err_df["is_error"] = (err_df["pred"] != err_df["target"])
        (err_df[err_df["is_error"]]
            .sort_values("abs_score", ascending=False)
            .to_csv(errors_path, index=False, encoding="utf-8"))

        metrics = {
            "model_name": spec.name,
            "model_description": spec.description,
            "n_total": int(len(data)),
            "test_size": float(test_size),
            "accuracy": float(accuracy_score(test_df["target"], pred)),
            "f1_macro": float(f1_score(test_df["target"], pred, average="macro")),
            "confusion_matrix_labels": ["negative", "positive"],
            "confusion_matrix": confusion_matrix(test_df["target"], pred, labels=["negative", "positive"]).tolist(),
            "report": classification_report(test_df["target"], pred, digits=4, output_dict=True),
            "errors_csv": errors_path.name,
        }

        joblib.dump(model, model_path)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        registry["models"].append({
            "name": spec.name,
            "description": spec.description,
            "model_file": model_path.name,
            "metrics_file": metrics_path.name,
            "errors_file": errors_path.name,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
        })

        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_name = spec.name

    registry["best_model"] = best_name
    REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    # set active model to best by holdout macro-F1
    ACTIVE_MODEL_PATH.write_text(best_name or "char_svm", encoding="utf-8")

    return registry

def train_all_from_prepared(prepared_csv: Path, test_size: float = 0.2, seed: int = 42) -> Dict:
    df_p = pd.read_csv(prepared_csv)

    required = {"source_row_id", "text_raw", "text_clean", "target"}
    missing = required - set(df_p.columns)
    if missing:
        raise ValueError(f"prepared.csv missing columns: {sorted(list(missing))}")

    # optional
    if "applied_rules" not in df_p.columns:
        df_p["applied_rules"] = ""

    data = df_p[["source_row_id", "text_raw", "text_clean", "target", "applied_rules"]].copy()

    train_df, test_df = train_test_split(
        data, test_size=test_size, random_state=seed, stratify=data["target"]
    )

    registry = {
        "n_total": int(len(data)),
        "test_size": float(test_size),
        "seed": int(seed),
        "models": [],
        "best_model": None,
    }

    best_name = None
    best_f1 = -1.0

    for spec in SPECS:
        model = build_pipeline(spec)
        model.fit(train_df["text_clean"], train_df["target"])
        pred = model.predict(test_df["text_clean"])

        if hasattr(model, "decision_function"):
            scores = model.decision_function(test_df["text_clean"])
        else:
            proba = model.predict_proba(test_df["text_clean"])
            scores = (proba[:, 1] - proba[:, 0])

        abs_scores = pd.Series(scores).abs().to_numpy()

        model_path = MODELS_DIR / f"{spec.name}.joblib"
        metrics_path = MODELS_DIR / f"metrics_{spec.name}.json"
        errors_path = MODELS_DIR / f"errors_{spec.name}.csv"

        err_df = test_df.copy()
        err_df["pred"] = pred
        err_df["score"] = scores
        err_df["abs_score"] = abs_scores
        err_df["is_error"] = (err_df["pred"] != err_df["target"])

        # keep only errors
        (err_df[err_df["is_error"]]
            .sort_values("abs_score", ascending=False)
            .to_csv(errors_path, index=False, encoding="utf-8"))

        metrics = {
            "model_name": spec.name,
            "model_description": spec.description,
            "n_total": int(len(data)),
            "test_size": float(test_size),
            "accuracy": float(accuracy_score(test_df["target"], pred)),
            "f1_macro": float(f1_score(test_df["target"], pred, average="macro")),
            "confusion_matrix_labels": ["negative", "positive"],
            "confusion_matrix": confusion_matrix(test_df["target"], pred, labels=["negative", "positive"]).tolist(),
            "report": classification_report(test_df["target"], pred, digits=4, output_dict=True),
            "errors_csv": errors_path.name,
        }

        joblib.dump(model, model_path)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        registry["models"].append({
            "name": spec.name,
            "description": spec.description,
            "model_file": model_path.name,
            "metrics_file": metrics_path.name,
            "errors_file": errors_path.name,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
        })

        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_name = spec.name

    registry["best_model"] = best_name
    REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    ACTIVE_MODEL_PATH.write_text(best_name or "char_svm", encoding="utf-8")
    return registry