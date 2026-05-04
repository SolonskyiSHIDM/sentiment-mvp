from pathlib import Path
from typing import Dict

import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from app.common.text_clean import clean_text

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "sentiment.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
ERRORS_PATH = MODELS_DIR / "errors.csv"

def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2)),
        ("clf", LinearSVC(class_weight="balanced"))
    ])

def train_from_csv(csv_path: Path, test_size: float = 0.2, seed: int = 42) -> Dict:
    df = pd.read_csv(csv_path)
    if not {"text", "target"}.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: text, target. Found: {list(df.columns)}")

    # делаем таблицу с raw/clean, чтобы потом сохранять ошибки
    data = pd.DataFrame({
        "text_raw": df["text"].astype(str),
        "text_clean": df["text"].astype(str).map(clean_text),
        "target": df["target"].astype(str),
    })

    train_df, test_df = train_test_split(
        data, test_size=test_size, random_state=seed, stratify=data["target"]
    )

    model = build_model()
    model.fit(train_df["text_clean"], train_df["target"])

    pred = model.predict(test_df["text_clean"])
    scores = model.decision_function(test_df["text_clean"])
    abs_scores = pd.Series(scores).abs().to_numpy()

    # сохраняем ошибки
    err_df = test_df.copy()
    err_df["pred"] = pred
    err_df["score"] = scores
    err_df["abs_score"] = abs_scores
    err_df["is_error"] = (err_df["pred"] != err_df["target"])
    (err_df[err_df["is_error"]]
        .sort_values("abs_score", ascending=False)
        .to_csv(ERRORS_PATH, index=False, encoding="utf-8"))

    metrics = {
        "n_total": int(len(data)),
        "test_size": float(test_size),
        "accuracy": float(accuracy_score(test_df["target"], pred)),
        "f1_macro": float(f1_score(test_df["target"], pred, average="macro")),
        "confusion_matrix_labels": ["negative", "positive"],
        "confusion_matrix": confusion_matrix(test_df["target"], pred, labels=["negative", "positive"]).tolist(),
        "report": classification_report(test_df["target"], pred, digits=4, output_dict=True),
        "errors_csv": str(ERRORS_PATH.name),
    }

    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics