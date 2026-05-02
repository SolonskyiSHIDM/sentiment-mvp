import json
from pathlib import Path
from typing import Dict, Tuple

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

def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2)),
        ("clf", LinearSVC(class_weight="balanced"))
    ])

def prepare_xy(df: pd.DataFrame) -> Tuple[list, list]:
    x = df["text"].astype(str).map(clean_text).tolist()
    y = df["target"].astype(str).tolist()
    return x, y

def train_from_csv(csv_path: Path, test_size: float = 0.2, seed: int = 42) -> Dict:
    df = pd.read_csv(csv_path)
    if not {"text", "target"}.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: text, target. Found: {list(df.columns)}")

    X, y = prepare_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    model = build_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "n_total": len(df),
        "test_size": test_size,
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "confusion_matrix_labels": ["negative", "positive"],
        "confusion_matrix": confusion_matrix(y_test, pred, labels=["negative", "positive"]).tolist(),
        "report": classification_report(y_test, pred, digits=4, output_dict=True),
    }

    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
