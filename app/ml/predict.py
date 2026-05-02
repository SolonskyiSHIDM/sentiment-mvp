from pathlib import Path
from typing import Dict

import joblib
from sklearn.pipeline import Pipeline

from app.common.text_clean import clean_text

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_PATH = MODELS_DIR / "sentiment.joblib"

def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python scripts/ingest_and_train.py")
    return joblib.load(MODEL_PATH)

def predict_one(model: Pipeline, text: str) -> Dict:
    x = [clean_text(text)]
    label = model.predict(x)[0]
    score = float(model.decision_function(x)[0])
    import math
    confidence = 1.0 / (1.0 + math.exp(-abs(score)))
    return {"label": label, "confidence": confidence, "score": score}
