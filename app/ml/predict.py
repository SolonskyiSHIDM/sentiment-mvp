from pathlib import Path
from typing import Dict

import joblib
from sklearn.pipeline import Pipeline

from app.common.text_clean import clean_text

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.txt"

def _active_model_name() -> str:
    if ACTIVE_MODEL_PATH.exists():
        return ACTIVE_MODEL_PATH.read_text(encoding="utf-8").strip()
    return "char_svm"

def load_model() -> Pipeline:
    name = _active_model_name()
    model_path = MODELS_DIR / f"{name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run training.")
    return joblib.load(model_path)

def predict_one(model: Pipeline, text: str) -> Dict:
    x = [clean_text(text)]
    label = model.predict(x)[0]

    # confidence: if predict_proba exists -> real probability for predicted class
    clf = model.named_steps.get("clf", None)
    if clf is not None and hasattr(clf, "predict_proba"):
        proba = model.predict_proba(x)[0]
        classes = list(model.classes_)
        conf = float(proba[classes.index(label)])
        score = float(proba[classes.index("positive")] - proba[classes.index("negative")]) if "positive" in classes and "negative" in classes else float(max(proba))
        return {"label": label, "confidence": conf, "score": score}

    # fallback for LinearSVC: pseudo-confidence from decision_function
    score = float(model.decision_function(x)[0])
    import math
    confidence = 1.0 / (1.0 + math.exp(-abs(score)))
    return {"label": label, "confidence": confidence, "score": score, "note": "pseudo-confidence"}