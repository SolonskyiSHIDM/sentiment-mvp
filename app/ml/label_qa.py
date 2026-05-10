from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from app.common.dataset_io import DATASET_CONFIG_PATH
from app.common.text_clean import CLEANING_CONFIG_PATH
from app.common.prepared_data import (
    build_prepared_dataset,
    prepared_exists,
    get_current_prepared_paths,
    load_prepared_dataset,
)
from app.ml.model_specs import SPECS, build_pipeline

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

def _get_spec(name: str):
    for s in SPECS:
        if s.name == name:
            return s
    raise ValueError(f"Unknown model spec: {name}. Available: {[s.name for s in SPECS]}")

def _score_model(model, X: list[str]) -> np.ndarray:
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return np.asarray(scores, dtype=float)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        # signed score: positive - negative
        return np.asarray(proba[:, 1] - proba[:, 0], dtype=float)
    # fallback (rare)
    pred = model.predict(X)
    return np.asarray([1.0 if p == "positive" else -1.0 for p in pred], dtype=float)

def build_oof_label_queue(
    raw_csv_path: Path,
    model_name: str = "char_svm",
    dataset_config_path: Path = DATASET_CONFIG_PATH,
    cleaning_config_path: Path = CLEANING_CONFIG_PATH,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """
    Build OOF predictions for all rows (each row predicted by model NOT trained on it).
    Writes:
      - models/oof_preds_<model>.csv
      - models/oof_errors_<model>.csv
    Returns (preds_path, errors_path)
    """
    # ensure prepared exists
    if not prepared_exists(raw_csv_path, dataset_config_path, cleaning_config_path):
        build_prepared_dataset(raw_csv_path, dataset_config_path, cleaning_config_path)

    prep_csv, _ = get_current_prepared_paths(raw_csv_path, dataset_config_path, cleaning_config_path)
    df = load_prepared_dataset(prep_csv)

    required = {"source_row_id", "text_raw", "text_clean", "target", "applied_rules"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"prepared.csv missing columns: {sorted(list(missing))}")

    spec = _get_spec(model_name)

    X = df["text_clean"].astype(str).tolist()
    y = df["target"].astype(str).tolist()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    pred_all = np.empty(len(df), dtype=object)
    score_all = np.zeros(len(df), dtype=float)
    fold_all = np.zeros(len(df), dtype=int)

    for fold_idx, (tr, te) in enumerate(skf.split(X, y), start=1):
        X_tr = [X[i] for i in tr]
        y_tr = [y[i] for i in tr]
        X_te = [X[i] for i in te]

        model = build_pipeline(spec)
        model.fit(X_tr, y_tr)

        pred = model.predict(X_te)
        score = _score_model(model, X_te)

        pred_all[te] = pred
        score_all[te] = score
        fold_all[te] = fold_idx

    out = df[["source_row_id", "text_raw", "text_clean", "applied_rules", "target"]].copy()
    out["pred"] = pred_all
    out["score"] = score_all
    out["abs_score"] = np.abs(score_all)
    out["fold"] = fold_all
    out["is_error"] = out["pred"].astype(str) != out["target"].astype(str)

    preds_path = MODELS_DIR / f"oof_preds_{model_name}.csv"
    errs_path = MODELS_DIR / f"oof_errors_{model_name}.csv"

    out.to_csv(preds_path, index=False, encoding="utf-8")
    out[out["is_error"]].sort_values("abs_score", ascending=False).to_csv(errs_path, index=False, encoding="utf-8")

    # маленький summary на будущее
    summary = {
        "model": model_name,
        "n_total": int(len(out)),
        "n_errors": int(out["is_error"].sum()),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "prepared_csv": str(prep_csv),
        "oof_preds": preds_path.name,
        "oof_errors": errs_path.name,
    }
    (MODELS_DIR / f"oof_summary_{model_name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return preds_path, errs_path