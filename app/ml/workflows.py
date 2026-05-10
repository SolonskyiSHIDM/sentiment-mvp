from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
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
from app.ml.train import train_all_from_csv

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Temporary cache file used to feed the existing training pipeline (expects columns: text, target)
DEFAULT_PREP_TRAIN_CSV = ROOT / "data" / "_prepared_for_training.csv"

CV_REGISTRY_PATH = MODELS_DIR / "cv_registry.json"
ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.txt"


def _ensure_prepared(
    raw_csv_path: Path,
    dataset_config_path: Path,
    cleaning_config_path: Path,
) -> Path:
    """Ensure prepared dataset exists and return path to prepared.csv."""
    if not prepared_exists(raw_csv_path, dataset_config_path, cleaning_config_path):
        build_prepared_dataset(raw_csv_path, dataset_config_path, cleaning_config_path)
    prep_csv, _ = get_current_prepared_paths(raw_csv_path, dataset_config_path, cleaning_config_path)
    return prep_csv


def run_train_all(
    raw_csv_path: Path,
    dataset_config_path: Path = DATASET_CONFIG_PATH,
    cleaning_config_path: Path = CLEANING_CONFIG_PATH,
    test_size: float = 0.2,
    seed: int = 42,
) -> Dict:
    """
    Train all model specs using *prepared* (cleaned) dataset.

    - Uses app/common/prepared_data.py to apply cleaning ONCE and cache it.
    - Delegates actual training/metrics/artifacts writing to train_all_from_csv(...).
    """
    prep_csv = _ensure_prepared(raw_csv_path, dataset_config_path, cleaning_config_path)
    df_p = load_prepared_dataset(prep_csv)

    # train_all_from_csv expects columns: text, target
    df_train = df_p[["text_clean", "target"]].rename(columns={"text_clean": "text"})

    DEFAULT_PREP_TRAIN_CSV.parent.mkdir(exist_ok=True)
    df_train.to_csv(DEFAULT_PREP_TRAIN_CSV, index=False, encoding="utf-8")

    return train_all_from_csv(DEFAULT_PREP_TRAIN_CSV, test_size=test_size, seed=seed)


def run_cv_models(
    raw_csv_path: Path,
    dataset_config_path: Path = DATASET_CONFIG_PATH,
    cleaning_config_path: Path = CLEANING_CONFIG_PATH,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict:
    """
    Run stratified k-fold cross-validation for all SPECS using prepared (cleaned) texts.
    Writes:
      - models/cv_<spec>.json
      - models/cv_registry.json
    """
    prep_csv = _ensure_prepared(raw_csv_path, dataset_config_path, cleaning_config_path)
    df_p = load_prepared_dataset(prep_csv)

    X = df_p["text_clean"].astype(str).tolist()
    y = df_p["target"].astype(str).tolist()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    registry: Dict = {
        "n_total": int(len(df_p)),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "models": [],
        "best_by_f1_macro": None,
    }

    best_name: Optional[str] = None
    best_f1: float = -1.0

    for spec in SPECS:
        accs, f1_macros = [], []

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

        out = {
            "model_name": spec.name,
            "model_description": spec.description,
            "n_splits": int(n_splits),
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "f1_macro_mean": float(np.mean(f1_macros)),
            "f1_macro_std": float(np.std(f1_macros)),
        }

        per_path = MODELS_DIR / f"cv_{spec.name}.json"
        per_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

        registry["models"].append(
            {
                "name": spec.name,
                "description": spec.description,
                "cv_file": per_path.name,
                "accuracy_mean": out["accuracy_mean"],
                "accuracy_std": out["accuracy_std"],
                "f1_macro_mean": out["f1_macro_mean"],
                "f1_macro_std": out["f1_macro_std"],
            }
        )

        if out["f1_macro_mean"] > best_f1:
            best_f1 = out["f1_macro_mean"]
            best_name = spec.name

    registry["best_by_f1_macro"] = best_name
    CV_REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry


def set_active_model(model_name: str) -> None:
    ACTIVE_MODEL_PATH.write_text(model_name, encoding="utf-8")


def set_active_best_by_cv() -> str:
    if not CV_REGISTRY_PATH.exists():
        raise FileNotFoundError("cv_registry.json not found. Run CV first.")
    cvreg = json.loads(CV_REGISTRY_PATH.read_text(encoding="utf-8"))
    best = cvreg.get("best_by_f1_macro")
    if not best:
        raise ValueError("best_by_f1_macro is missing in cv_registry.json.")
    set_active_model(best)
    return best
