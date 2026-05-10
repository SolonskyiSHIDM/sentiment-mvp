from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_CONFIG_PATH = PROJECT_ROOT / "config" / "dataset.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "text_col": "text",
    "label_col": "target",
    "positive_values": ["positive", "pos", "1", 1, True, "true", "yes"],
    "negative_values": ["negative", "neg", "0", 0, False, "false", "no"],
}


def load_dataset_config(path: Path = DATASET_CONFIG_PATH) -> Dict[str, Any]:
    if not path.exists():
        # create default on first run
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
        return dict(DEFAULT_CONFIG)
    return json.loads(path.read_text(encoding="utf-8"))


def save_dataset_config(cfg: Dict[str, Any], path: Path = DATASET_CONFIG_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def _norm(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return str(v).strip().lower()


def standardize_df(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    text_col = cfg.get("text_col", "text")
    label_col = cfg.get("label_col", "target")
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found. Available: {list(df.columns)}")
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found. Available: {list(df.columns)}")

    pos_vals = {_norm(x) for x in cfg.get("positive_values", []) if _norm(x)}
    neg_vals = {_norm(x) for x in cfg.get("negative_values", []) if _norm(x)}

    if not pos_vals or not neg_vals:
        raise ValueError("Dataset config must define positive_values and negative_values.")

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str)

    raw_labels = df[label_col].map(_norm)
    mapped = []
    unknown = set()
    for v in raw_labels.tolist():
        if v in pos_vals:
            mapped.append("positive")
        elif v in neg_vals:
            mapped.append("negative")
        else:
            mapped.append(None)
            if v:
                unknown.add(v)

    out["target"] = mapped
    # drop rows with unmapped labels or empty texts
    out = out.dropna(subset=["target"])
    out = out[out["text"].astype(str).str.strip().ne("")]

    if unknown:
        sample = sorted(list(unknown))[:10]
        raise ValueError(
            f"Found label values not covered by mapping (showing up to 10): {sample}. "
            "Update config/dataset.json (positive_values / negative_values)."
        )

    # If mapping produced something unexpected, it's a config error.
    uniq = sorted(out["target"].unique().tolist())
    if set(uniq) != {"negative", "positive"}:
        raise ValueError(
            f"After mapping, expected exactly 2 classes {{negative, positive}}, got: {uniq}. "
            "Check dataset.json mapping."
        )

    return out.reset_index(drop=True)


def load_and_standardize_csv(csv_path: Path, cfg_path: Path = DATASET_CONFIG_PATH) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cfg = load_dataset_config(cfg_path)
    df_raw = pd.read_csv(csv_path)
    df_std = standardize_df(df_raw, cfg)
    return df_std, cfg
