from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_CONFIG_PATH = PROJECT_ROOT / "config" / "dataset.json"
LABEL_OVERRIDES_DIR = PROJECT_ROOT / "config" / "label_overrides"

DEFAULT_CONFIG: Dict[str, Any] = {
    "text_col": "text",
    "label_col": "target",
    "positive_values": ["positive", "pos", "1", 1, True, "true", "yes"],
    "negative_values": ["negative", "neg", "0", 0, False, "false", "no"],
}


def load_dataset_config(path: Path = DATASET_CONFIG_PATH) -> Dict[str, Any]:
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
        return dict(DEFAULT_CONFIG)
    return json.loads(path.read_text(encoding="utf-8"))


def save_dataset_config(cfg: Dict[str, Any], path: Path = DATASET_CONFIG_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _md5_file(path: Path) -> str:
    return _md5_bytes(path.read_bytes())


def compute_dataset_base_sig(csv_path: Path, cfg_path: Path = DATASET_CONFIG_PATH) -> str:
    """
    Base signature for a dataset bound to:
      - raw CSV file content
      - dataset mapping config (dataset.json)
    NOTE: does NOT include label overrides (they are versioned separately).
    """
    cfg = load_dataset_config(cfg_path)
    cfg_bytes = json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ds_hash = _md5_file(csv_path)
    cfg_hash = _md5_bytes(cfg_bytes)
    return f"ds_{ds_hash[:12]}__map_{cfg_hash[:12]}"


def label_overrides_path(csv_path: Path, cfg_path: Path = DATASET_CONFIG_PATH) -> Path:
    """
    Overrides file is bound to the dataset base signature.
    """
    base_sig = compute_dataset_base_sig(csv_path, cfg_path)
    LABEL_OVERRIDES_DIR.mkdir(parents=True, exist_ok=True)
    return LABEL_OVERRIDES_DIR / f"{base_sig}.csv"


def _norm(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return str(v).strip().lower()


def standardize_df(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Returns standardized dataframe with columns:
      - source_row_id  (stable id = original row index in the raw CSV)
      - text
      - target         (positive/negative)
    """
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

    source_ids = df.index.astype(int).tolist()
    texts = df[text_col].astype(str).tolist()

    raw_labels = df[label_col].map(_norm).tolist()
    mapped = []
    unknown = set()

    for v in raw_labels:
        if v in pos_vals:
            mapped.append("positive")
        elif v in neg_vals:
            mapped.append("negative")
        else:
            mapped.append(None)
            if v:
                unknown.add(v)

    out = pd.DataFrame(
        {
            "source_row_id": source_ids,
            "text": texts,
            "target": mapped,
        }
    )

    # Strict mode: unknown labels -> error
    if unknown:
        sample = sorted(list(unknown))[:10]
        raise ValueError(
            f"Found label values not covered by mapping (showing up to 10): {sample}. "
            "Update config/dataset.json (positive_values / negative_values)."
        )

    # Drop unmapped or empty
    out = out.dropna(subset=["target"])
    out = out[out["text"].astype(str).str.strip().ne("")]

    uniq = sorted(out["target"].unique().tolist())
    if set(uniq) != {"negative", "positive"}:
        raise ValueError(
            f"After mapping, expected exactly 2 classes {{negative, positive}}, got: {uniq}. "
            "Check dataset.json mapping."
        )

    return out.reset_index(drop=True)


def _apply_label_overrides(df_std: pd.DataFrame, overrides_path: Path) -> pd.DataFrame:
    """
    Apply user overrides: source_row_id -> new_target.
    Overrides file format (minimal required):
      source_row_id,new_target
    (Other columns allowed.)
    """
    if not overrides_path.exists():
        return df_std

    ovr = pd.read_csv(overrides_path)
    if ovr.empty:
        return df_std

    if "source_row_id" not in ovr.columns:
        return df_std

    # accept new_target or corrected_target
    tgt_col = None
    for cand in ["new_target", "corrected_target"]:
        if cand in ovr.columns:
            tgt_col = cand
            break
    if tgt_col is None:
        return df_std

    ovr = ovr[["source_row_id", tgt_col]].dropna()
    ovr["source_row_id"] = ovr["source_row_id"].astype(int)
    ovr[tgt_col] = ovr[tgt_col].astype(str).str.strip().str.lower()

    ovr = ovr[ovr[tgt_col].isin(["positive", "negative"])]

    if ovr.empty:
        return df_std

    # last override wins
    mapping = dict(zip(ovr["source_row_id"].tolist(), ovr[tgt_col].tolist()))

    out = df_std.copy()
    out["target"] = out.apply(
        lambda r: mapping.get(int(r["source_row_id"]), r["target"]),
        axis=1,
    )

    uniq = sorted(out["target"].unique().tolist())
    if set(uniq) != {"negative", "positive"}:
        raise ValueError(
            f"After overrides, expected exactly 2 classes {{negative, positive}}, got: {uniq}. "
            "Check overrides file."
        )
    return out


def load_and_standardize_csv(csv_path: Path, cfg_path: Path = DATASET_CONFIG_PATH) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cfg = load_dataset_config(cfg_path)
    df_raw = pd.read_csv(csv_path)
    df_std = standardize_df(df_raw, cfg)

    # apply label overrides bound to this dataset base signature
    ovr_path = label_overrides_path(csv_path, cfg_path)
    df_std = _apply_label_overrides(df_std, ovr_path)

    return df_std, cfg