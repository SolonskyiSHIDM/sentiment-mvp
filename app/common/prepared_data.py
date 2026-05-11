from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from app.common.dataset_io import (
    DATASET_CONFIG_PATH,
    compute_dataset_base_sig,
    label_overrides_path,
    load_and_standardize_csv,
)
from app.common.text_clean import CLEANING_CONFIG_PATH, load_cleaning_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREPARED_ROOT = PROJECT_ROOT / "data" / "prepared"
PREPARED_ROOT.mkdir(parents=True, exist_ok=True)

# Regexes match the ones used in text_clean.py (duplicated here to support tracing)
_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})\b"
)


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _md5_file(path: Path) -> str:
    return _md5_bytes(path.read_bytes())


def compute_dataset_sig(dataset_csv: Path, dataset_cfg_path: Path = DATASET_CONFIG_PATH) -> str:
    """
    Signature for prepared cache:
      base_sig (csv + mapping) + overrides hash (if exists)
    """
    base_sig = compute_dataset_base_sig(dataset_csv, dataset_cfg_path)
    ovr_path = label_overrides_path(dataset_csv, dataset_cfg_path)
    if ovr_path.exists():
        ovr_hash = _md5_file(ovr_path)
        return f"{base_sig}__ovr_{ovr_hash[:12]}"
    return f"{base_sig}__ovr_none"


def compute_cleaning_sig(clean_cfg_path: Path = CLEANING_CONFIG_PATH) -> str:
    """Signature for cleaning config."""
    cfg = load_cleaning_config(clean_cfg_path)  # auto-create if missing
    cfg_bytes = json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return f"clean_{_md5_bytes(cfg_bytes)[:12]}"


def prepared_dir(dataset_sig: str, cleaning_sig: str) -> Path:
    return PREPARED_ROOT / dataset_sig / cleaning_sig


def prepared_paths(dataset_sig: str, cleaning_sig: str) -> Tuple[Path, Path]:
    d = prepared_dir(dataset_sig, cleaning_sig)
    return d / "prepared.csv", d / "report.json"


def _compile_tail_regex(tokens: List[str]) -> re.Pattern:
    tokens = [str(t).strip() for t in tokens if t is not None and str(t).strip()]
    if not tokens:
        return re.compile(r"\b\B")  # never match
    alts = "|".join(re.escape(t) for t in tokens)
    return re.compile(rf"(\s*(?i:{alts})\s*)+$")


def clean_text_with_trace(s: str, cfg: Dict[str, Any], tail_re: re.Pattern | None) -> Tuple[str, List[str]]:
    rules: List[str] = []
    s = (s or "")

    if cfg.get("replace_nbsp", True):
        s2 = s.replace("\xa0", " ")
        if s2 != s:
            rules.append("replace_nbsp")
            s = s2

    if cfg.get("decode_html_entities", True):
        s2 = s
        for _ in range(2):
            t = html.unescape(s2)
            if t == s2:
                break
            s2 = t
        if s2 != s:
            rules.append("decode_html_entities")
            s = s2


    if cfg.get("strip_html", True):
        s2 = _HTML_RE.sub(" ", s)
        if s2 != s:
            rules.append("strip_html")
            s = s2

    if cfg.get("remove_urls", True):
        s2 = _URL_RE.sub(" ", s)
        if s2 != s:
            rules.append("remove_urls")
            s = s2

    if cfg.get("remove_dates", False):
        s2 = _DATE_RE.sub(" ", s)
        if s2 != s:
            rules.append("remove_dates")
            s = s2

    if tail_re is not None:
        s2 = tail_re.sub("", s)
        if s2 != s:
            rules.append("remove_ui_tail_tokens")
            s = s2

    if cfg.get("lowercase", False):
        s2 = s.lower()
        if s2 != s:
            rules.append("lowercase")
            s = s2

    if cfg.get("normalize_whitespace", True):
        s2 = _WS_RE.sub(" ", s).strip()
        if s2 != s:
            rules.append("normalize_whitespace")
            s = s2
    else:
        s2 = s.strip()
        if s2 != s:
            rules.append("strip")
            s = s2

    return s, rules


@dataclass
class PreparedBuildResult:
    prepared_csv: Path
    report_json: Path
    dataset_sig: str
    cleaning_sig: str
    changed_rows: int
    total_rows: int
    rule_hits: Dict[str, int]


def build_prepared_dataset(
    dataset_csv: Path,
    dataset_cfg_path: Path = DATASET_CONFIG_PATH,
    cleaning_cfg_path: Path = CLEANING_CONFIG_PATH,
) -> PreparedBuildResult:
    """
    Build and cache prepared dataset for current dataset + mapping + cleaning config.
    Outputs:
      data/prepared/<dataset_sig>/<cleaning_sig>/prepared.csv
      data/prepared/<dataset_sig>/<cleaning_sig>/report.json
    """
    dataset_sig = compute_dataset_sig(dataset_csv, dataset_cfg_path)
    cleaning_sig = compute_cleaning_sig(cleaning_cfg_path)
    out_csv, out_report = prepared_paths(dataset_sig, cleaning_sig)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df_std, _ = load_and_standardize_csv(dataset_csv, dataset_cfg_path)
    source_row_id = df_std["source_row_id"].astype(int).tolist()

    clean_cfg = load_cleaning_config(cleaning_cfg_path)
    tail_tokens = clean_cfg.get("remove_ui_tail_tokens", []) or []
    tail_re = _compile_tail_regex(list(tail_tokens)) if tail_tokens else None

    text_raw = df_std["text"].astype(str).tolist()
    target = df_std["target"].astype(str).tolist()

    cleaned: List[str] = []
    changed: List[bool] = []
    applied_rules: List[str] = []
    hits: Dict[str, int] = {}

    for s in text_raw:
        c, rules = clean_text_with_trace(s, clean_cfg, tail_re)
        cleaned.append(c)
        changed.append(c != s)
        if rules:
            for r in rules:
                hits[r] = hits.get(r, 0) + 1
            applied_rules.append("|".join(rules))
        else:
            applied_rules.append("")

    df_out = pd.DataFrame(
        {
            "text_raw": text_raw,
            "text_clean": cleaned,
            "target": target,
            "changed": changed,
            "applied_rules": applied_rules,
            "source_row_id": source_row_id,
        }
    )
    df_out.to_csv(out_csv, index=False, encoding="utf-8")

    # Type-checker friendly: keep rule_hits in a typed variable
    rule_hits: Dict[str, int] = dict(sorted(hits.items(), key=lambda kv: (-kv[1], kv[0])))

    report: Dict[str, Any] = {
        "dataset_sig": dataset_sig,
        "cleaning_sig": cleaning_sig,
        "n_total": int(len(df_out)),
        "n_changed": int(sum(changed)),
        "changed_ratio": float(sum(changed) / len(df_out)) if len(df_out) else 0.0,
        "rule_hits": rule_hits,
        "paths": {"prepared_csv": str(out_csv), "report_json": str(out_report)},
    }
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return PreparedBuildResult(
        prepared_csv=out_csv,
        report_json=out_report,
        dataset_sig=dataset_sig,
        cleaning_sig=cleaning_sig,
        changed_rows=int(sum(changed)),
        total_rows=int(len(df_out)),
        rule_hits=rule_hits,
    )


def get_current_prepared_paths(
    dataset_csv: Path,
    dataset_cfg_path: Path = DATASET_CONFIG_PATH,
    cleaning_cfg_path: Path = CLEANING_CONFIG_PATH,
) -> Tuple[Path, Path]:
    dataset_sig = compute_dataset_sig(dataset_csv, dataset_cfg_path)
    cleaning_sig = compute_cleaning_sig(cleaning_cfg_path)
    return prepared_paths(dataset_sig, cleaning_sig)


def load_prepared_dataset(prepared_csv: Path) -> pd.DataFrame:
    return pd.read_csv(prepared_csv)


def prepared_exists(
    dataset_csv: Path,
    dataset_cfg_path: Path = DATASET_CONFIG_PATH,
    cleaning_cfg_path: Path = CLEANING_CONFIG_PATH,
) -> bool:
    p_csv, p_rep = get_current_prepared_paths(dataset_csv, dataset_cfg_path, cleaning_cfg_path)
    return p_csv.exists() and p_rep.exists()
