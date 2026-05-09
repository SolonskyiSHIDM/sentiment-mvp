from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANING_CONFIG_PATH = PROJECT_ROOT / "config" / "cleaning.json"

_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")

def load_cleaning_config() -> Dict[str, Any]:
    if not CLEANING_CONFIG_PATH.exists():
        return {
            "replace_nbsp": True,
            "strip_html": True,
            "remove_urls": True,
            "lowercase": False,
            "normalize_whitespace": True,
        }
    return json.loads(CLEANING_CONFIG_PATH.read_text(encoding="utf-8"))

def _compile_tail_regex(tokens: list[str]) -> re.Pattern:
    tokens = [t.strip() for t in tokens if t and str(t).strip()]
    if not tokens:
        # never match
        return re.compile(r"\b\B")
    # (?i:...) makes the alternatives case-insensitive
    alts = "|".join(re.escape(t) for t in tokens)
    return re.compile(rf"(\s*(?i:{alts})\s*)+$")

def clean_text(s: str) -> str:
    """Configurable text normalization for binary text classification datasets."""
    cfg = load_cleaning_config()
    s = (s or "")

    if cfg.get("replace_nbsp", True):
        s = s.replace("\xa0", " ")

    if cfg.get("strip_html", True):
        s = _HTML_RE.sub(" ", s)

    if cfg.get("remove_urls", True):
        s = _URL_RE.sub(" ", s)

    tail_tokens = cfg.get("remove_ui_tail_tokens", [])
    if tail_tokens:
        tail_re = _compile_tail_regex(list(tail_tokens))
        s = tail_re.sub("", s)

    if cfg.get("lowercase", False):
        s = s.lower()

    if cfg.get("normalize_whitespace", True):
        s = _WS_RE.sub(" ", s).strip()
    else:
        s = s.strip()

    return s
