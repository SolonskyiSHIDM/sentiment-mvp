from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANING_CONFIG_PATH = PROJECT_ROOT / "config" / "cleaning.json"

_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_DATE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"      # 12.04.16 / 18-06-2018
    r"|"
    r"\d{4}[./-]\d{1,2}[./-]\d{1,2}"        # 2018-06-18
    r")\b"
)

DEFAULT_CLEANING_CONFIG: Dict[str, Any] = {
    "replace_nbsp": True,
    "strip_html": True,
    "remove_urls": True,
    "remove_ui_tail_tokens": ["розгорнути", "згорнути", "розгорнутим", "згорнутим"],
    "lowercase": False,
    "normalize_whitespace": True,
    "decode_html_entities": True,
    "remove_dates": False,
}


def load_cleaning_config(path: Path = CLEANING_CONFIG_PATH) -> Dict[str, Any]:
    """
    Load config/cleaning.json. If it doesn't exist, create it with defaults.

    This keeps behavior consistent with dataset.json (first-run auto-create).
    """
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(DEFAULT_CLEANING_CONFIG, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return dict(DEFAULT_CLEANING_CONFIG)
    return json.loads(path.read_text(encoding="utf-8"))


def save_cleaning_config(cfg: Dict[str, Any], path: Path = CLEANING_CONFIG_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def _compile_tail_regex(tokens: list[str]) -> re.Pattern:
    tokens = [str(t).strip() for t in tokens if t is not None and str(t).strip()]
    if not tokens:
        # never match
        return re.compile(r"\b\B")
    # (?i:...) makes the alternatives case-insensitive
    alts = "|".join(re.escape(t) for t in tokens)
    return re.compile(rf"(\s*(?i:{alts})\s*)+$")


def _cfg_mtime(path: Path = CLEANING_CONFIG_PATH) -> float:
    # mtime is used as a cache key; when config changes, cache invalidates
    return path.stat().st_mtime if path.exists() else -1.0


@lru_cache(maxsize=32)
def _load_cfg_cached(mtime: float) -> Dict[str, Any]:
    # load_cleaning_config will auto-create file on first run
    return load_cleaning_config()


@lru_cache(maxsize=128)
def _tail_re_cached(tokens_key: tuple[str, ...]) -> re.Pattern:
    return _compile_tail_regex(list(tokens_key))


def clean_text(s: str) -> str:
    """Configurable text normalization for binary text classification datasets."""
    cfg = _load_cfg_cached(_cfg_mtime())
    s = (s or "")

    if cfg.get("replace_nbsp", True):
        s = s.replace("\xa0", " ")

    if cfg.get("strip_html", True):
        s = _HTML_RE.sub(" ", s)

    if cfg.get("remove_urls", True):
        s = _URL_RE.sub(" ", s)

    tail_tokens = cfg.get("remove_ui_tail_tokens", [])
    if tail_tokens:
        key = tuple(
            str(t).strip() for t in tail_tokens if t is not None and str(t).strip()
        )
        if key:
            tail_re = _tail_re_cached(key)
            s = tail_re.sub("", s)

    if cfg.get("lowercase", False):
        s = s.lower()

    if cfg.get("normalize_whitespace", True):
        s = _WS_RE.sub(" ", s).strip()
    else:
        s = s.strip()

    # decode HTML entities (&quot;, &amp;quot; etc.)
    if cfg.get("decode_html_entities", True):
        # иногда встречается двойное кодирование: &amp;quot;
        for _ in range(2):
            s2 = html.unescape(s)
            if s2 == s:
                break
            s = s2

    # remove dates (optional)
    if cfg.get("remove_dates", False):
        s2 = _DATE_RE.sub(" ", s)
        if s2 != s:
            s = s2

    return s
