import re

_UI_TAIL_RE = re.compile(r'(\s*(?i:розгорнути|згорнути|розгорнутим|згорнутим)\s*)+$')
_WS_RE = re.compile(r'\s+')

def clean_text(s: str) -> str:
    """Normalize text and remove common website artifacts."""
    s = (s or "").replace("\xa0", " ")
    s = _UI_TAIL_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip()
    return s
