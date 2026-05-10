import json
import re
from pathlib import Path
import hashlib
import difflib
import html

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_recall_curve, auc, ConfusionMatrixDisplay

from app.ml.predict import load_model, predict_one
from app.common.text_clean import clean_text, load_cleaning_config, save_cleaning_config, CLEANING_CONFIG_PATH
from app.common.dataset_io import (
    load_dataset_config,
    save_dataset_config,
    load_and_standardize_csv,
    label_overrides_path,
)
from app.ml.workflows import run_train_all, run_cv_models, set_active_best_by_cv
from app.ml.label_qa import build_oof_label_queue
from app.common.prepared_data import (
    build_prepared_dataset,
    prepared_exists,
    get_current_prepared_paths,
    load_prepared_dataset,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "review-data.csv"
METRICS_PATH = ROOT / "models" / "metrics.json"
ERRORS_PATH = ROOT / "models" / "errors.csv"
CV_PATH = ROOT / "models" / "cv_metrics.json"
CV_REGISTRY_PATH = ROOT / "models" / "cv_registry.json"
REGISTRY_PATH = ROOT / "models" / "registry.json"
ACTIVE_MODEL_PATH = ROOT / "models" / "active_model.txt"
DATASET_CONFIG_PATH = ROOT / "config" / "dataset.json"

st.set_page_config(page_title="Sentiment System", layout="wide")

# --- light UI polish (Streamlit-only, no external frontend) ---
st.markdown(
    """
<style>
.block-container {max-width: 1100px; padding-top: 1.4rem; padding-bottom: 2rem;}
h1 {margin-bottom: 0.2rem;}
.small {font-size: 0.9rem; color: rgba(49,51,63,0.75);}
.card {
  padding: 1rem 1.2rem;
  border: 1px solid rgba(49,51,63,0.15);
  border-radius: 12px;
  background: rgba(255,255,255,0.02);
  margin-bottom: 1rem;
}
hr {margin: 0.8rem 0 1.0rem 0; border: none; border-top: 1px solid rgba(49,51,63,0.12);}
</style>
""",
    unsafe_allow_html=True,
)

st.title("Sentiment Analysis Information System (MVP)")
st.caption("FastAPI + Streamlit + SQLite + scikit-learn | Dataset: Ukrainian user reviews")

# ---------- helpers ----------
@st.cache_data(show_spinner=False)
def load_dataset_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _cfg_mtime() -> float:
    try:
        return DATASET_CONFIG_PATH.stat().st_mtime
    except FileNotFoundError:
        return 0.0

def _ovr_mtime() -> float:
    p = label_overrides_path(DATA_PATH, DATASET_CONFIG_PATH)
    return p.stat().st_mtime if p.exists() else -1.0


@st.cache_data(show_spinner=False)
def load_dataset_std(path: Path, cfg_mtime: float, ovr_mtime: float) -> pd.DataFrame:
    df_std, _cfg = load_and_standardize_csv(path, DATASET_CONFIG_PATH)
    return df_std

@st.cache_data(show_spinner=False)
def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_data(show_spinner=False)
def load_errors(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data(show_spinner=False)
def load_registry(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

def get_active_model_name(registry: dict | None = None) -> str:
    if ACTIVE_MODEL_PATH.exists():
        return ACTIVE_MODEL_PATH.read_text(encoding="utf-8").strip()
    if registry and registry.get("best_model"):
        return registry["best_model"]
    return "char_svm"

@st.cache_data(show_spinner=False)
def load_cv_registry(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_resource(show_spinner=False)
def load_joblib_model(path: Path):
    return joblib.load(path)

def model_files_from_registry(registry: dict, model_name: str) -> tuple[Path, Path]:
    """Return (metrics_path, errors_path) for a model."""
    for m in registry.get("models", []):
        if m.get("name") == model_name:
            return (ROOT / "models" / m["metrics_file"],
                    ROOT / "models" / m["errors_file"])
    # fallback (если вдруг registry не содержит)
    return (ROOT / "models" / f"metrics_{model_name}.json",
            ROOT / "models" / f"errors_{model_name}.csv")

@st.cache_data(show_spinner=False)
def get_holdout_split(seed: int, test_size: float):
    # делаем тот же тип разбиения, что в train_all_from_csv (stratify + seed)
    df = load_dataset_std(DATA_PATH, _cfg_mtime(), _ovr_mtime())
    X = df["text"].astype(str).map(clean_text).tolist()
    y = df["target"].astype(str).tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return X_test, y_test

def score_positive(model, X):
    # ROC/PR требует score для positive (чем больше, тем “более positive”)
    clf = model.named_steps.get("clf", None)

    if clf is not None and hasattr(clf, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        pos_idx = classes.index("positive") if "positive" in classes else 1
        return proba[:, pos_idx]

    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        # decision_function может вернуть shape (n,) или (n,2)
        if len(getattr(s, "shape", [])) == 2 and s.shape[1] == 2:
            # берем колонку positive, если можем
            classes = list(model.classes_)
            pos_idx = classes.index("positive") if "positive" in classes else 1
            return s[:, pos_idx]
        return s

    # fallback (редко понадобится)
    pred = model.predict(X)
    return np.array([1.0 if p == "positive" else 0.0 for p in pred])

def top_linear_features(model, top_k: int = 20):
    # работает для LinearSVC и LogisticRegression
    vect = model.named_steps.get("tfidf", None)
    clf = model.named_steps.get("clf", None)
    if vect is None or clf is None or not hasattr(clf, "coef_"):
        return None, None

    feature_names = vect.get_feature_names_out()
    w = clf.coef_
    # бинарная классификация => (1, n_features)
    if w.ndim == 2 and w.shape[0] == 1:
        w = w[0]
    else:
        # если вдруг multi-class (не должно быть здесь)
        w = w[0]

    top_pos_idx = np.argsort(w)[-top_k:][::-1]
    top_neg_idx = np.argsort(w)[:top_k]

    top_pos = [(feature_names[i], float(w[i])) for i in top_pos_idx]
    top_neg = [(feature_names[i], float(w[i])) for i in top_neg_idx]
    return top_pos, top_neg

def word_count_bins(series: pd.Series) -> pd.Series:
    # bins for nicer histogram-like view
    bins = [0, 50, 100, 150, 200, 300, 10_000]
    labels = ["0–50", "51–100", "101–150", "151–200", "201–300", "301+"]
    b = pd.cut(series, bins=bins, labels=labels, include_lowest=True, right=True)
    return b.value_counts().reindex(labels, fill_value=0)

def show_confusion_matrix(cm: np.ndarray, labels: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=120)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

def make_confusion_matrix_fig(cm: np.ndarray, labels: list[str], small: bool = True):
    # small=True — для side-by-side
    figsize = (3.2, 2.9) if small else (4.6, 4.0)
    dpi = 140 if small else 120

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False, values_format="d")

    # уберём лишний заголовок и сделаем подписи компактнее
    ax.set_title("")
    ax.tick_params(axis="x", labelrotation=0)
    ax.tick_params(axis="both", labelsize=9)

    fig.tight_layout()
    return fig

def _guess_idx(values, keywords):
    for kw in keywords:
        for i, v in enumerate(values):
            if kw in str(v).strip().lower():
                return i
    return None


def _frag(s: str, n: int = 180) -> str:
    s = str(s)
    return s[:n] + ("…" if len(s) > n else "")

_WS_SPLIT = re.compile(r"(\s+)")  # сохраняем пробелы как токены

_WS_VIS = {
    " ": "␠",      # обычный пробел
    "\t": "⇥",     # tab
    "\n": "↵\n",   # перенос строки (сохраняем перенос)
    "\xa0": "⍽",   # NBSP
}

def _visible_ws(s: str) -> str:
    out = []
    for ch in s:
        out.append(_WS_VIS.get(ch, ch))
    return "".join(out)

def _is_whitespace_token(s: str) -> bool:
    return bool(s) and all(ch.isspace() for ch in s)

def _dual_highlight_html(raw: str, clean: str, mode: str = "token_ws") -> tuple[str, str]:
    """
    Returns (raw_html, clean_html).

    Colors:
      - red   : tokens that exist only in RAW (deleted or replaced-out)
      - green : tokens that exist only in CLEAN (inserted or replaced-in)
    """
    raw = str(raw or "")
    clean = str(clean or "")

    if mode == "token_ws":
        a = [t for t in _WS_SPLIT.split(raw) if t != ""]
        b = [t for t in _WS_SPLIT.split(clean) if t != ""]
        joiner = ""
    else:  # "word"
        a = raw.split()
        b = clean.split()
        joiner = " "

    sm = difflib.SequenceMatcher(a=a, b=b)

    def wrap_bg(text: str, color: str) -> str:
        # делаем пробелы видимыми ТОЛЬКО внутри подсветки
        t = _visible_ws(text) if _is_whitespace_token(text) or ("\xa0" in text) else text
        return (
            "<span style='background:{c}; padding:1px 2px; border-radius:3px;'>"
            "{t}</span>"
        ).format(c=color, t=html.escape(t))

    raw_out: list[str] = []
    clean_out: list[str] = []

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            raw_out.extend(html.escape(x) for x in a[i1:i2])
            clean_out.extend(html.escape(x) for x in b[j1:j2])

        elif op == "delete":
            raw_out.extend(wrap_bg(x, "#ffcccc") for x in a[i1:i2])

        elif op == "insert":
            clean_out.extend(wrap_bg(x, "#ccffcc") for x in b[j1:j2])

        elif op == "replace":
            # ключевая разница: replace показываем как red в RAW и green в CLEAN
            raw_out.extend(wrap_bg(x, "#ffcccc") for x in a[i1:i2])
            clean_out.extend(wrap_bg(x, "#ccffcc") for x in b[j1:j2])

    raw_html = joiner.join(raw_out)
    clean_html = joiner.join(clean_out)

    raw_html = "<div style='white-space:pre-wrap; line-height:1.6; font-size:14px'>{}</div>".format(raw_html)
    clean_html = "<div style='white-space:pre-wrap; line-height:1.6; font-size:14px'>{}</div>".format(clean_html)
    return raw_html, clean_html


def _scroll_box(html_body: str, height_px: int = 240) -> str:
    return (
        "<div style='border:1px solid #eee; border-radius:6px; padding:10px; "
        "max-height:{h}px; overflow:auto; background:#fff;'>"
        "{body}</div>"
    ).format(h=height_px, body=html_body)


# ---------- tabs ----------
tab1, tab2, tab3, tab4 = st.tabs(["Predict", "Dataset audit", "Model quality", "Model comparison"])

# ===================== Predict =====================
with tab1:
    st.subheader("Predict sentiment")

    left, right = st.columns([1.3, 1])

    # state for text box
    if "predict_text" not in st.session_state:
        st.session_state["predict_text"] = ""

    active_model = None
    active_metrics_path = None
    active_errors_path = None

    if REGISTRY_PATH.exists():
        reg = load_registry(REGISTRY_PATH)
        active_model = get_active_model_name(reg)
        active_metrics_path, active_errors_path = model_files_from_registry(reg, active_model)

    with left:
        with st.container(border=True):
            st.session_state["predict_text"] = st.text_area(
                "Review text",
                value=st.session_state["predict_text"],
                height=220,
                placeholder="Paste a review here…",
            )

            c1, c2, c3 = st.columns([1, 1, 1])
            analyze = c1.button("Analyze", use_container_width=True)
            use_sample = c2.button("Random sample", use_container_width=True)
            use_error = c3.button("Random error", use_container_width=True)

            if use_sample:
                if DATA_PATH.exists():
                    df = load_dataset_std(DATA_PATH, _cfg_mtime(), _ovr_mtime())
                    st.session_state["predict_text"] = str(df.sample(1)["text"].iloc[0])
                    st.rerun()
                else:
                    st.warning("Dataset not found at data/review-data.csv")

            if use_error:
                if active_errors_path and active_errors_path.exists():
                    err = pd.read_csv(active_errors_path)
                    st.session_state["predict_text"] = str(err.sample(1)["text_raw"].iloc[0])
                    st.rerun()
                else:
                    st.warning("errors.csv not found yet. Re-run training to generate it.")

            with st.expander("Show cleaned text"):
                st.write(clean_text(st.session_state["predict_text"]))

    with right:
        with st.container(border=True):
            st.markdown("### Result")

            # show quick model info if exists
            if active_metrics_path and active_metrics_path.exists():
                m = load_metrics(active_metrics_path)
                m1, m2 = st.columns(2)
                m1.metric("Accuracy", f"{m.get('accuracy', 0):.4f}")
                m2.metric("Macro F1", f"{m.get('f1_macro', 0):.4f}")
                st.caption(f"Active model: {active_model}")

            if analyze:
                try:
                    model = load_model()
                    out = predict_one(model, st.session_state["predict_text"])

                    st.metric("Predicted label", out["label"])
                    st.metric("Confidence", f"{out['confidence']:.3f}")
                    st.metric("Score", f"{out['score']:.3f}")
                    st.progress(min(max(float(out["confidence"]), 0.0), 1.0))

                    with st.expander("Raw JSON"):
                        st.json(out)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# ===================== Dataset audit =====================
with tab2:
    st.subheader("Dataset audit")

    # --- Upload dataset (robust, no infinite rerun) ---
    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"], key="dataset_uploader")
    if uploaded is not None:
        data = uploaded.getvalue()
        sig = f"{uploaded.name}:{len(data)}:{hashlib.md5(data).hexdigest()}"
        prev_sig = st.session_state.get("dataset_upload_sig")

        # Write if it's a new file OR the target file doesn't exist yet.
        if (prev_sig != sig) or (not DATA_PATH.exists()):
            DATA_PATH.parent.mkdir(exist_ok=True)
            DATA_PATH.write_bytes(data)
            st.session_state["dataset_upload_sig"] = sig
            st.cache_data.clear()
            st.success(f"Saved dataset to: {DATA_PATH}")

    st.caption(
        f"Dataset path: {DATA_PATH} | exists={DATA_PATH.exists()} | "
        f"size={(DATA_PATH.stat().st_size if DATA_PATH.exists() else '—')} bytes"
    )
    st.code(str(DATA_PATH.resolve()))

    if not DATA_PATH.exists():
        st.info("Upload dataset to enable mapping, cleaning, training and audit.")
        st.stop()

    # ------------------ helpers for label defaults ------------------
    def _norm_label(v) -> str:
        return str(v).strip().lower()

    def _guess_idx(values, keywords):
        values_norm = [_norm_label(v) for v in values]
        for kw in keywords:
            kw = kw.lower()
            for i, v in enumerate(values_norm):
                if kw == v or kw in v:
                    return i
        return None

    def _pick_from_cfg(values, cfg_list):
        values_norm = [_norm_label(v) for v in values]
        for cand in (cfg_list or []):
            c = _norm_label(cand)
            if c in values_norm:
                return values_norm.index(c)
        return None

    # =========================================================
    # 2) Mapping (dataset settings)
    # =========================================================
    with st.expander("Dataset settings (mapping)", expanded=False):
        df_raw = load_dataset_raw(DATA_PATH)

        try:
            cfg = load_dataset_config(DATASET_CONFIG_PATH)
        except Exception:
            cfg = {}

        cols = list(df_raw.columns)
        if not cols:
            st.error("Dataset has no columns.")
            st.stop()

        def _safe_index(value, options):
            return options.index(value) if value in options else 0

        text_col = st.selectbox("Text column", cols, index=_safe_index(cfg.get("text_col"), cols))
        label_col = st.selectbox("Label column", cols, index=_safe_index(cfg.get("label_col"), cols))

        uniq = (
            df_raw[label_col]
            .dropna()
            .astype(str)
            .value_counts()
            .head(30)
            .index
            .tolist()
        )

        if len(uniq) < 2:
            st.warning("Need at least 2 unique label values to map.")
        else:
            # Prefer values from existing config, if they match current uniq list
            pos_idx = _pick_from_cfg(uniq, cfg.get("positive_values"))
            neg_idx = _pick_from_cfg(uniq, cfg.get("negative_values"))

            # Otherwise try keyword guessing
            if pos_idx is None:
                pos_idx = _guess_idx(uniq, ["positive", "pos", "1", "true", "yes"])
            if neg_idx is None:
                neg_idx = _guess_idx(uniq, ["negative", "neg", "0", "false", "no"])

            # Fallback: pick first two distinct values
            if pos_idx is None:
                pos_idx = 0
            if neg_idx is None:
                neg_idx = 1 if len(uniq) > 1 else 0
            if pos_idx == neg_idx and len(uniq) > 1:
                neg_idx = 1 if pos_idx == 0 else 0

            st.caption("Mapping will be applied only after you click “Save mapping”.")

            pos_val = st.selectbox("Value treated as POSITIVE", uniq, index=pos_idx)
            neg_val = st.selectbox("Value treated as NEGATIVE", uniq, index=neg_idx)

            if pos_val == neg_val:
                st.error("Positive and negative values must be different.")
            else:
                if st.button("Save mapping"):
                    new_cfg = {
                        "text_col": text_col,
                        "label_col": label_col,
                        "positive_values": [pos_val],
                        "negative_values": [neg_val],
                    }
                    save_dataset_config(new_cfg, DATASET_CONFIG_PATH)
                    st.success("Saved config/dataset.json. Training and standardized audit are now available.")
                    st.cache_data.clear()
                    st.rerun()

    # =========================================================
    # 2b) Cleaning settings (creates config/cleaning.json on first open)
    # =========================================================
    with st.expander("Cleaning settings", expanded=False):
        cfgc = load_cleaning_config()

        c1, c2, c3 = st.columns(3)
        replace_nbsp = c1.checkbox("Replace NBSP", value=bool(cfgc.get("replace_nbsp", True)))
        strip_html = c2.checkbox("Strip HTML", value=bool(cfgc.get("strip_html", True)))
        remove_urls = c3.checkbox("Remove URLs", value=bool(cfgc.get("remove_urls", True)))

        c4, c5, c6 = st.columns(3)
        lowercase = c4.checkbox("Lowercase", value=bool(cfgc.get("lowercase", False)))
        normalize_ws = c5.checkbox("Normalize whitespace", value=bool(cfgc.get("normalize_whitespace", True)))

        decode_entities = c6.checkbox("Decode HTML entities (&quot;)",
                                      value=bool(cfgc.get("decode_html_entities", True)))
        c7, c8, c9 = st.columns(3)
        remove_dates = c7.checkbox("Remove dates (dd.mm.yyyy etc.)", value=bool(cfgc.get("remove_dates", False)))

        tokens_default = "\n".join(cfgc.get("remove_ui_tail_tokens", []) or [])
        tokens_text = st.text_area(
            "UI tail tokens (one per line)",
            value=tokens_default,
            height=120,
            help="Напр.: розгорнути, згорнути … (буде видалено з кінця тексту)",
        )
        tokens = [t.strip() for t in tokens_text.splitlines() if t.strip()]

        if st.button("Save cleaning config"):
            new_cfgc = {
                "replace_nbsp": replace_nbsp,
                "strip_html": strip_html,
                "remove_urls": remove_urls,
                "lowercase": lowercase,
                "normalize_whitespace": normalize_ws,
                "remove_ui_tail_tokens": tokens,
                "decode_html_entities": decode_entities,
                "remove_dates": remove_dates,
            }
            save_cleaning_config(new_cfgc)
            st.success("Saved config/cleaning.json. Re-run training to apply.")
            st.cache_data.clear()
            st.rerun()

    # =========================================================
    # 3) Training / Experiments (only if mapping is saved)
    # =========================================================
    with st.expander("Training / Experiments", expanded=False):
        if not DATASET_CONFIG_PATH.exists():
            st.warning("Save dataset mapping first (dataset.json), then training will be available.")
        else:
            c1, c2, c3 = st.columns(3)

            if c1.button("Train models"):
                try:
                    with st.spinner("Training models..."):
                        run_train_all(DATA_PATH, dataset_config_path=DATASET_CONFIG_PATH, test_size=0.2, seed=42)
                    st.success("Training complete. registry.json updated.")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}")

            if c2.button("Run CV (all models)"):
                try:
                    with st.spinner("Running cross-validation..."):
                        run_cv_models(DATA_PATH, dataset_config_path=DATASET_CONFIG_PATH, n_splits=5, seed=42)
                    st.success("CV complete. cv_registry.json updated.")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"CV failed: {e}")

            if c3.button("Set active = best by CV"):
                try:
                    best = set_active_best_by_cv()
                    st.success(f"Active model set to: {best}. Restart API (uvicorn) to apply.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to set active model: {e}")

    # =========================================================
    # 4) Dataset audit (standardized)
    # =========================================================
    if not DATASET_CONFIG_PATH.exists():
        st.info("Save dataset mapping to run standardized audit.")
        st.stop()

    df = load_dataset_std(DATA_PATH, _cfg_mtime(), _ovr_mtime())
    if not {"text", "target"}.issubset(df.columns):
        st.warning("Standardized dataset must contain columns: text, target")
        st.stop()

    neg_count = int((df["target"] == "negative").sum())
    pos_count = int((df["target"] == "positive").sum())
    dups = int(df["text"].duplicated().sum())
    lens = df["text"].astype(str).map(lambda s: len(s.split()))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", len(df))
    m2.metric("Negative", neg_count)
    m3.metric("Positive", pos_count)
    m4.metric("Duplicates", dups)

    st.markdown("<hr/>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Label distribution")
        st.bar_chart(df["target"].value_counts())

    with col2:
        st.markdown("#### Text length (words)")
        binned = word_count_bins(lens)
        st.bar_chart(binned)

    st.markdown("#### Word count summary")
    st.write(
        {
            "median": int(lens.median()),
            "p25": int(lens.quantile(0.25)),
            "p75": int(lens.quantile(0.75)),
            "p95": int(lens.quantile(0.95)),
        }
    )

    with st.expander("Prepared dataset (apply cleaning once)", expanded=False):
        if not DATASET_CONFIG_PATH.exists():
            st.warning("Save dataset mapping first.")
        else:
            exists = prepared_exists(DATA_PATH, DATASET_CONFIG_PATH, CLEANING_CONFIG_PATH)
            p_csv, p_rep = get_current_prepared_paths(DATA_PATH, DATASET_CONFIG_PATH, CLEANING_CONFIG_PATH)

            st.caption(f"Prepared exists: {exists}")
            st.code(str(p_csv))

            if st.button("Apply cleaning (build prepared dataset)"):
                with st.spinner("Applying cleaning to dataset..."):
                    res = build_prepared_dataset(DATA_PATH, DATASET_CONFIG_PATH, CLEANING_CONFIG_PATH)
                st.success(f"Prepared: {res.changed_rows}/{res.total_rows} rows changed.")
                st.cache_data.clear()
                st.rerun()

            if p_csv.exists() and p_rep.exists():
                rep = json.loads(p_rep.read_text(encoding="utf-8"))
                st.markdown("#### Rule hits")
                st.dataframe(
                    pd.DataFrame(
                        [{"rule": k, "count": v} for k, v in rep.get("rule_hits", {}).items()]
                    ),
                    height=220,
                )

                # df_p = load_prepared_dataset(p_csv)
                df_p = load_prepared_dataset(p_csv).reset_index(drop=False).rename(columns={"index": "row_id"})

                # -------- Rule hits (с % от датасета) --------
                rule_hits = rep.get("rule_hits", {}) or {}
                rh_df = pd.DataFrame([{"rule": k, "count": int(v)} for k, v in rule_hits.items()])
                if not rh_df.empty:
                    rh_df["pct"] = (rh_df["count"] / len(df_p) * 100.0).round(2)
                    st.markdown("#### Rule hits")
                    st.dataframe(rh_df, height=220, use_container_width=True)
                else:
                    st.markdown("#### Rule hits")
                    st.info("No rule hits recorded.")

                # -------- Filters / mode --------
                all_rules = rh_df["rule"].tolist() if not rh_df.empty else []

                mode = st.selectbox(
                    "Rows to show",
                    ["Only affected (changed=True)", "All rows"],
                    index=0,
                    key="prep_mode",
                )

                rule_filter = st.multiselect(
                    "Filter by rule (optional)",
                    options=all_rules,
                    default=[],
                    help="Show rows where at least one selected rule fired",
                    key="prep_rule_filter",
                )

                df_show = df_p
                if mode.startswith("Only affected"):
                    df_show = df_show[df_show["changed"]]

                if rule_filter:
                    def _has_any_rule(s: str) -> bool:
                        if not isinstance(s, str) or not s:
                            return False
                        parts = s.split("|")
                        return any(r in parts for r in rule_filter)


                    df_show = df_show[df_show["applied_rules"].apply(_has_any_rule)]

                st.caption(f"Showing {len(df_show)} of {len(df_p)} rows")

                # -------- Compact table (raw only) --------
                view = df_show.copy()
                view["raw_frag"] = view["text_raw"].map(_frag)  # helper is defined выше

                st.markdown("#### Affected samples")
                st.dataframe(
                    view[["row_id", "target", "applied_rules", "raw_frag"]].head(300),
                    height=520,
                    use_container_width=True,
                )

                # -------- Inspector --------
                st.markdown("#### Inspect row (full text)")
                if len(df_show) == 0:
                    st.info("No rows match the current filters.")
                else:
                    row_ids = df_show["row_id"].head(300).tolist()
                    selected_id = st.selectbox("Row id", options=row_ids, index=0, key="prep_row_id")

                    row = df_p.loc[df_p["row_id"] == selected_id].iloc[0]
                    rules = [r for r in str(row["applied_rules"]).split("|") if r]

                    st.write("Applied rules:", rules if rules else "—")

                    raw_txt = str(row["text_raw"])
                    clean_txt = str(row["text_clean"])

                    st.text_area("Raw", value=raw_txt, height=180, key="prep_raw")
                    st.text_area("Clean", value=clean_txt, height=180, key="prep_clean")

                    show_hl = st.checkbox("Highlight changes in Raw/Clean", value=True)

                    limit = st.number_input(
                        "Highlight limit (chars, 0 = full)",
                        min_value=0, max_value=20000,
                        value=8000, step=500
                    )

                    mode = st.selectbox("Highlight mode", ["token_ws", "word"], index=0)
                    st.caption("token_ws shows whitespace/NBSP changes; word mode hides whitespace differences.")

                    if show_hl:
                        r0 = raw_txt if limit == 0 else raw_txt[:limit]
                        c0 = clean_txt if limit == 0 else clean_txt[:limit]

                        raw_html, clean_html = _dual_highlight_html(r0, c0, mode=mode)

                        colA, colB = st.columns(2)
                        with colA:
                            st.markdown("**Raw (highlighted)**")
                            st.markdown(_scroll_box(raw_html, 260), unsafe_allow_html=True)
                        with colB:
                            st.markdown("**Clean (highlighted)**")
                            st.markdown(_scroll_box(clean_html, 260), unsafe_allow_html=True)

                        if limit != 0 and (len(raw_txt) > limit or len(clean_txt) > limit):
                            st.caption(
                                "Text was truncated for highlighting. Set limit=0 to render full (may be slower).")

# ===================== Model quality =====================
with tab3:
    st.subheader("Model quality")

    if not REGISTRY_PATH.exists():
        st.info("No registry.json yet. Run: python scripts/ingest_and_train.py")
    else:
        registry = load_registry(REGISTRY_PATH)
        models = registry.get("models", [])
        if not models:
            st.warning("registry.json exists but models list is empty.")
        else:
            # выбор модели (по умолчанию — активная)
            active = get_active_model_name(registry)
            names = [m["name"] for m in models]
            if active not in names:
                active = names[0]

            colA, colB = st.columns([2, 1])
            with colA:
                selected = st.selectbox(
                    "Select model",
                    names,
                    index=names.index(active),
                    format_func=lambda n: next(m["description"] for m in models if m["name"] == n),
                )
            with colB:
                if st.button("Set active", use_container_width=True):
                    ACTIVE_MODEL_PATH.write_text(selected, encoding="utf-8")
                    st.success(f"Active model set to: {selected}. Restart API (uvicorn) to apply.")

            metrics_path, errors_path = model_files_from_registry(registry, selected)

            if not metrics_path.exists():
                st.warning(f"Metrics file not found: {metrics_path.name}. Re-run training.")
            else:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

                k1, k2, k3 = st.columns(3)
                k1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
                k2.metric("Macro F1", f"{metrics.get('f1_macro', 0):.4f}")
                k3.metric("Dataset size", str(metrics.get("n_total", "—")))

                st.markdown("<hr/>", unsafe_allow_html=True)

                cm = np.array(metrics.get("confusion_matrix", [[0, 0], [0, 0]]))
                labels = metrics.get("confusion_matrix_labels", ["negative", "positive"])
                rep = metrics.get("report", {})

                left, right = st.columns([1, 1])
                with left:
                    st.markdown("#### Confusion matrix")
                    show_confusion_matrix(cm, labels)

                with right:
                    st.markdown("#### Classification report")
                    if rep:
                        rep_df = pd.DataFrame(rep).T
                        cols = [c for c in ["precision", "recall", "f1-score", "support"] if c in rep_df.columns]
                        st.dataframe(rep_df[cols], use_container_width=True, height=280)
                    else:
                        st.info("No report found in metrics json")

                # Errors
                st.markdown("<hr/>", unsafe_allow_html=True)
                st.markdown("#### Top confident errors")

                holdout_errors_path = errors_path  # what registry points to

                queue_kind = st.selectbox(
                    "Error queue",
                    ["Holdout errors (test split)", "OOF label-QA (cross-val)"],
                    index=0,
                    key=f"queue_kind_{selected}",
                )

                if queue_kind.startswith("OOF"):
                    oof_path = ROOT / "models" / f"oof_errors_{selected}.csv"
                    cA, cB = st.columns([1, 2])

                    with cA:
                        if st.button("Build OOF queue", use_container_width=True, key=f"build_oof_{selected}"):
                            with st.spinner("Building OOF queue..."):
                                # requires app/ml/label_qa.py + import build_oof_label_queue
                                build_oof_label_queue(DATA_PATH, model_name=selected, n_splits=5, seed=42)
                            st.success("OOF queue built.")
                            st.cache_data.clear()
                            st.rerun()

                    with cB:
                        st.caption(f"OOF path: {oof_path} | exists={oof_path.exists()}")

                    errors_path = oof_path  # переключаем источник ошибок
                else:
                    errors_path = holdout_errors_path

                if errors_path.exists():
                    err = pd.read_csv(errors_path)
                    f1, f2, f3 = st.columns([1.2, 1, 1])
                    with f1:
                        show_only = st.selectbox("Filter", ["All errors", "pos→neg", "neg→pos"], key=f"flt_{selected}")
                    with f2:
                        min_abs = st.slider("Min |score|", 0.0, float(err["abs_score"].max()), 0.0, key=f"minabs_{selected}")
                    with f3:
                        nrows = st.slider("Rows", 10, 200, 50, key=f"nrows_{selected}")

                    view = err.copy()
                    if show_only == "pos→neg":
                        view = view[(view["target"] == "positive") & (view["pred"] == "negative")]
                    elif show_only == "neg→pos":
                        view = view[(view["target"] == "negative") & (view["pred"] == "positive")]

                    view = view[view["abs_score"] >= min_abs].sort_values("abs_score", ascending=False)
                    q = view.head(nrows).reset_index(drop=True).copy()
                    q["queue_pos"] = q.index + 1
                    q["text_frag"] = q["text_raw"].astype(str).map(_frag)

                    # таблица, которую видит пользователь
                    st.dataframe(
                        q[["queue_pos", "source_row_id", "target", "pred", "abs_score", "text_frag"]],
                        height=360,
                        use_container_width=True,
                    )

                    with st.expander("Label review / remap (dataset overrides)", expanded=False):
                        # need source_row_id column (requires retrain via prepared pipeline)
                        if "source_row_id" not in view.columns:
                            st.warning("errors file has no source_row_id. Re-train using prepared pipeline first.")
                        else:
                            st.caption("Uses the SAME filtered queue as the table above (Filter / Min |score| / Rows).")

                            # overrides path bound to dataset base sig (csv + mapping)
                            ovr_path = label_overrides_path(DATA_PATH, DATASET_CONFIG_PATH)
                            st.caption(f"Overrides file: {ovr_path}")

                            if ovr_path.exists():
                                try:
                                    ovr_df = pd.read_csv(ovr_path)
                                    st.caption(f"Current overrides: {len(ovr_df)}")
                                except Exception:
                                    st.caption("Current overrides: (failed to read)")
                            else:
                                st.caption("Current overrides: 0")

                            # ---- build queue from the same `view` used in the table ----
                            queue = view.head(nrows).reset_index(drop=True).copy()
                            queue["queue_pos"] = queue.index + 1

                            # ---- Show current overrides table (optional filter: only ids from current queue) ----
                            if ovr_path.exists():
                                try:
                                    ovr_df = pd.read_csv(ovr_path)
                                except Exception:
                                    ovr_df = pd.DataFrame()
                            else:
                                ovr_df = pd.DataFrame()

                            if not ovr_df.empty:
                                st.markdown("#### Current overrides (list)")

                                # normalize id column if present
                                if "source_row_id" in ovr_df.columns:
                                    ovr_df = ovr_df.copy()
                                    ovr_df["source_row_id"] = pd.to_numeric(ovr_df["source_row_id"], errors="coerce")

                                    only_from_queue = st.checkbox(
                                        "Show only overrides for current Top-errors queue",
                                        value=True,
                                        key=f"ovr_only_queue_{selected}",
                                    )

                                    ovr_view = ovr_df.dropna(subset=["source_row_id"]).copy()
                                    ovr_view["source_row_id"] = ovr_view["source_row_id"].astype(int)

                                    if only_from_queue:
                                        queue_ids = set(queue["source_row_id"].astype(int).tolist())
                                        ovr_view = ovr_view[ovr_view["source_row_id"].isin(queue_ids)]

                                    # pick useful columns if they exist
                                    cols = [c for c in
                                            ["source_row_id", "old_target", "new_target", "note", "model", "abs_score"]
                                            if c in ovr_view.columns]
                                    if not cols:
                                        cols = list(ovr_view.columns)

                                    # sort nicely
                                    if "abs_score" in ovr_view.columns:
                                        ovr_view = ovr_view.sort_values("abs_score", ascending=False)

                                    # limit rows to keep UI fast
                                    max_show = st.slider("Rows to show (overrides)", 10, 300, 50,
                                                         key=f"ovr_rows_{selected}")
                                    st.dataframe(
                                        ovr_view[cols].head(max_show),
                                        height=260,
                                        use_container_width=True,
                                    )
                                else:
                                    st.warning("Overrides file exists, but has no source_row_id column.")
                            else:
                                st.caption("Current overrides list: empty")


                            def _frag_local(s: str, n: int = 120) -> str:
                                s = str(s)
                                return s[:n] + ("…" if len(s) > n else "")


                            queue["text_frag"] = queue["text_raw"].astype(str).map(_frag_local)

                            options = queue.apply(
                                lambda r: f"#{int(r['queue_pos'])}  id={int(r['source_row_id'])}  "
                                          f"{r['target']}→{r['pred']}  |abs|={float(r['abs_score']):.3f}  "
                                          f"{r['text_frag']}",
                                axis=1,
                            ).tolist()

                            sel = st.selectbox(
                                "Pick row from current Top-errors queue",
                                options,
                                index=0,
                                key=f"remap_pick_{selected}",
                            )

                            sel_idx = options.index(sel)
                            row = queue.iloc[sel_idx]

                            chosen_sid = int(row["source_row_id"])
                            old_label = str(row["target"])
                            pred_label = str(row["pred"])
                            score = float(row.get("abs_score", 0.0))

                            st.write({"queue_pos": int(row["queue_pos"]), "source_row_id": chosen_sid,
                                      "old_label": old_label, "pred": pred_label, "abs_score": score})

                            st.text_area("Text (raw)", value=str(row.get("text_raw", "")), height=160,
                                         key=f"remap_raw_{selected}")
                            if "text_clean" in row:
                                st.text_area("Text (clean)", value=str(row.get("text_clean", "")), height=160,
                                             key=f"remap_clean_{selected}")

                            action = st.radio(
                                "Remap action",
                                ["Set label = predicted", "Flip label", "Custom label", "Skip"],
                                index=0,
                                key=f"remap_action_{selected}",
                            )

                            new_label = old_label
                            if action == "Set label = predicted":
                                new_label = pred_label
                            elif action == "Flip label":
                                new_label = "positive" if old_label == "negative" else "negative"
                            elif action == "Custom label":
                                new_label = st.selectbox("New label", ["positive", "negative"], index=0,
                                                         key=f"remap_custom_{selected}")

                            note = st.text_input("Note (optional)", value="", key=f"remap_note_{selected}")

                            c1, c2 = st.columns(2)
                            if c1.button("Save override", key=f"remap_save_{selected}"):
                                if action == "Skip":
                                    st.info("Skipped.")
                                else:
                                    ovr_path.parent.mkdir(parents=True, exist_ok=True)

                                    cols = ["source_row_id", "old_target", "new_target", "note", "model", "abs_score"]
                                    if ovr_path.exists():
                                        try:
                                            ovr = pd.read_csv(ovr_path)
                                        except Exception:
                                            ovr = pd.DataFrame(columns=cols)
                                    else:
                                        ovr = pd.DataFrame(columns=cols)

                                    ovr["source_row_id"] = pd.to_numeric(
                                        ovr.get("source_row_id", pd.Series([], dtype=int)), errors="coerce"
                                    )
                                    ovr = ovr[ovr["source_row_id"].fillna(-1).astype(int) != int(chosen_sid)]

                                    new_row = {
                                        "source_row_id": int(chosen_sid),
                                        "old_target": old_label,
                                        "new_target": new_label,
                                        "note": note,
                                        "model": selected,
                                        "abs_score": score,
                                    }
                                    ovr = pd.concat([ovr, pd.DataFrame([new_row])], ignore_index=True)
                                    ovr.to_csv(ovr_path, index=False, encoding="utf-8")
                                    st.success(f"Saved override: {chosen_sid} -> {new_label}")

                            if c2.button("Rebuild prepared + Retrain now", key=f"remap_retrain_{selected}"):
                                with st.spinner("Rebuilding prepared dataset and training..."):
                                    # rebuild will switch cache because dataset_sig includes overrides hash
                                    run_train_all(DATA_PATH, dataset_config_path=DATASET_CONFIG_PATH, test_size=0.2,
                                                  seed=42)
                                st.success("Done. Re-open Model quality to see updated errors/metrics.")
                                st.cache_data.clear()
                                st.rerun()
                else:
                    st.info(f"No errors file for this model yet: {errors_path.name}")

                with st.expander("Raw metrics JSON"):
                    st.json(metrics)
# ===================== Model comparison =====================
with tab4:
        st.subheader("Model comparison")

        if not REGISTRY_PATH.exists():
            st.info("No registry.json yet. Run: python scripts/ingest_and_train.py")
        else:
            registry = load_registry(REGISTRY_PATH)
            models = registry.get("models", [])
            if not models:
                st.warning("registry.json exists but models list is empty.")
            else:
                # таблица holdout-метрик
                dfm = pd.DataFrame(models)

                # подмешаем CV (если есть)
                if CV_REGISTRY_PATH.exists():
                    cvreg = load_cv_registry(CV_REGISTRY_PATH)
                    cvdf = pd.DataFrame(cvreg.get("models", []))
                    dfm = dfm.merge(cvdf[["name", "accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std"]],
                                    on="name", how="left", suffixes=("", "_cv"))

                dfm = dfm.sort_values("f1_macro", ascending=False)

                st.markdown("#### Summary table")
                show_cols = ["name", "description", "accuracy", "f1_macro"]
                if "f1_macro_mean" in dfm.columns:
                    show_cols += ["f1_macro_mean", "f1_macro_std", "accuracy_mean", "accuracy_std"]
                st.dataframe(dfm[show_cols], use_container_width=True, height=260)

                st.markdown("#### Quick charts")
                c1, c2 = st.columns(2)
                with c1:
                    st.bar_chart(dfm.set_index("name")["f1_macro"])
                with c2:
                    st.bar_chart(dfm.set_index("name")["accuracy"])

                # выбор моделей для визуального сравнения
                default_models = dfm["name"].head(3).tolist()
                selected = st.multiselect("Models to compare (plots below)", dfm["name"].tolist(),
                                          default=default_models)

                if selected:
                    st.markdown("#### Confusion matrices (side-by-side)")
                    cols = st.columns(len(selected))

                    for i, name in enumerate(selected):
                        row = next(m for m in models if m["name"] == name)
                        metrics_path = ROOT / "models" / row["metrics_file"]

                        with cols[i]:
                            st.caption(name)

                            if not metrics_path.exists():
                                st.warning(f"No metrics for {name}")
                                continue

                            met = json.loads(metrics_path.read_text(encoding="utf-8"))
                            cm = np.array(met.get("confusion_matrix", [[0, 0], [0, 0]]))
                            labels = met.get("confusion_matrix_labels", ["negative", "positive"])

                            fig = make_confusion_matrix_fig(cm, labels, small=True)
                            st.pyplot(fig)
                            plt.close(fig)

                    # ROC/PR curves
                    st.markdown("#### ROC / PR curves (same holdout split)")
                    seed = int(registry.get("seed", 42))
                    test_size = float(registry.get("test_size", 0.2))
                    X_test, y_test = get_holdout_split(seed=seed, test_size=test_size)
                    y_bin = np.array([1 if t == "positive" else 0 for t in y_test])

                    roc_fig, roc_ax = plt.subplots(figsize=(6.2, 4.2), dpi=120)
                    pr_fig, pr_ax = plt.subplots(figsize=(6.2, 4.2), dpi=120)

                    for name in selected:
                        row = next(m for m in models if m["name"] == name)
                        model_path = ROOT / "models" / row["model_file"]
                        if not model_path.exists():
                            continue
                        model = load_joblib_model(model_path)

                        scores = score_positive(model, X_test)

                        fpr, tpr, _ = roc_curve(y_bin, scores)
                        roc_auc = auc(fpr, tpr)
                        roc_ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

                        prec, rec, _ = precision_recall_curve(y_bin, scores)
                        pr_auc = auc(rec, prec)
                        pr_ax.plot(rec, prec, label=f"{name} (AUC={pr_auc:.3f})")

                    roc_ax.plot([0, 1], [0, 1], linestyle="--")
                    roc_ax.set_xlabel("False Positive Rate")
                    roc_ax.set_ylabel("True Positive Rate")
                    roc_ax.set_title("ROC")
                    roc_ax.legend()

                    pr_ax.set_xlabel("Recall")
                    pr_ax.set_ylabel("Precision")
                    pr_ax.set_title("Precision–Recall")
                    pr_ax.legend()

                    c1, c2 = st.columns(2)
                    with c1:
                        st.pyplot(roc_fig)
                    with c2:
                        st.pyplot(pr_fig)

                    # Top features
                    st.markdown("#### Top features (linear models)")
                    feat_model = st.selectbox("Choose model for feature importance", selected, index=0)
                    row = next(m for m in models if m["name"] == feat_model)
                    model_path = ROOT / "models" / row["model_file"]
                    if model_path.exists():
                        model = load_joblib_model(model_path)
                        top_pos, top_neg = top_linear_features(model, top_k=20)
                        if top_pos is None:
                            st.info(
                                "Feature importance is available only for linear models with coef_ (SVM linear / LogisticRegression).")
                        else:
                            left, right = st.columns(2)
                            with left:
                                st.markdown("**Top positive features**")
                                st.dataframe(pd.DataFrame(top_pos, columns=["feature", "weight"]), height=420,
                                             use_container_width=True)
                            with right:
                                st.markdown("**Top negative features**")
                                st.dataframe(pd.DataFrame(top_neg, columns=["feature", "weight"]), height=420,
                                             use_container_width=True)
                    else:
                        st.warning("Model file not found. Re-run training.")