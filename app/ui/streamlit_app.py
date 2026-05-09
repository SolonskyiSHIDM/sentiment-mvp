import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_recall_curve, auc, ConfusionMatrixDisplay

from app.ml.predict import load_model, predict_one
from app.common.text_clean import clean_text
from app.common.dataset_io import load_dataset_config, save_dataset_config, standardize_df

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


@st.cache_data(show_spinner=False)
def load_dataset_std(path: Path, cfg_mtime: float) -> pd.DataFrame:
    df_raw = load_dataset_raw(path)
    cfg = load_dataset_config(DATASET_CONFIG_PATH)
    return standardize_df(df_raw, cfg)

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
    df = load_dataset_std(DATA_PATH, _cfg_mtime())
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
                    df = load_dataset_std(DATA_PATH, _cfg_mtime())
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
    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
    if uploaded is not None:
        DATA_PATH.parent.mkdir(exist_ok=True)
        DATA_PATH.write_bytes(uploaded.getvalue())
        st.success(f"Saved dataset to: {DATA_PATH}")
        st.cache_data.clear()
        st.rerun()

    st.subheader("Dataset audit")
    with st.expander("Dataset settings (mapping)"):
        if not DATA_PATH.exists():
            st.info("Upload dataset to data/review-data.csv to configure mapping.")
        else:
            df_raw = load_dataset_raw(DATA_PATH)
            cfg = load_dataset_config(DATASET_CONFIG_PATH)

            cols = list(df_raw.columns)
            text_col = st.selectbox("Text column", cols, index=cols.index(cfg.get("text_col", cols[0])) if cfg.get("text_col") in cols else 0)
            label_col = st.selectbox("Label column", cols, index=cols.index(cfg.get("label_col", cols[0])) if cfg.get("label_col") in cols else 0)

            # show unique label values (limited)
            uniq = df_raw[label_col].dropna().astype(str).value_counts().head(30).index.tolist()
            if len(uniq) < 2:
                st.warning("Need at least 2 unique label values to map.")
            else:
                pos_val = st.selectbox("Value treated as POSITIVE", uniq, index=0)
                neg_val = st.selectbox("Value treated as NEGATIVE", uniq, index=1 if len(uniq) > 1 else 0)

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
                        st.success("Saved config/dataset.json. Re-run training to apply.")
                        st.cache_data.clear()
                        st.rerun()

    if not DATA_PATH.exists():
        st.info("Put dataset at: data/review-data.csv")
    else:
        df = load_dataset_std(DATA_PATH, _cfg_mtime())

        if not {"text", "target"}.issubset(df.columns):
            st.warning("Dataset must contain columns: text, target")
        else:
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

            with st.expander("Preview cleaned samples"):
                prev = pd.DataFrame(
                    {
                        "raw": df["text"].astype(str).head(10),
                        "clean": df["text"].astype(str).head(10).map(clean_text),
                        "target": df["target"].head(10),
                    }
                )
                st.dataframe(prev, use_container_width=True, height=320)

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
                    st.dataframe(view[["target", "pred", "abs_score", "text_raw"]].head(nrows),
                                 use_container_width=True, height=420)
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