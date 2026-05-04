import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from app.ml.predict import load_model, predict_one
from app.common.text_clean import clean_text

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "review-data.csv"
METRICS_PATH = ROOT / "models" / "metrics.json"
ERRORS_PATH = ROOT / "models" / "errors.csv"
CV_PATH = ROOT / "models" / "cv_metrics.json"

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
def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data(show_spinner=False)
def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_data(show_spinner=False)
def load_errors(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def word_count_bins(series: pd.Series) -> pd.Series:
    # bins for nicer histogram-like view
    bins = [0, 50, 100, 150, 200, 300, 10_000]
    labels = ["0–50", "51–100", "101–150", "151–200", "201–300", "301+"]
    b = pd.cut(series, bins=bins, labels=labels, include_lowest=True, right=True)
    return b.value_counts().reindex(labels, fill_value=0)

def show_confusion_matrix(cm: np.ndarray, labels: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=120)
    ax.imshow(cm)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=11)

    st.pyplot(fig)

# ---------- tabs ----------
tab1, tab2, tab3 = st.tabs(["Predict", "Dataset audit", "Model quality"])

# ===================== Predict =====================
with tab1:
    st.subheader("Predict sentiment")

    left, right = st.columns([1.3, 1])

    # state for text box
    if "predict_text" not in st.session_state:
        st.session_state["predict_text"] = ""

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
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
                df = load_dataset(DATA_PATH)
                st.session_state["predict_text"] = str(df.sample(1)["text"].iloc[0])
                st.rerun()
            else:
                st.warning("Dataset not found at data/review-data.csv")

        if use_error:
            if ERRORS_PATH.exists():
                err = load_errors(ERRORS_PATH)
                st.session_state["predict_text"] = str(err.sample(1)["text_raw"].iloc[0])
                st.rerun()
            else:
                st.warning("errors.csv not found yet. Re-run training to generate it.")

        with st.expander("Show cleaned text"):
            st.write(clean_text(st.session_state["predict_text"]))

        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Result")

        # show quick model info if exists
        if METRICS_PATH.exists():
            m = load_metrics(METRICS_PATH)
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{m.get('accuracy', 0):.4f}")
            m2.metric("Macro F1", f"{m.get('f1_macro', 0):.4f}")
            st.caption("Confidence is pseudo-probability for LinearSVC (based on decision score).")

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

        st.markdown('</div>', unsafe_allow_html=True)

# ===================== Dataset audit =====================
with tab2:
    st.subheader("Dataset audit")

    if not DATA_PATH.exists():
        st.info("Put dataset at: data/review-data.csv")
    else:
        df = load_dataset(DATA_PATH)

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

    if not METRICS_PATH.exists():
        st.info("No metrics found. Run: python scripts/ingest_and_train.py")
    else:
        metrics = load_metrics(METRICS_PATH)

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
                st.info("No report found in metrics.json")

        # CV metrics (optional)
        if CV_PATH.exists():
            cv = json.loads(CV_PATH.read_text(encoding="utf-8"))
            st.markdown("#### Cross-validation (5-fold)")
            c1, c2 = st.columns(2)
            c1.metric("CV Accuracy", f"{cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}")
            c2.metric("CV Macro F1", f"{cv['f1_macro_mean']:.4f} ± {cv['f1_macro_std']:.4f}")

        st.markdown("<hr/>", unsafe_allow_html=True)

        st.markdown("#### Top confident errors")
        if ERRORS_PATH.exists():
            err = load_errors(ERRORS_PATH)

            f1, f2, f3 = st.columns([1.2, 1, 1])
            with f1:
                show_only = st.selectbox("Filter", ["All errors", "pos→neg", "neg→pos"])
            with f2:
                min_abs = st.slider("Min |score|", 0.0, float(err["abs_score"].max()), 0.0)
            with f3:
                nrows = st.slider("Rows", 10, 200, 50)

            view = err.copy()
            if show_only == "pos→neg":
                view = view[(view["target"] == "positive") & (view["pred"] == "negative")]
            elif show_only == "neg→pos":
                view = view[(view["target"] == "negative") & (view["pred"] == "positive")]

            view = view[view["abs_score"] >= min_abs].sort_values("abs_score", ascending=False)

            # scrollable table
            st.dataframe(
                view[["target", "pred", "abs_score", "text_raw"]].head(nrows),
                use_container_width=True,
                height=420,
            )

            with st.expander("Raw errors.csv (first 5 rows)"):
                st.dataframe(err.head(5), use_container_width=True)

        else:
            st.info("No errors.csv yet. Re-run: python scripts/ingest_and_train.py")

        with st.expander("Raw metrics.json"):
            st.json(metrics)