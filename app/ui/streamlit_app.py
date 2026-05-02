import json
from pathlib import Path

import streamlit as st
import pandas as pd

from app.ml.predict import load_model, predict_one
from app.common.text_clean import clean_text

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "review-data.csv"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Sentiment System", layout="wide")
st.title("Sentiment Analysis Information System (MVP)")

tab1, tab2, tab3 = st.tabs(["Predict", "Dataset audit", "Model quality"])

with tab1:
    st.subheader("Predict sentiment")
    text = st.text_area("Paste a review text:", height=180)
    if st.button("Analyze"):
        model = load_model()
        st.json(predict_one(model, text))

with tab2:
    st.subheader("Dataset audit")
    if not DATA_PATH.exists():
        st.info("Put dataset at: data/review-data.csv")
    else:
        df = pd.read_csv(DATA_PATH)
        st.write("Rows:", len(df))
        st.write("Columns:", list(df.columns))
        if {"text", "target"}.issubset(df.columns):
            st.write("Label distribution:")
            st.dataframe(df["target"].value_counts())
            lens = df["text"].astype(str).map(lambda s: len(s.split()))
            st.write("Word count (median / p25 / p75 / p95):",
                     int(lens.median()), int(lens.quantile(0.25)), int(lens.quantile(0.75)), int(lens.quantile(0.95)))
            dups = int(df["text"].duplicated().sum())
            st.write("Duplicate texts:", dups)
            st.write("Preview (cleaned):")
            st.dataframe(pd.DataFrame({
                "raw": df["text"].astype(str).head(5),
                "clean": df["text"].astype(str).head(5).map(clean_text),
                "target": df["target"].head(5),
            }))
        else:
            st.warning("Dataset must contain columns: text, target")

with tab3:
    st.subheader("Model quality")
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.json({
            "accuracy": metrics.get("accuracy"),
            "f1_macro": metrics.get("f1_macro"),
            "confusion_matrix": metrics.get("confusion_matrix"),
        })
        st.caption("Full metrics are stored in models/metrics.json")
    else:
        st.info("No metrics found. Run: python scripts/ingest_and_train.py")
