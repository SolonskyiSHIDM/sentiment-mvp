from pathlib import Path

import pandas as pd

from app.common.text_clean import clean_text
from app.db.db import init_db, insert_reviews, fetch_stats
from app.ml.train import train_from_csv

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "review-data.csv"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Put the dataset at data/review-data.csv")

    df = pd.read_csv(DATA_PATH)
    if not {"text", "target"}.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: text, target. Found: {list(df.columns)}")

    init_db()
    rows = []
    for _, r in df.iterrows():
        raw = str(r["text"])
        clean = clean_text(raw)
        target = str(r["target"])
        rows.append((raw, clean, target, len(clean), len(clean.split())))
    n = insert_reviews(rows)

    print("Inserted rows:", n)
    print("DB stats:", fetch_stats())

    metrics = train_from_csv(DATA_PATH)
    print("Trained model saved. Key metrics:", {k: metrics[k] for k in ["accuracy", "f1_macro"]})

if __name__ == "__main__":
    main()
