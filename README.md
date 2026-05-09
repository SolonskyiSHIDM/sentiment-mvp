# Sentiment Analysis Information System (MVP)

**Stack:** FastAPI + Streamlit + SQLite + scikit-learn  
**Dataset:** Kaggle `ukrainian-user-review-sentiment-analysis-dataset` (CSV with `text`, `target`).

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Put the dataset
Copy your Kaggle file into: `data/review-data.csv`

Columns required: `text`, `target` (`positive` / `negative`).

## Ingest into SQLite + train the model
```bash
$env:PYTHONPATH = (Get-Location).Path
python scripts/ingest_and_train.py
```

Creates:
- `app/db/reviews.sqlite3`
- `models/sentiment.joblib`
- `models/metrics.json`

## Run the API
```bash
uvicorn app.api.main:app --reload
```

Test:
```bash
python scripts/test_api.py
```

## Run the UI
```bash
streamlit run app/ui/streamlit_app.py
```

Notes:
- Cleaning removes website tail words `розгорнути/згорнути` (+ variants) and NBSP.
- Baseline model: TF-IDF char n-grams (3–5) + Linear SVM (`class_weight=balanced`).


## Dataset mapping (any binary-labeled text dataset)
You can configure which CSV columns contain text/labels and how labels map to {positive, negative}.
Edit `config/dataset.json` or use Streamlit: **Dataset audit → Dataset settings (mapping)**.
After changing mapping, re-run training scripts.
