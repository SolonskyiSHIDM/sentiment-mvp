from fastapi import FastAPI
from pydantic import BaseModel

from app.ml.predict import load_model, predict_one

app = FastAPI(title="Sentiment Analysis API", version="0.1.0")
_model = None

class PredictRequest(BaseModel):
    text: str

@app.on_event("startup")
def _startup():
    global _model
    _model = load_model()

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/predict")
def predict(req: PredictRequest):
    return predict_one(_model, req.text)
