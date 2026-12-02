from pathlib import Path
import joblib

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).with_name("model.joblib")
model = joblib.load(MODEL_PATH)

app = FastAPI(title="IndicClimateStance API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class Statement(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

@app.get("/")
def root():
    return {"status": "ready", "model": "Word + Character TF-IDF Logistic Regression"}

@app.get("/health")
def health():
    return {"status": "ready"}

@app.post("/predict")
def predict(statement: Statement):
    probabilities = model.predict_proba([statement.text])[0]
    index = int(probabilities.argmax())
    return {
        "label": str(model.classes_[index]),
        "score": float(probabilities[index]),
        "probabilities": {
            str(label): float(score)
            for label, score in zip(model.classes_, probabilities)
        },
        "model": "Word + Character TF-IDF Logistic Regression"
    }
