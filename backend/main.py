"""CPU prediction API for the checksum-verified DistilBERT fallback."""
import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from tokenizers import Tokenizer

MODEL = "indicclimatestance-v2-distilbert-onnx-fallback"
LABELS = ("AGAINST", "FAVOR", "NONE")
CHECKSUMS = {
    "model.onnx": "d5e7db45ef0d3dccfed9838f691a13efbd899f954e5bc69d1e9f3164f96aa7fd",
    "tokenizer.json": "bf1b59b7b11c95f194f51708d918eea378e09d05f84c0e1656dc5180e8117088",
    "config.json": "9a6a15e9627bc2b7b972598b26ee6a08f722e27d001e839207a6131789f39442",
}


def origins():
    allowed = []
    for origin in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(","):
        if not origin.strip():
            continue
        origin = origin.strip()
        url = urlsplit(origin)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
                or url.path or url.query or url.fragment or "*" in origin):
            raise ValueError("CORS_ORIGINS must contain exact HTTP(S) origins without paths")
        allowed.append(origin)
    return allowed


class Predictor:
    def __init__(self, folder):
        for name, expected in CHECKSUMS.items():
            with (folder / name).open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if tuple(config["id2label"][str(i)] for i in range(3)) != LABELS:
            raise ValueError("Unexpected checkpoint label order")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(length=128, pad_id=config["pad_token_id"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"],
        )

    def predict(self, text):
        tokens = self.tokenizer.encode(text)
        logits, = self.session.run(["logits"], {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
        })
        if logits.shape != (1, 3) or not np.isfinite(logits).all():
            raise ValueError("Unexpected classifier output")
        scores = np.exp(logits[0] - logits.max())
        winner = int(scores.argmax())
        return {"label": LABELS[winner], "score": float(scores[winner] / scores.sum()), "model": MODEL}


@asynccontextmanager
async def lifespan(app):
    folder = Path(os.getenv("MODEL_DIR", str(Path(__file__).with_name("model"))))
    try:
        app.state.predictor = Predictor(folder)
    except Exception as error:
        # Initialization diagnostics exclude all request text.
        import logging
        logging.getLogger(__name__).error("Model initialization failed: %s", error)
        app.state.predictor = None
    yield


app = FastAPI(title="IndicClimateStance prediction API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=origins(), allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def nonblank(cls, text):
        if not text.strip():
            raise ValueError("Statement is blank")
        return text.strip()


@app.exception_handler(RequestValidationError)
async def invalid_input(request, error):
    return JSONResponse({"detail": "Provide a nonblank text string of at most 2,000 characters."}, status_code=422)


@app.get("/health")
def health(request: Request):
    if request.app.state.predictor is None:
        return JSONResponse({"status": "unavailable"}, status_code=503)
    return {"status": "ready", "model": MODEL}


@app.post("/predict")
def predict(statement: Statement, request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        return JSONResponse({"detail": "Model unavailable."}, status_code=503)
    try:
        return predictor.predict(statement.text)
    except Exception:
        return JSONResponse({"detail": "Prediction failed. Please retry."}, status_code=503)
