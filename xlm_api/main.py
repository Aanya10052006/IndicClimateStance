
from pathlib import Path
import os
import csv
import io

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

HF_REPO_ID = "Aanya10/IndicClimateStance-XLMR-ONNX"
HF_TOKEN = os.getenv("HF_TOKEN")

LABELS = {
    0: "Against",
    1: "Favour",
    2: "None"
}

app = FastAPI(title="IndicClimateStance XLM-R API")

# Download model files from the private Hugging Face repository
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN environment variable is missing.")

snapshot_download(
    repo_id=HF_REPO_ID,
    token=HF_TOKEN,
    local_dir=str(MODEL_DIR),
    allow_patterns=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model_int8.onnx"
    ]
)

MODEL_PATH = MODEL_DIR / "model_int8.onnx"

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True
)

session_options = ort.SessionOptions()

session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
session_options.intra_op_num_threads = 1
session_options.inter_op_num_threads = 1
session_options.enable_mem_pattern = False
session_options.enable_cpu_mem_arena = False
session_options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_DISABLE_ALL
)

session = ort.InferenceSession(
    str(MODEL_PATH),
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)
input_names = {item.name for item in session.get_inputs()}


class PredictionRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "IndicClimateStance XLM-R API is running"}


@app.get("/health")
def health():
    return {"status": "healthy", "model": "XLM-R INT8"}


@app.post("/predict")
def predict(request: PredictionRequest):
    encoded = tokenizer(
        request.text,
        return_tensors="np",
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.astype(np.int64)
        for key, value in encoded.items()
        if key in input_names
    }

    logits = session.run(None, inputs)[0][0]
    prediction_id = int(np.argmax(logits))

    return {
        "text": request.text,
        "label": LABELS[prediction_id],
        "logits": logits.tolist()
    }


@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    content = await file.read()

    try:
        decoded = content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(decoded))

        if not reader.fieldnames:
            raise HTTPException(
                status_code=400,
                detail="CSV file is empty."
            )

        if "Id" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise HTTPException(
                status_code=400,
                detail="CSV must contain Id and text columns."
            )

        rows = list(reader)

    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="CSV must be UTF-8 encoded."
        )

    texts = [row.get("text") or "" for row in rows]
    predictions = []
    batch_size = 16

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]

        encoded = tokenizer(
            batch_texts,
            return_tensors="np",
            truncation=True,
            padding=True,
            max_length=128
        )

        inputs = {
            key: value.astype(np.int64)
            for key, value in encoded.items()
            if key in input_names
        }

        logits = session.run(None, inputs)[0]
        predicted_ids = np.argmax(logits, axis=1)

        predictions.extend(
            LABELS[int(predicted_id)]
            for predicted_id in predicted_ids
        )

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["Id", "label"])

    for row, prediction in zip(rows, predictions):
        writer.writerow([row["Id"], prediction])

    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="output_G175.csv"'
        }
    )