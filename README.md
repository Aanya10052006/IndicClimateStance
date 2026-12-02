# IndicClimateStance frontend

This static research site presents aggregate results from the original IndicClimateStance project.

## Preview locally

From this folder, run:

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Open http://127.0.0.1:8000/. The browser loads aggregate JSON through the local server.

## Publish

Publish the `indic-climate-stance-frontend/` directory as a static site. It contains `index.html` at its root, requires no build command, and uses relative asset URLs for subdirectory hosting.

## Sources and inference

`assets/results.json` preserves the exact validation decimals from the original `results/final_model_comparison.csv` and English aggregates from `results/english_evaluation/english_xlmr_adjudicated_metrics.json`. The interface formats accuracy as percentages and F1 to four decimals. The original English confusion matrix is included. The frontend package contains aggregate results only.

Live prediction is disabled by default. A live original-model demo requires a fine-tuned checkpoint and compatible tokenizer, or a working API backed by those assets. The frontend accepts an API that consumes `POST` JSON `{"text":"..."}` and return `{"label":"FAVOR","score":0.82,"model":"model-version"}`. The current API contract requires a canonical label, a finite score from zero through one, and a model identifier. Only enable the button after configuring and verifying an actual endpoint. Handle request failures and unexpected responses without displaying a prediction. Keep credentials on the server.

## CPU prediction preview

The original Weighted XLM-RoBERTa checkpoint and tokenizer were unavailable.
This API accepts only the audited **v2 DistilBERT fallback**. Its outputs are
separate from the original project's research metrics. It tends to overpredict
Favour. It predicted Favour for all six support, denial and neutral Hindi and
Bengali checks, getting only the two support cases correct.

Use Python 3.12. Extract the original v2 ONNX fallback export into
`backend/model/`, directly containing these files:

| File | SHA-256 |
| --- | --- |
| model.onnx | `d5e7db45ef0d3dccfed9838f691a13efbd899f954e5bc69d1e9f3164f96aa7fd` |
| tokenizer.json | `bf1b59b7b11c95f194f51708d918eea378e09d05f84c0e1656dc5180e8117088` |
| config.json | `9a6a15e9627bc2b7b972598b26ee6a08f722e27d001e839207a6131789f39442` |

```sh
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --no-access-log
```

In a second terminal, serve the repository root with the preview command
above. For local testing only, set `window.INDIC_STANCE_API_BASE` in
`prediction-config.js` to `http://127.0.0.1:8001`. Open
http://127.0.0.1:8000/ and submit a statement.

`GET /health` reports readiness after checksum validation and model loading.
`POST /predict` accepts JSON `{"text":"..."}` and returns
`{"label":"FAVOR","score":0.84,"model":"indicclimatestance-v2-distilbert-onnx-fallback"}`
as its response shape. Actual scores vary. The model score is a softmax value
and has not been calibrated. Inputs must be nonblank strings of up to 2,000
characters. Invalid input returns 422 and unavailable inference returns 503.
The CPU tokenizer and label ordering match the audited v2 grading export:
128 token truncation and padding, attention mask, AGAINST, FAVOR, NONE.

## Deployment and rollback

Serve the existing repository-root frontend as a static site. For the separate
API, build from `backend/` using its Dockerfile and run one CPU worker. Use a
host sized for the roughly 516 MiB model plus runtime memory and benchmark it
before sharing. Mount the private, read-only model directory and set
`MODEL_DIR` to its container path. Set `CORS_ORIGINS` to the comma-separated
exact HTTPS origins of the production frontend and authorized previews, without
paths or trailing slashes. Give the frontend the verified HTTPS API base in
`prediction-config.js` only after the fallback is approved for public use.
Check readiness, preflight, predictions and the preview UI before publishing.
No credentials are needed in the frontend. Roll back by clearing the base URL
and republishing the static files. Revert the API separately to the last verified
container and model mount if needed. The professor's grading files and runner
are outside this integration.
