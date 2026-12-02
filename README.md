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

Live prediction is unavailable. A live original-model demo requires a fine-tuned checkpoint and compatible tokenizer, or a working API backed by those assets. For future integration, an API could accept `POST` JSON `{"text":"..."}` and return `{"label":"Favour","score":0.82}`. The label must be Favour, Against, or None. The optional score must be a finite number from zero through one. Only enable the button after configuring and verifying an actual endpoint. Handle request failures and unexpected responses without displaying a prediction. Keep credentials on the server.
