# Bangla OCR scan service

FastAPI app plus OpenCV line segmenters. The app sends each line crop to a vLLM server running [comptech-paddleocr-bangla](https://huggingface.co/zeshaq/comptech-paddleocr-bangla).

- `app/segment.py` — **v3**, the default segmenter (deskew, rule/faint-ink filters, line grouping).
- `app/segment_v5.py` — **v5**, opt-in (`seg=v5`): stronger on tables and dark borders; table cells are joined with ` | ` in the page text.
- `app/app.py` — HTTP API, basic auth (optional, via `AUTH_USER` / `AUTH_PASS`), confidence flags, crop prep (`prep=v3|pad|wb|wbpad`).
- `app/index.html` — small web UI.
- `app/start-vllm.sh` / `fetch-model.sh` — serve or download weights (`MODEL_PATH`, or `MODEL_ID` / `MODEL_ARCHIVE_URL`).
- `eval/` — clients that call `/api/ocr` and score with `gcer.py`.
- `redeploy.sh` — rebuild a Kubernetes ConfigMap from `app/`.

See the root README for a local run. Example manifests: `../deploy/bangla-ocr.yaml`.
