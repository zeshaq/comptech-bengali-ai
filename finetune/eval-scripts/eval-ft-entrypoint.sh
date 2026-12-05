#!/usr/bin/env bash
# Run OCR evaluation on a fine-tuned snapshot (Hugging Face or local MODEL_PATH).
set -euo pipefail
export MODEL_PATH="${MODEL_PATH:-/models/comptech-paddleocr-bangla}"
export TESTSET="${TESTSET:-/eval/testset}"
export OUT="${OUT:-/eval/results/ft.jsonl}"
python3 /scripts/run_ocr_hf.py
python3 /eval/score_jsonl.py "$OUT" "${OUT%.jsonl}.score.json" || true
