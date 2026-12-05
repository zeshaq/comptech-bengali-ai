#!/usr/bin/env bash
# Like gpu-job-entrypoint.sh, but runs the Hugging Face / transformers client
# (scripts/run_ocr_hf.py) instead of vLLM.
set -euo pipefail
HF_MODEL="${HF_MODEL:?}"
ORG="${HF_MODEL%%/*}"; NAME="${HF_MODEL#*/}"
DEST="${MODEL_PATH:-/models/${ORG}/${NAME}}"
mkdir -p /models /eval/results /tmp
export HOME=/tmp HF_HOME=/tmp/hf TRANSFORMERS_CACHE=/tmp/hf
if [ ! -f "$DEST/config.json" ]; then
  python3 - << PY
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ["HF_MODEL"], local_dir=os.environ.get("DEST") or os.environ["MODEL_PATH"],
                  token=os.environ.get("HF_TOKEN") or None)
PY
fi
export MODEL_PATH="$DEST"
export TESTSET="${TESTSET:-/eval/testset}"
export OUT="${OUT:-/eval/results/${MODEL_NAME:-ocr}.jsonl}"
python3 /scripts/run_ocr_hf.py
python3 /scripts/score_jsonl.py "$OUT" "${OUT%.jsonl}.score.json" || true
