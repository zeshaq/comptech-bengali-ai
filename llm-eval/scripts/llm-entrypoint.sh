#!/usr/bin/env bash
# Download an LLM snapshot from Hugging Face and run llm-eval/scripts/eval_llm.py.
set -euo pipefail
HF_MODEL="${HF_MODEL:?}"
DEST="${MODEL_PATH:-/models/${HF_MODEL}}"
OUT="${OUT:-/eval/results/llm}"
mkdir -p "$(dirname "$DEST")" "$OUT" /tmp
export HOME=/tmp HF_HOME=/tmp/hf
if [ ! -f "$DEST/config.json" ]; then
  python3 - << PY
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ["HF_MODEL"], local_dir=os.environ["DEST"],
                  token=os.environ.get("HF_TOKEN") or None)
PY
fi
export MODEL_PATH="$DEST" OUT="$OUT"
python3 /scripts/eval_llm.py
