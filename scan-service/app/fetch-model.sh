#!/usr/bin/env bash
# Place a model snapshot under MODEL_PATH.
# Default: download zeshaq/comptech-paddleocr-bangla from Hugging Face.
# Alternative: set MODEL_ARCHIVE_URL (and optional MODEL_REGISTRY_USER /
# MODEL_REGISTRY_PASS) to extract a tar.gz snapshot instead.
set -euo pipefail
MODEL_ID="${MODEL_ID:-zeshaq/comptech-paddleocr-bangla}"
MODEL_PATH="${MODEL_PATH:-/models/comptech-paddleocr-bangla}"
if [ -f "$MODEL_PATH/config.json" ]; then
  echo "model present at $MODEL_PATH"
else
  mkdir -p "$(dirname "$MODEL_PATH")" /tmp/model-fetch
  if [ -n "${MODEL_ARCHIVE_URL:-}" ]; then
    AUTH=()
    if [ -n "${MODEL_REGISTRY_USER:-}" ]; then
      AUTH=(-u "$MODEL_REGISTRY_USER:${MODEL_REGISTRY_PASS:-}")
    fi
    curl -fSL --retry 5 "${AUTH[@]}" -o /tmp/model-fetch/snapshot.tar.gz "$MODEL_ARCHIVE_URL"
    if [ -n "${MODEL_ARCHIVE_SHA256:-}" ]; then
      echo "$MODEL_ARCHIVE_SHA256  /tmp/model-fetch/snapshot.tar.gz" | sha256sum -c -
    fi
    mkdir -p "$MODEL_PATH"
    tar -C "$MODEL_PATH" --strip-components="${MODEL_ARCHIVE_STRIP:-0}" -xzf /tmp/model-fetch/snapshot.tar.gz
    rm -f /tmp/model-fetch/snapshot.tar.gz
  else
    python3 - << PY
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ.get("MODEL_ID", "zeshaq/comptech-paddleocr-bangla"),
    local_dir=os.environ.get("MODEL_PATH", "/models/comptech-paddleocr-bangla"),
    token=os.environ.get("HF_TOKEN") or None,
)
PY
  fi
fi
# Optional PDF helper
if [ ! -d /models/pylib/pypdfium2 ]; then
  pip install --no-cache-dir --target /models/pylib --index-url https://pypi.org/simple pypdfium2==5.15.2 \
    || echo "WARN pypdfium2 not installed: PDF input disabled"
fi
