#!/usr/bin/env bash
# Fetch a model snapshot (Hugging Face or MODEL_ARCHIVE_URL), serve it with vLLM,
# run the OCR client, then score. Intended for a batch Job.
# Env: HF_MODEL (org/name), MODEL_PATH, TESTSET, OUT, MODEL_NAME, HF_TOKEN (optional)
set -euo pipefail
HF_MODEL="${HF_MODEL:?}"
ORG="${HF_MODEL%%/*}"; NAME="${HF_MODEL#*/}"
DEST="${MODEL_PATH:-/models/${ORG}/${NAME}}"
mkdir -p /models /eval/results
if [ ! -f "$DEST/config.json" ]; then
  if [ -n "${MODEL_ARCHIVE_URL:-}" ]; then
    mkdir -p "/models/${ORG}" /tmp/model-fetch
    AUTH=()
    if [ -n "${MODEL_REGISTRY_USER:-}" ]; then
      AUTH=(-u "$MODEL_REGISTRY_USER:${MODEL_REGISTRY_PASS:-}")
    fi
    curl -fSL --retry 5 "${AUTH[@]}" -o /tmp/model-fetch/snapshot.tar.gz "$MODEL_ARCHIVE_URL"
    tar -C "/models/${ORG}" -xzf /tmp/model-fetch/snapshot.tar.gz
    rm -f /tmp/model-fetch/snapshot.tar.gz
  else
    python3 - << PY
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ["HF_MODEL"], local_dir=os.environ["DEST"],
                  token=os.environ.get("HF_TOKEN") or None)
PY
  fi
fi
export DEST
vllm serve "$DEST" \
  --served-model-name "${MODEL_NAME:-ocr}" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len "${MAX_MODEL_LEN:-4096}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}" \
  --limit-mm-per-prompt '{"image":1}' \
  --trust-remote-code \
  ${EXTRA_VLLM_ARGS:-} &
VLLM_PID=$!
echo "vLLM pid $VLLM_PID"
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "vLLM ready (try=$i)"
    break
  fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "vLLM exited early"; wait $VLLM_PID; exit 1
  fi
  sleep 10
  if [ "$i" = 180 ]; then echo "vLLM did not become ready"; exit 1; fi
done
export VLLM_BASE=http://127.0.0.1:8000/v1
export MODEL_NAME="${MODEL_NAME:-ocr}"
export TESTSET="${TESTSET:-/eval/testset}"
export OUT="${OUT:-/eval/results/${MODEL_NAME}.jsonl}"
python3 /scripts/run_ocr_vllm.py
date -u +%FT%TZ > "${OUT}.done"
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
echo ENTRY_DONE
python3 /scripts/score_jsonl.py "$OUT" "${OUT%.jsonl}.score.json" || true
