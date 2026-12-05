#!/usr/bin/env bash
# Serve the OCR model with vLLM. Set MODEL_PATH to a local snapshot
# (for example the Hugging Face repo zeshaq/comptech-paddleocr-bangla).
set -euo pipefail
MODEL_PATH="${MODEL_PATH:-/models/comptech-paddleocr-bangla}"
SERVED_NAME="${SERVED_MODEL_NAME:-comptech-paddleocr-bangla}"
exec vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" bangla-hw-ocr \
  --host 127.0.0.1 --port 8000 \
  --max-model-len "${MAX_MODEL_LEN:-4096}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" \
  --max-num-seqs "${MAX_NUM_SEQS:-64}" \
  --limit-mm-per-prompt '{"image":1}' \
  --trust-remote-code --max-logprobs 1 ${EXTRA_VLLM_ARGS:-}
