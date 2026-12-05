#!/usr/bin/env bash
# Fetch an LLM snapshot from Hugging Face and run a vLLM-backed eval or generation task.
set -euo pipefail
HF_MODEL="${HF_MODEL:?}"
DEST="${MODEL_PATH:-/models/${HF_MODEL}}"
TASK="${TASK:-eval}"
mkdir -p "$(dirname "$DEST")" /eval/results /tmp
export HOME=/tmp HF_HOME=/tmp/hf
if [ ! -f "$DEST/config.json" ]; then
  python3 - << PY
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ["HF_MODEL"], local_dir=os.environ["DEST"],
                  token=os.environ.get("HF_TOKEN") or None)
PY
fi
export DEST MODEL_PATH="$DEST"
vllm serve "$DEST" \
  --served-model-name "${MODEL_NAME:-llm}" \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code \
  ${EXTRA_VLLM_ARGS:-} &
VLLM_PID=$!
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then wait $VLLM_PID; exit 1; fi
  sleep 10
  if [ "$i" = 180 ]; then exit 1; fi
done
export VLLM_BASE=http://127.0.0.1:8000/v1
case "$TASK" in
  eval) python3 /scripts/eval_llm.py ;;
  judge) python3 /scripts/judge_llm.py ;;
  gen) python3 /scripts/gen_synth.py ;;
  probe) python3 /scripts/probe_eval.py ;;
  *) echo "unknown TASK=$TASK"; exit 1 ;;
esac
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
