#!/usr/bin/env bash
# Supervised fine-tune of PaddleOCR-VL on BN-HTRd via official ERNIEKit.
# Set MODEL_PATH (base snapshot), SFT_CONFIG, and a prepared data directory.
# The base snapshot can come from Hugging Face (hasanmdsadadul/PaddleOCR-VL-1.6-Bangla).
set -euo pipefail
export HOME="${HOME:-/tmp}"
HF_MODEL="${HF_MODEL:-hasanmdsadadul/PaddleOCR-VL-1.6-Bangla}"
DEST="${MODEL_PATH:-/models/${HF_MODEL}}"
NPROC="${NPROC:-1}"
SFT_CONFIG="${SFT_CONFIG:?}"
DATA_DIR="${DATA_DIR:-/eval/finetune/bnht_rd}"
mkdir -p /models /ft/output /scratch /tmp

if [ ! -f "$DEST/config.json" ]; then
  python3 - << PY
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ["HF_MODEL"], local_dir=os.environ["DEST"],
                  token=os.environ.get("HF_TOKEN") or None)
PY
fi

if [ ! -x /scratch/ernie-venv/ok ]; then
  echo "INSTALL ERNIEKit"
  cd /scratch
  if [ ! -d ERNIE ]; then
    git clone --depth 1 --branch release/v1.5 https://github.com/PaddlePaddle/ERNIE.git
  fi
  cd ERNIE
  python -m pip install -r requirements/gpu/requirements.txt
  python -m pip install -e .
  python -m pip install tensorboard opencv-python-headless 'numpy==1.26.4'
  mkdir -p /scratch/ernie-venv && touch /scratch/ernie-venv/ok
fi

export PATH="$HOME/.local/bin:$PATH"
cd "$DATA_DIR"
mkdir -p /ft/output
echo "START SFT nproc=$NPROC config=$SFT_CONFIG"
CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NPROC-1))) \
  erniekit train "$SFT_CONFIG" \
    model_name_or_path="$DEST" \
    convert_from_hf=True 2>&1 | tee -a /ft/output/train.log
echo "SFT_DONE"
