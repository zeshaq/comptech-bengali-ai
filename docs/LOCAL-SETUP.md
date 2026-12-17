# Local setup: plain Linux GPU servers over SSH

How to run this project on ordinary Linux servers with NVIDIA GPUs, without OpenShift or Kubernetes.
It assumes Ubuntu 22.04/24.04 (or similar), a working NVIDIA driver (`nvidia-smi` lists the GPUs), and SSH access.
The Kubernetes examples in `deploy/` are optional and not needed here.

## 1. Layout

Pick one directory for code, data and models. On the main server:

```bash
git clone https://github.com/zeshaq/comptech-bengali-ai.git ~/comptech-bengali-ai
cd ~/comptech-bengali-ai
export DATA_ROOT=$PWD/data        # datasets, test sets, outputs (scripts default to ./data)
export MODELS_DIR=$PWD/models     # local model storage (replaces the old model registry)
mkdir -p "$DATA_ROOT" "$MODELS_DIR"
```

`models/` and `data/` are git-ignored. Keep weights and data out of git.

On each extra GPU server, repeat the clone and use the same layout. Copy files between servers with `rsync -aP`:

```bash
rsync -aP ~/comptech-bengali-ai/models/ gpu-server-1:comptech-bengali-ai/models/
```

## 2. Python environment

```bash
sudo apt-get install -y python3-venv git git-lfs rsync
python3 -m venv .venv && . .venv/bin/activate
pip install -U pip
pip install -r requirements.txt "huggingface_hub[cli]"
```

Serving uses vLLM. Install it in its own environment so its pinned torch does not clash with training packages:

```bash
python3 -m venv .venv-vllm && . .venv-vllm/bin/activate
pip install -U vllm
```

Containers are optional. If you prefer them, `podman` or `docker` with the NVIDIA container toolkit can run
`vllm/vllm-openai` and mount `$MODELS_DIR` at `/models`. The commands below use plain virtualenvs.

Log in to Hugging Face once per server (needed for the private data repo):

```bash
hf auth login        # paste a read token; or export HF_TOKEN=... in the shell, never in a file in the repo
```

## 3. Models

Download into `$MODELS_DIR/<name>`:

```bash
# Published models
hf download zeshaq/comptech-paddleocr-bangla --local-dir "$MODELS_DIR/comptech-paddleocr-bangla"
hf download zeshaq/comptech-gemma-bangla     --local-dir "$MODELS_DIR/comptech-gemma-bangla"

# Base models
hf download hasanmdsadadul/PaddleOCR-VL-1.6-Bangla --local-dir "$MODELS_DIR/PaddleOCR-VL-1.6-Bangla"
hf download google/gemma-4-31B-it                  --local-dir "$MODELS_DIR/gemma-4-31B-it"
```

| Model | Use | Licence | Approx. size |
|---|---|---|---|
| `zeshaq/comptech-paddleocr-bangla` | Handwriting OCR (published fine-tune, v1) | CC BY-SA 4.0 | ~1.8 GB |
| `hasanmdsadadul/PaddleOCR-VL-1.6-Bangla` | Base OCR model; better than the fine-tune on printed text | CC BY-SA 4.0 | ~1.8 GB |
| `zeshaq/comptech-gemma-bangla` | Bangladeshi Bangla LLM (merged FP8 fine-tune of Gemma 4 31B) | Apache 2.0 | ~33 GB |
| `google/gemma-4-31B-it` | Base LLM, bf16 (needed to re-train LoRA) | Apache 2.0 | ~62 GB |

Check free disk before downloading (`df -h .`). Verify a download with `hf download ... --local-dir` again; it skips files that are already complete.

## 4. Private data

The datasets, test sets, results and private labelling data live in the private dataset repo
`zeshaq/comptech-bengali-ai-data`. Download it into `data/`:

```bash
cd ~/comptech-bengali-ai
hf download zeshaq/comptech-bengali-ai-data --repo-type dataset --local-dir data
export DATA_ROOT=$PWD/data

# The data is stored as one tar archive per folder. Check and extract:
cd data
sha256sum -c SHA256SUMS
for f in *.tar; do tar -xf "$f"; done
cd ..
ls data
# optional: rm data/*.tar   # frees about 6.5 GB after extraction
```

Layout (what the scripts expect):

```
data/BN-HTRd/Dataset/      BN-HTRd handwritten pages (CC BY 4.0)
data/hwtestset/           held-out BN-HTRd handwriting test set
data/BanglaWriting/       BanglaWriting (CC BY-NC 3.0, evaluation only)
data/BPS2025/Raw data/    BPS2025 (CC BY 4.0)
data/finetune/            BN-HTRd line SFT data
data/train/               v2 line sets and ERNIEKit mixes (train/ernie)
data/testsets/            bw_lines, bps_lines, and real-document test lines
data/printed-testset/     printed juktakkhor test set
data/llm/                 Gemma bn-BD fine-tune data (train.jsonl, val.jsonl)
data/results/             recorded results
data/private/             private scans, ground truth and labelling pack
```

Public datasets can also be downloaded from their official pages (see the README).

## 5. Scan service (OCR API)

```bash
# terminal 1: serve the OCR model
. .venv-vllm/bin/activate
export MODEL_PATH=$MODELS_DIR/comptech-paddleocr-bangla
CUDA_VISIBLE_DEVICES=0 bash scan-service/app/start-vllm.sh      # 127.0.0.1:8000

# terminal 2: start the API
. .venv/bin/activate
cd scan-service/app
export VLLM_BASE=http://127.0.0.1:8000/v1 MODEL_NAME=bangla-hw-ocr
# optional: export AUTH_USER=... AUTH_PASS=...
python3 -m uvicorn app:app --host 127.0.0.1 --port 8080
```

From your laptop, forward the port: `ssh -L 8080:127.0.0.1:8080 <server>`, then open http://127.0.0.1:8080.
Or call it directly:

```bash
curl -F file=@page.pdf -F mode=lines http://127.0.0.1:8080/api/ocr
curl -F file=@table.jpg -F seg=v5 http://127.0.0.1:8080/api/ocr     # tables / dark borders
```

For printed-only documents, serve the base model instead (`MODEL_PATH=$MODELS_DIR/PaddleOCR-VL-1.6-Bangla`).
To keep the service running after logout, start both parts inside `tmux` or as `systemd --user` services.

## 6. Serve the Gemma Bangla LLM

```bash
. .venv-vllm/bin/activate
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODELS_DIR/comptech-gemma-bangla" \
  --served-model-name comptech-gemma-bangla --host 127.0.0.1 --port 8001 \
  --max-model-len 8192 --gpu-memory-utilization 0.92

curl http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"comptech-gemma-bangla","messages":[{"role":"user","content":"বাংলাদেশের রাজধানী কোথায়?"}]}'
```

The FP8 checkpoint is about 33 GB, so it needs a GPU with more than about 36 GB of memory for weights plus KV cache.
On a smaller GPU, use tensor parallelism across two GPUs (`--tensor-parallel-size 2`) or a smaller quantised copy.

## 7. Evaluation

OCR metric (grapheme-cluster error rate, CER, WER, conjunct recall):

```bash
. .venv/bin/activate
python3 eval/test_gcer.py
python3 eval/score_jsonl.py predictions.jsonl scores.json
```

Run a model over a line test set with the Transformers client (`scripts/run_ocr_hf.py`) or against a vLLM server
(`scripts/run_ocr_vllm.py`). Both read `TESTSET`, `OUT`, `MODEL_DIR` / server URL from the environment; see the top of each file.

```bash
TESTSET=$DATA_ROOT/hwtestset KIND=line OUT=$DATA_ROOT/results/my-run.jsonl \
  MODEL_DIR=$MODELS_DIR/comptech-paddleocr-bangla python3 scripts/run_ocr_hf.py
python3 eval/hw_score.py $DATA_ROOT/results/my-run.jsonl $DATA_ROOT/results/my-run.score.json   # handwriting normalisation
```

Compare fine-tune candidates on all v2 test sets with `finetune/v2/score_v2.py` (reads prediction jsonl named `<tag>-<set>.jsonl`).

Page-level scoring through the running scan service:

```bash
OCR_URL=http://127.0.0.1:8080 python3 scan-service/eval/run_pages.py
```

LLM evaluation (needs the benchmark files cached by `llm-eval/scripts/make_prompts.py`, and a running vLLM server):

```bash
SERVED=comptech-gemma-bangla MODEL_NAME=gemma-bangla BASE=http://127.0.0.1:8001 \
  OUTDIR=$DATA_ROOT/llm-eval/gen/gemma-bangla python3 llm-eval/scripts/eval_llm.py
python3 llm-eval/scripts/judge_llm.py
python3 llm-eval/scripts/aggregate.py
```

Recorded results are summarised in `results/`.

## 8. Fine-tuning

### OCR (PaddleOCR-VL, ERNIEKit)

```bash
. .venv/bin/activate
pip install "paddlepaddle-gpu==3.2.0" -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
git clone --depth 1 --branch release/v1.5 https://github.com/PaddlePaddle/ERNIE.git ~/ERNIE
pip install -r ~/ERNIE/requirements/gpu/requirements.txt && pip install -e ~/ERNIE
pip install tensorboard opencv-python-headless 'numpy==1.26.4'

# data: either use the prepared sets in data/, or rebuild them
python3 finetune/build_bnht_rd_sft.py
python3 finetune/v2/build_bps_lines.py train
python3 finetune/v2/build_printed_lines.py
python3 finetune/v2/build_faint_aug.py
python3 finetune/v2/build_form_lines.py
python3 finetune/v2/assemble.py
```

ERNIEKit resolves image paths relative to the working directory. The v2 jsonl files refer to paths such as
`bnhtrd/lines/...`, which are relative to `data/train`. So train from `data/train`:

```bash
cp $DATA_ROOT/train/ernie/sft_train_v2.ernie.jsonl $DATA_ROOT/train/ernie/sft_val_v2.ernie.jsonl $DATA_ROOT/train/
cd $DATA_ROOT/train
CUDA_VISIBLE_DEVICES=0,1 erniekit train ~/comptech-bengali-ai/finetune/v2/configs/sft_v2_2gpu.yaml \
  model_name_or_path=$MODELS_DIR/comptech-paddleocr-bangla convert_from_hf=True
```

The v1 recipe is `finetune/sft_config.example.yaml` with `finetune/ft-entrypoint.sh`.
After training, copy the tokenizer/processor files from the base snapshot next to the trained `*.safetensors`
so Transformers and vLLM can load the result (copy
`tokenizer*, `*processor*`, `chat_template.jinja` and the `*_paddleocr_vl.py` files from the base model directory).

The next planned OCR training uses corrected labels from the labelling pack in `data/private/labelpack/`.

### Gemma (LoRA)

```bash
. .venv/bin/activate
pip install -U torch transformers peft trl bitsandbytes accelerate datasets

BASE_DIR=$MODELS_DIR/gemma-4-31B-it DATA=$DATA_ROOT/llm/train.jsonl VAL=$DATA_ROOT/llm/val.jsonl \
  OUTDIR=$PWD/outputs/gemma-lora torchrun --nproc_per_node=2 gemma-ft/scripts/train_lora.py

# merge the adapter and export FP8
BASE_DIR=$MODELS_DIR/gemma-4-31B-it ADAPTER=$PWD/outputs/gemma-lora/adapter \
  MERGED=$PWD/outputs/gemma-bangla-bf16 FP8DIR=$PWD/outputs/gemma-bangla-fp8 \
  python3 gemma-ft/scripts/merge_quant.py
```

Check the package versions named in the script headers before a long run.

## 9. Sharing GPUs between servers

- `CUDA_VISIBLE_DEVICES=0` (or `1`) picks the GPU for a process.
- `nvidia-smi` shows what is using each GPU. Leave GPUs that other workloads use alone.
- Long jobs: run them in `tmux` and log to a file, e.g. `... 2>&1 | tee outputs/run.log`.
