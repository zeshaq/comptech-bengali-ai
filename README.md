# Comptech Bengali AI

Open-source pipeline code for **Bangla OCR** (printed and handwritten, with a focus on juktakkhor / conjuncts), **Bangla LLM evaluation and fine-tuning**, and speech work, from [Comptech Network Systems](https://zeteq.com).

This repository contains scripts, a scan service, evaluation tools and example deployment manifests. **Model weights are published separately** on Hugging Face; datasets are used from their official sources and are not vendored here.

See the [Bengali AI roadmap](docs/ROADMAP.md) for goals and milestones,
and the [GPU results](results/README.md) for offline comparisons.
Before reusing prepared handwriting data, read the
[BN-HTRd source-page audit](results/BN-CROP-AUDIT.md). The
[Reader and Gateway drill](results/reader-gateway.md) records live integration blockers.

## Models

- OCR: [zeshaq/comptech-paddleocr-bangla](https://huggingface.co/zeshaq/comptech-paddleocr-bangla) — a fine-tune of PaddleOCR-VL-1.6-Bangla for Bangla handwriting (base and fine-tune weights: CC BY-SA 4.0).
- LLM: [zeshaq/comptech-gemma-bangla](https://huggingface.co/zeshaq/comptech-gemma-bangla) — a Bangladeshi Bangla fine-tune of Gemma 4 (Apache 2.0).

## Datasets and licences

See [zeteq.com/datasets](https://zeteq.com/datasets/) for official links, licences and how each source was used. In brief:

| Dataset | Licence | Use in this project |
|---|---|---|
| [BN-HTRd](https://doi.org/10.17632/743k6dm543.4) | CC BY 4.0 | OCR train and test (page-level hold-out; some writers appear in both splits) |
| [BanglaWriting](https://doi.org/10.17632/r43wkvdk4w.1) | **CC BY-NC 3.0** | **Evaluation only** — do not use for training or commercial model releases |
| [BPS2025](https://doi.org/10.17632/mt6jfkxprj.3) | CC BY 4.0 | Letter/digit experiments and an unseen-writer test |
| [Bongabdo](https://archive.ics.uci.edu/dataset/894) | CC BY 4.0 | Full handwritten pages with transcriptions; planned for OCR training and page-level testing |
| [Bangla Handwritten Dolil](https://data.mendeley.com/datasets/yk3c3xy9vm) | CC BY 4.0 | Handwritten land-deed (dolil) pages; planned for OCR training on legal documents |
| [PromitoLipi](https://doi.org/10.17632/fnw59h7y89.2) | CC BY 4.0 | Handwritten images with XML labels; planned for OCR training |
| [BanglaLekha-Isolated](https://doi.org/10.17632/hf6sf8zrkc.2) | CC BY 4.0 | Isolated characters, digits and conjuncts; planned for character-level and conjunct experiments |
| [Dataset for Bangla Text Detection and Recognition](https://doi.org/10.17632/n57phs3k4t.1) | CC BY 4.0 | 1,166 scanned pages from 45 printed Bangla books with a line-by-line transcript for each; planned as the first real-scan test of the printed reader. Evaluation only until its book sources are reviewed |
| [BengaliPrintDB](https://doi.org/10.17632/5d9dtxkpmw.1) | CC BY 4.0 | 450 scanned pages from nine printed Bengali books, without transcripts; not usable for scoring |
| Printed juktakkhor set | Own rendered lines (fonts under SIL OFL or GPL; see `eval/fonts/FONT-LICENCES.md`) | Printed OCR evaluation and synthetic printed training lines |
| Aya Dataset (Bengali), Bangla-Instruct | Apache 2.0, MIT | LLM training |
| Belebele, Global-MMLU, MMMLU, IndicQA, Bangla MMLU | See the datasets page | LLM benchmarks (Bangla MMLU / `hishab/bangla-mmlu` does not state a licence on its card) |

Download those datasets yourself from the official pages. Do not commit dataset files, page images, transcripts or model weights to this repo.

## Repository layout

```
scan-service/   FastAPI OCR service: page/PDF input, line segmenter v3 (default)
                and v5 (opt-in, better on tables and dark borders), confidence
                flags and a simple web UI
eval/           gcer.py (grapheme-cluster error rate, CER, WER, conjunct recall),
                test-set builders, scoring helpers, seed words and print fonts
scripts/        OCR clients for a local vLLM or Transformers server, plus a
                PaddleOCR-VL modelling overlay
finetune/       Prepare BN-HTRd / BPS / printed line data and run an ERNIEKit
                SFT of PaddleOCR-VL
llm-eval/       Bangla LLM bake-off: public benchmarks plus Dhaka-Bangla probes
gemma-ft/       Data prep, LoRA fine-tune and evaluation for the Gemma Bangla model
deploy/         Example Kubernetes manifests (placeholders, no cluster specifics)
results/        Metric tables from the evaluations
docs/           Local GPU server setup
```

Speech (TTS / ASR) is part of the same project but has no scripts in this tree yet.

## Scan service

The service talks to a vLLM server that loads `comptech-paddleocr-bangla`. Default segmentation is **v3**; pass `seg=v5` for tables and dark page borders. Lines can be flagged as `low_confidence`, `empty`, `truncated`, `repetition` or `no_bangla`.

On a machine with a GPU and vLLM installed:

```bash
# 1. Download weights (or set MODEL_PATH to a local snapshot)
export MODEL_PATH=./models/comptech-paddleocr-bangla
huggingface-cli download zeshaq/comptech-paddleocr-bangla --local-dir "$MODEL_PATH"

# 2. Serve the model (listens on 127.0.0.1:8000)
bash scan-service/app/start-vllm.sh

# 3. In another shell, install the app dependencies and start the API
pip install -r requirements.txt
cd scan-service/app
# optional basic auth: export AUTH_USER=... AUTH_PASS=...
python3 -m uvicorn app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080`, or:

```bash
curl -F file=@page.jpg http://127.0.0.1:8080/api/ocr
# mode=lines (default) | crop | page
# seg=v3 (default) | v5
# prep=v3 (default) | pad | wb | wbpad
```

A Kubernetes example is in `deploy/bangla-ocr.yaml`. Copy it, set the container image and `MODEL_PATH` (or run `fetch-model.sh` with `MODEL_ID` / `MODEL_ARCHIVE_URL`), and create a Secret for basic auth if you want it. `scan-service/redeploy.sh` rebuilds the app ConfigMap from `scan-service/app/`.

## Evaluation (`gcer.py`)

Grapheme-cluster error rate (GER) treats a Bangla akshara as one unit, alongside character error rate, word error rate and conjunct recall (reph, ya-phala, ra-phala, other two-consonant clusters, three-or-more).

```bash
python3 eval/gcer.py reference.txt hypothesis.txt
python3 eval/gcer.py --jsonl pairs.jsonl          # each line: {"id","ref","hyp"}
python3 eval/test_gcer.py
python3 eval/score_jsonl.py predictions.jsonl scores.json
```

To build a **printed** juktakkhor line/page set from the bundled seed words and fonts (Pillow should be built with raqm for correct Bengali shaping):

```bash
python3 eval/build_testset.py --out data/printed-testset
```

To build a **handwritten** test set from a local copy of BN-HTRd (CC BY 4.0), download the official archive, then:

```bash
export DATA_ROOT=./data
# place the BN-HTRd Dataset folder at data/BN-HTRd/Dataset
python3 eval/build_hw_testset.py
```

`eval/test_split_page_ids.txt` is the held-out page list used by the builders. Score a running scan service with `scan-service/eval/run_pages.py` (`OCR_URL`, optional `OCR_USER` / `OCR_PASS`).

## OCR fine-tune

1. Download BN-HTRd and point `--root` at its `Dataset` directory.
2. Build ERNIEKit (and optional Axolotl) jsonl, excluding the held-out page ids:

```bash
python3 finetune/build_bnht_rd_sft.py \
  --root data/BN-HTRd/Dataset \
  --test-ids eval/test_split_page_ids.txt \
  --out data/finetune
```

3. Optional extra line sets (BPS2025, printed lines, faint augmentation) live under `finetune/v2/`. Set `DATA_ROOT` so those scripts read and write under `./data`. **BanglaWriting is evaluation-only** (`finetune/v2/build_bw_test.py`).
4. Train with official [ERNIEKit PaddleOCR-VL SFT](https://github.com/PaddlePaddle/ERNIE/blob/release/v1.5/docs/paddleocr_vl_sft.md). `finetune/sft_config.example.yaml` and `finetune/ft-entrypoint.sh` are starting points — set `MODEL_PATH`, `SFT_CONFIG` and `DATA_DIR`.

The resulting weights inherit **CC BY-SA 4.0** from the base model and should credit BN-HTRd (CC BY 4.0).

## LLM evaluation and Gemma fine-tune

```bash
# Bake-off helpers (Belebele, Global-MMLU, MMMLU, IndicQA, Bangla MMLU, plus custom probes)
export MODEL_PATH=./models/some-bangla-llm
export OUT=./data/llm-eval
python3 llm-eval/scripts/eval_llm.py
python3 llm-eval/scripts/judge_llm.py
python3 llm-eval/scripts/aggregate.py
```

Custom Dhaka-Bangla probes are in `llm-eval/scripts/custom_prompts.json`. Data-prep, LoRA training and generation scripts for the Gemma fine-tune are under `gemma-ft/scripts/` (`train_lora.py`, `gen_synth.py`, `box/` filters). Point `DATA_ROOT` at your local jsonl; do not commit that data.

## Data paths

Scripts read optional `DATA_ROOT` (default: `./data` at the repo root) for datasets and outputs. They never assume a private machine layout.

## Running on local GPU servers

See [docs/LOCAL-SETUP.md](docs/LOCAL-SETUP.md) for running the scan service, evaluations and fine-tunes
on plain Linux GPU servers over SSH, without Kubernetes.

## Results

Metric tables are in [results/](results/README.md).

## Licence

Code in this repository is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Zahid Eshaque / Comptech Network Systems.

Font files under `eval/fonts/` keep their own licences (SIL OFL or GNU GPL; see `eval/fonts/FONT-LICENCES.md`). Upstream model and dataset licences apply to weights and data you download yourself.
