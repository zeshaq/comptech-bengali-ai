# PaddleOCR-VL-1.6-Bangla handwriting fine-tune — results (Asia/Dhaka)

Prepared 5 Dec 2026. The fine-tune and both held-out evals are done. Handwriting metrics are from `eval/hw_score.py` (NFC + quote/punctuation normalisation) on the same 2,372-image BN-HTRd test split as the bake-off. Printed metrics use the same 1,344-line juktakkhor test pages as the printed bake-off. 

## Headline

Fine-tuning on BN-HTRd **train lines only** cuts handwritten grapheme error from **29.93% to 5.94%** and raises conjunct (juktakkhor) recall from **54.77% to 89.24%**. There is a small regression on printed text (GER **0.68% → 2.03%**, conjunct recall **98.17% → 96.20%**). The model is published as [zeshaq/comptech-paddleocr-bangla](https://huggingface.co/zeshaq/comptech-paddleocr-bangla) (version 1.0).

**Caveat:** 65 writers appear in both the train and test pages (page-level hold-out, not writer-level). Accuracy on writers the model has never seen is likely lower than the figures below.

## Before / after — handwriting (n = 2,372)

| Engine | CER % | GER % | WER % | Conjunct recall % | reph | ya-phala | ra-phala | other-2c | 3+consonant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PaddleOCR-VL-1.6-Bangla (base) | 27.61 | 29.93 | 46.88 | 54.77 | 55.0 | 60.5 | 52.4 | 53.8 | 50.0 |
| **PaddleOCR-VL-1.6-Bangla-HW-ft** | **5.07** | **5.94** | **12.94** | **89.24** | 88.3 | 93.1 | 89.3 | 88.4 | 84.6 |

Gains are large in every conjunct class. The weakest class is still **3+consonant** (50.0% → 84.6%). Ya-phala is the strongest (60.5% → 93.1%).

## Lines vs words (handwriting)

Training was stage 1 only: 12,008 line images (plus 608 validation lines from train pages). Isolated word crops were not used.

| Split | n | Base CER / GER / WER / conj % | Fine-tune CER / GER / WER / conj % |
|---|---:|---|---|
| Lines | 955 | 28.52 / 30.00 / 47.70 / 51.66 | **4.67 / 5.35 / 11.78 / 90.23** |
| Words | 1,417 | 23.81 / 29.53 / 43.19 / 60.41 | **6.72 / 9.11 / 18.14 / 87.45** |

The base model was slightly stronger on isolated words than on lines. After the line-only fine-tune the pattern reverses: lines are clearly better (GER 5.35% vs 9.11% on words). Line conjunct recall reaches 90.23% (reph 89.2, ya-phala 94.3, ra-phala 90.6, other-2c 89.5, 3+consonant 84.1). Word conjunct recall is 87.45% (reph 87.3, ya-phala 91.5, ra-phala 87.4, other-2c 85.2, 3+consonant 85.1).

## Printed regression (n = 1,344 lines)

Same printed juktakkhor line set as the earlier bake-off.

| Engine | CER % | GER % | WER % | Conjunct recall % | reph | ya-phala | ra-phala | other-2c | 3+consonant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PaddleOCR-VL-1.6-Bangla (base) | 0.60 | 0.68 | 1.83 | 98.17 | 95.5 | 100.0 | 99.2 | 97.8 | 100.0 |
| PaddleOCR-VL-1.6-Bangla-HW-ft | 1.65 | 2.03 | 5.98 | 96.20 | 98.7 | 99.0 | 98.8 | 93.0 | 100.0 |

The regression is real but modest: +1.35 GER points, −1.97 conjunct-recall points. Reph actually improves (95.5% → 98.7%) and 3+consonant stays at 100%. The drop is concentrated in **other-2c** (97.8% → 93.0%), especially ল্লা (8 → 19 misses). Clean vs mildly degraded lines both regress (GER 0.93% → 2.25% clean; 0.43% → 1.82% degraded). For printed documents, the base model remains the better choice unless a single mixed engine is required.

## Training details

- **Base:** `hasanmdsadadul/PaddleOCR-VL-1.6-Bangla` (itself from PaddlePaddle/PaddleOCR-VL-1.6), prompt `OCR:`.
- **Recipe:** official ERNIEKit `release/v1.5` PaddleOCR-VL full SFT, packing 4, gradient accumulation 8, learning rate 5e-6 cosine, bf16, 3 epochs.
- **Data:** BN-HTRd line images, **12,008 train + 608 val**. The 75 held-out bake-off test pages were excluded; leakage was checked by page id, file name and image hash (0 leaks).
- **Hardware:** 2 GPUs.
- **Run:** **564 steps**, Mean train loss **0.44** (0.4376). Final step-564 loss 0.3749.
- HF export: 1.8G safetensors + tokenizer/config (LlamaTokenizer sidecars taken from the base Bangla snapshot so Transformers 4.57 can load it).

## Top remaining misses

Handwriting, all 2,372 images (fine-tune vs base count in parentheses):

- প্র 13 (was 83), ক্র 8 (24), ক্ষ 8 (27), স্থ 7, র্ক 5, ন্ড 5, র্কে 5, ত্র 5, ম্প 5, খ্যা 5, ব্রি 5, স্ত্রী 5, ন্ত্রা 4, ণ্ড 4, ক্ত 4 (23)

প্র is still the most frequent miss, but the count fell sharply. The old heavy misses ন্য (40) and র্ঘ (33) are no longer in the top 15.

Printed, after fine-tune: ল্লা 19 (was 8), ন্না 8, ন্তে 7, ক্ব 5, ক্বি 4, স্তা 4, ম্মা 3.

## Licence

- **Weights: CC-BY-SA-4.0**, inherited share-alike from `hasanmdsadadul/PaddleOCR-VL-1.6-Bangla` / PaddlePaddle/PaddleOCR-VL-1.6. Anyone who receives these weights must get them under the same licence, with attribution and a note of the changes.
- **Training data: BN-HTRd**, CC-BY-4.0, Mendeley Data, doi:10.17632/743k6dm543. Attribution to the BN-HTRd authors is required.
- Internal use is fine either way. If the fine-tuned model is given to customers, it has to go out under CC-BY-SA-4.0.

## Score files

- Handwriting fine-tune: `results/handwriting/hw-paddleocr-vl-bangla-hw-ft.score.json`
- Printed fine-tune: `results/handwriting/printed-paddleocr-vl-bangla-hw-ft.score.json`
- Handwriting baseline: `results/handwriting/hw-paddleocr-vl-bangla.score.json`
- Printed baseline: `results/gpu/paddleocr-vl-bangla.score.json`
