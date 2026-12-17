# Handwritten juktakkhor OCR bake-off — results (Asia/Dhaka)

Prepared 4 Dec 2026. Metrics from `eval/hw_score.py` (NFC + quote/punctuation normalisation, HTML stripped) on the held-out BN-HTRd test split. 

## Test set

- Source: public Mendeley **BN-HTRd** (`doi:10.17632/743k6dm543`), **CC-BY-4.0**.
- **75 held-out test page ids** from the `Reza2kn/bangla-ocr-double-benchmark` split (`eval/test_split_page_ids.txt`). None of these pages were used to train or tune the engines in this round.
- Images: **2,372** (955 lines + 1,417 words) from those 75 pages, after dropping Latin-heavy or empty references.
- Line slices: 455 conjunct-rich (≥3 conjuncts) + 500 random.
- Word slices: 1,017 with at least one conjunct (stratified by class) + 400 with none.
- Conjunct clusters in the set: other-2c 1,529; reph 591; ra-phala 675; ya-phala 655; 3+consonant 156.
- This is **page-image handwriting** (forms/letters), not cheques or NID cards. No public cheque/NID set was used.

## Overall (n = 2,372)

| Engine | CER % | GER % | WER % | Conjunct recall % | reph | ya-phala | ra-phala | other-2c | 3+consonant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PaddleOCR-VL-1.6-Bangla** | **27.61** | **29.93** | **46.88** | **54.77** | 55.0 | 60.5 | 52.4 | 53.8 | 50.0 |
| Gemma 4 26B-A4B IT FP8 (Red Hat) | 48.86 | 53.23 | 73.92 | 46.62 | 42.6 | 47.2 | 54.8 | 46.2 | 28.2 |
| Tesseract 5.5 `ben` (tessdata_best) | 74.94 | 86.20 | 121.36 | 7.27 | 8.0 | 12.4 | 7.4 | 5.4 | 1.3 |
| Chandra OCR 2 (Bengali-prompt retry) | 215.66 | 323.91 | 271.58 | 21.55 | 22.0 | 18.3 | 26.5 | 21.7 | 10.3 |

**Winner: PaddleOCR-VL-1.6-Bangla.** It is the only engine with usable handwriting accuracy, and it is only 0.9B (CC-BY-SA-4.0, commercial use OK with share-alike). Even so, ~30% grapheme error and ~55% conjunct recall are not good enough for forms, letters, cheques or NID. A fine-tune on the BN-HTRd **train** split is the next step (plan below; not launched).

For context, the same Paddle model on printed juktakkhor lines was GER **0.68%** / conjunct recall **98.2%**. The handwriting domain gap is large.

## Lines vs words

| Engine | lines (n=955) CER / GER / conj | words (n=1,417) CER / GER / conj |
|---|---|---|
| PaddleOCR-VL-Bangla | 28.52 / 30.00 / 51.66 | **23.81 / 29.53 / 60.41** |
| Gemma 4 26B-A4B FP8 | 49.06 / 51.24 / 53.77 | 48.03 / 63.94 / 33.67 |
| Tesseract best | 75.45 / 85.19 / 7.10 | 72.81 / 91.65 / 7.56 |
| Chandra OCR 2 | 84.42 / 94.92 / 29.62 | 765 / 1560 / 6.94 (unusable) |

Paddle is stronger on isolated words than on lines. Gemma’s line conjunct recall (53.8%) is close to Paddle’s (51.7%), but Gemma’s CER/GER are much worse because it often pastes neighbouring text, repeats a phrase, or mixes in a non-Bengali word (e.g. Devanagari परन्तु). Weakest class for every engine is **3+consonant**.

Top missed conjuncts (all slices):

- Paddle: প্র (83), ন্য (40), র্ঘ (33), ক্ষ (27), ন্ত (26), ব্য (25), প্রা (25), ক্র (24)
- Gemma: প্র (67), ন্ত (41), ক্ত (38), ন্য (35), ক্ষে (34), র্ঘ (34), চ্ছে (33), স্থা (31)
- Tesseract: প্র (217) and almost every frequent cluster
- Chandra: same frequent clusters, plus over-generated text that the scorer cannot align

## Notes on Chandra OCR 2

The first run (default document prompt) hallucinated Gurmukhi, Devanagari and Latin on the first ~160 images and was stopped. The retry used an explicit “handwritten Bengali, transcribe conjuncts” prompt and wrote Bengali in Chandra’s HTML (and sometimes JSON layout dumps). After HTML stripping, line GER is still 95%, and word images often produced long invented passages or raw JSON, which is why word CER exceeds 700%. Licence is modified OpenRAIL-M (free only under US$2M revenue/funding). Not a candidate for this channel.

## Licences (commercial)

- PaddleOCR-VL-1.6-Bangla: **CC-BY-SA-4.0** — OK if the fine-tune is shared alike.
- Gemma 4 26B-A4B FP8 (`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`): **Apache-2.0**, Red Hat-validated. Worse than Paddle here; useful as a general VLM baseline, not as the OCR engine.
- Tesseract: Apache-2.0, but unusable on this handwriting (~75% CER).
- Chandra OCR 2: not freely usable for a typical commercial deployment.

## Takeaways

1. **Use Paddle as the printed-and-handwritten baseline**, but do not deploy it on handwriting as-is.
2. **A fine-tune is needed**, on the BN-HTRd **train** split only (exclude the 75 held-out test pages). Train data is CC-BY-4.0. Line images first (~12,671 non-test lines); word crops are optional stage 2.
3. Tesseract and Chandra are not competitive on this set. Gemma 4 is a distant second: readable Bengali, but twice Paddle’s error rate, and weak on 3+consonant and on words.
4. Real scanned forms, cheques or NID pages would be a better production test than BN-HTRd alone.

The fine-tune that followed is reported in [FINETUNE-V1-RESULTS.md](FINETUNE-V1-RESULTS.md); scripts are in `finetune/`.
