# Juktakkhor OCR bake-off — results (Asia/Dhaka)

Prepared 4 Dec 2026. Metrics from `gcer.py` after NFC + whitespace + danda normalisation.

## Test-set stats

- 96 seed texts × 7 fonts × clean+degraded
- Images: **1526** (1344 line images, 182 pages); 64 MiB on disk
- Fonts (see `eval/fonts/FONT-LICENCES.md`): Kalpurush, SolaimanLipi, SiyamRupali, NotoSansBengali, NotoSerifBengali, HindSiliguri, LohitBengali
- Seed conjunct counts (unique texts): {'reph': 16, 'other-2c': 51, 'ya-phala': 14, 'ra-phala': 18, '3+consonant': 10}
- Real handwriting (BN-HTRd) is covered separately in [HANDWRITING-RESULTS.md](HANDWRITING-RESULTS.md).
- Seed-word flags: `eval/suspect_seed_words.md` (**17** convention/spelling flags, **0** auto-class mismatches).

## CPU baselines (all 1,526 images)

| Engine | CER % | GER (grapheme) % | WER % | Conjunct recall % | reph | ya-phala | ra-phala | other-2c | 3+consonant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesseract 5.5 `ben` (fast) | 10.46 | 11.87 | 16.49 | 87.63 | 93.1 | 91.0 | 84.1 | 88.8 | 73.2 |
| Tesseract 5.5 `ben` (tessdata_best) | 1.95 | 2.61 | 7.92 | 94.57 | 95.6 | 99.8 | 94.8 | 95.9 | 76.4 |
| EasyOCR `bn` (CPU) | 10.95 | 12.43 | 26.71 | 77.03 | 55.4 | 90.8 | 81.7 | 81.0 | 60.7 |

**Winner on CPU: Tesseract `tessdata_best`.** EasyOCR is slightly behind even the fast tessdata model on grapheme CER and lagging on reph (55%) and 3+consonant (61%). The weak class for every CPU engine is **3+consonant** (ক্ষ্ম, ন্ত্র, ষ্ট্র, স্থ্য, …). Mildly degraded images often score slightly *better* than razor-sharp clean renders.

### By slice (GER % / conjunct recall %)

| Engine | line_clean GER / conj | line_degraded | page_clean | page_degraded |
|---|---|---|---|---|
| Tesseract fast | 14.62 / 83.49 | 12.17 / 85.98 | 12.50 / 89.06 | 9.51 / 90.68 |
| Tesseract best | 4.07 / 91.74 | 2.94 / 94.76 | 2.50 / 94.33 | 1.72 / 96.86 |
| EasyOCR | 15.84 / 69.46 | 7.74 / 86.76 | 13.67 / 73.86 | 11.90 / 78.52 |


## GPU models (line images only, n=1344)

Run window 4 Dec 2026, Asia/Dhaka. Transformers 4.57.1 + official PaddleOCR-VL-1.6 `modeling_paddleocr_vl.py` overlay (Bangla fine-tune config/weights are identical to official 1.6; its bundled modeling file was incompatible with current RoPE / `create_causal_mask` APIs).

| Engine | CER % | GER (grapheme) % | WER % | Conjunct recall % | reph | ya-phala | ra-phala | other-2c | 3+consonant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PaddleOCR-VL-1.6-Bangla | 0.60 | 0.68 | 1.83 | 98.17 | 95.5 | 100.0 | 99.2 | 97.8 | 100.0 |
| Qwen3-VL-30B-A3B-Instruct-FP8 | 5.46 | 6.28 | 15.06 | 83.68 | 76.8 | 97.4 | 90.5 | 79.7 | 83.6 |

PaddleOCR-VL-Bangla is well ahead of the CPU winner (Tesseract tessdata_best, all 1526 images: GER 2.61 / conj 94.57; weak class 3+consonant 76.4). On this line set Paddle also gets **100%** on ya-phala and 3+consonant. Remaining misses are mostly reph / other-2c: ল্লা (8), র্ত (6), ক্বি (4), র্শি (3). Same pattern as CPU: mildly degraded lines score slightly better than clean (GER 0.43 vs 0.93).

Qwen3-VL-30B-A3B-Instruct-FP8 was run on the same 1,344 line images. It is well behind both Paddle and even Tesseract tessdata_best on the line slices (Qwen line_clean GER 7.41 / conj 81.00 vs Tesseract best 4.07 / 91.74). Weak classes are reph (76.8%) and other-2c (79.7%); top misses are ল্লা (27), ক্ষ (24), র্ম (17), র্ত / ঙ্ক / ক্বি (14 each). Ya-phala is relatively strong (97.4%). As with the others, mildly degraded lines score better than clean (GER 5.16 vs 7.41).

Chandra OCR 2 and Gemma 4 26B-A4B FP8 were not run on the printed set in this round.
