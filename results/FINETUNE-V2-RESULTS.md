# PaddleOCR-VL-1.6-Bangla handwriting fine-tune v2 / v2b / v2c: results

December 2026. Line-level metrics from `gcer.py` (via `finetune/v2/score_v2.py`). Hallucination = share of lines whose non-empty output shares less than 30% of characters with the truth.

**Decision: no candidate passed the deploy rule, so v1 stays the published model** ([zeshaq/comptech-paddleocr-bangla](https://huggingface.co/zeshaq/comptech-paddleocr-bangla) 1.0). The rule was: at least as good as v1 on real documents round 2, and less invented text across the 170 real lines.

| Test set (GER %, lower is better) | n | base | **v1 (published, 1.0)** | v2 | v2b | v2c |
|---|---:|---:|---:|---:|---:|---:|
| BanglaWriting, unseen writers | 1032 | 35.52 | 12.59 | **10.66** | 11.87 | 11.28 |
| BPS2025 synthetic lines, unseen writers | 500 | 76.53 | 87.41 | **2.66** | 2.67 | 2.92 |
| ├ digits only | 222 | 69.31 | 104.06 | 1.59 | **1.44** | 1.74 |
| BN-HTRd test lines | 955 | 30.00 | 5.35 | **4.99** | 6.44 | 5.16 |
| Printed juktakkhor | 1344 | 0.68 | 2.03 | 0.93 | **0.71** | 0.84 |
| Real documents, round 1 | 46 | 75.85 | 37.78 | **35.65** | 46.45 | 40.48 |
| Real documents, round 2 | 124 | 25.76 | **7.51** | 10.94 | 13.73 | 13.21 |
| ├ typed pages | 29 | 12.92 | **1.42** | 7.09 | 5.45 | 5.83 |
| ├ clean handwriting | 48 | 33.94 | **6.62** | 7.67 | 9.93 | 7.75 |
| ├ hard handwriting | 29 | 23.81 | **18.86** | 19.78 | 35.71 | 34.98 |
| **All 170 real lines** | 170 | 34.20 | **12.61** | 15.10 | 19.24 | 17.81 |
| **Hallucination, 170 real lines** | 170 | 5.88% (10) | **2.94% (5)** | 4.12% (7) | 5.88% (10) | 4.71% (8) |

## Training mixes

- **v2**: initialised from v1; ERNIEKit `release/v1.5` full SFT, packing 4, gradient accumulation 8, lr 5e-6 cosine, bf16, 657 steps (2 epochs). 21,006 lines: BN-HTRd train 12,008 + BPS2025 synthetic 3,498 + printed synthetic 3,000 (7 fonts, 35% numbers/dates; lines containing any printed-test word were dropped) + 2,500 faint/blurred BN-HTRd copies. Validation: 608 BN-HTRd lines.
- **v2b**: initialised from the base model, 17,998 lines (BN-HTRd cut to 7,000, plus 1,500 faint, 3,498 BPS2025, 3,000 printed, 3,000 new short printed form-field lines), 703 steps (2.5 epochs). Best on printed and digits, worst on real handwriting.
- **v2c**: v2 weights plus a 125-step top-up (lr 3e-6) on 8,000 lines heavy in form lines. Typed pages improve over v2 (7.09 → 5.83) but stay far from v1 (1.42), and hard handwriting gets worse.

Mixes are assembled by `finetune/v2/assemble.py` and `finetune/v2/assemble_v2bc.py`; configs are in `finetune/v2/configs/`.

## Readout

- v2 fixes Bangla digits (v1 92.8% hallucination on digit lines → 0%) and removes most of v1's printed regression (2.03 → 0.93 GER).
- On unseen writers v2 is better (BanglaWriting 12.59 → 10.66). BanglaWriting is a much easier test than the real documents.
- The synthetic print, form-field and digit data clearly fixes digits and print, but every mix that adds it loses some accuracy on real handwritten and typed pages and invents text slightly more often. The remaining risk is invented sentences on short isolated lines.
- The 170 real lines are a small sample (5 vs 7 hallucinations), but no candidate is ahead. The best next lever is real labelled pages of the target document types, not more synthetic data.
- BanglaWriting (CC BY-NC 3.0) was used for evaluation only. If v2 weights are ever released they inherit CC BY-SA 4.0 from the base model.
