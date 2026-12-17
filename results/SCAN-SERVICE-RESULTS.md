# Scan service — page-level results

Page-level evaluation of the scan service (`scan-service/eval/run_pages.py`, lines mode). Pages are split into lines by the segmenter, each line is read by the OCR model, and the joined page text is scored with `gcer.py` (handwriting normalisation from `eval/hw_score.py`).

## Segmenters on public test pages

| Segmenter | BN-HTRd, 75 held-out pages, GER % | BN-HTRd CER % | Printed, 5 pages, GER % |
|---|---:|---:|---:|
| v3 (default) | 9.31 | 8.63 | 1.76 |
| v5 (opt-in, `seg=v5`) | **8.65** | 7.95 | 1.76 |

## Real documents (spot-check against ground truth, best-candidate line match)

| Set | v3 CER % | v5 CER % |
|---|---:|---:|
| Real documents, round 1 (46 lines, 9 pages) | 31.9 | **30.9** |
| Real documents, round 2 (129 lines) | **6.8** | 8.4 |
| Round 2 excluding table pages (118 lines) | **6.1** | 7.1 |
| Table page (5 ground-truth lines) | 100 (0 of 9 words) | **19.1 (9 of 9 words)** |
| Table page with a diagonal scribble (6 ground-truth lines) | **2.1** | 72.2 |

Ground-truth lines dropped by the segmenter on round 2: 5 with v3, 0 with v5.

**Decision:** v3 stays the default. v5 is better on BN-HTRd, round 1 and table pages, but about 1 point worse on round-2 non-table hard handwriting, and it regressed on the scribbled table. Use `seg=v5` for table or notebook pages and pages with dark borders.

What v5 adds: a dark page-border/shadow mask, tilt-tolerant table grid detection with per-cell lines (same-row cells joined with " | "), removal of sparse non-text strokes, a sliver/edge filter, and a valley splitter for merged lines.

## Earlier page-level runs (BN-HTRd, 75 held-out pages, lines mode)

| Run | Pages | CER % | GER % | WER % | Conjunct recall % |
|---|---:|---:|---:|---:|---:|
| Earlier service version | 75 | 13.70 | 14.45 | 20.79 | 85.06 |
| Fine-tune v2 candidate through the service | 75 | 7.74 | 8.32 | 14.89 | 87.24 |

See [FINETUNE-V2-RESULTS.md](FINETUNE-V2-RESULTS.md) for the line-level comparison of the fine-tune candidates.
