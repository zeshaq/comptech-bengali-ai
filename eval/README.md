# Evaluation tools

- `gcer.py` — grapheme-cluster error rate, CER, WER and conjunct (juktakkhor) recall. Stdlib only.
- `test_gcer.py` — unit checks for the segmenter and metric.
- `score_jsonl.py`, `hw_score.py` — score OCR jsonl (`ref` / `hyp`) with optional handwriting normalisation.
- `build_testset.py`, `render_testset.py` — printed juktakkhor lines and pages from `conjunct_seed_words.tsv` and `fonts/`.
- `build_hw_testset.py` — handwritten test set from a local BN-HTRd tree (CC BY 4.0). Uses `test_split_page_ids.txt`.
- `cpu_baseline.py`, `hw_tesseract.py` — Tesseract / EasyOCR baselines. Point `TESSDATA_BEST` at a local `ben` traineddata directory (not included).
- `audit_seed_words.py`, `suspect_seed_words.md` — review helpers for the seed-word list.

Fonts and their licences are in `fonts/`. Siyam Rupali is GPL; the others are SIL OFL.

[Offline PaddleOCR benchmark](../docs/OCR-BENCH.md) covers verified snapshot
loading, batch timings, reproducible synthetic line sets and text-free controls.
