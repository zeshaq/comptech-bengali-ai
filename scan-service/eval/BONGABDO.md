# Frozen Bongabdo page comparison

Compare the original Comptech handwriting v1 to the mixed development
adapter (`c648c552`). This separate check of full pages follows training.
Exclude all pages, references and predictions from training, prompt design,
model selection and segmentation tuning. No Reader release decision will
use this result alone.

Use all 111 images, all 111 matching transcripts and the 49 distinct writer
names in the metadata as resampling groups. Verify the local release against
the published [Bongabdo dataset](https://archive.ics.uci.edu/dataset/894/bongabdo)
by Ayanabha Ghosh, 2023, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The outer UCI zip SHA-256 was
`d83a8ecc6b18b75e62d3dd5e84579b09b269bb0c1ea1a930882b9407632b926f`.
The script pins the unpacked file hashes. Only the images change, through
automatic segmentation and PNG re-encoding. Keep source files, names,
transcripts, emitted crops and predictions outside Git.

Run the unmodified v3 and opt-in v5 segmenters from `bb6b37f` independently
on each scan. Deduplicate byte-identical crops for inference only. Preserve
every occurrence and the original sequence per page and method. Use the
same anonymous crops in the same order and the pinned PaddleOCR runner
with batch 8, BF16, greedy `OCR:`, dynamic cache and a 256-token cap.
No reading correction or postprocessing by an LLM. Keep the local mapping
and references off the GPU host.

Join answers with a space in detection order and apply only `gcer.norm` to
each page and reference. Compute pooled Levenshtein code point, grapheme
and whitespace-delimited word error rates. Include pages with no detections
and every empty or truncated response. Count each page once, including
different handwriting of repeated texts. Report paired changes in pooled
grapheme error in percentage points with a descriptive percentile interval
over 2,000 writer-group resamples. Writer names need not identify distinct
individuals. Labels are page-level, so an empty crop cannot be classified
as correct rejection or lost text. Missed, extra and duplicated ink cannot
be counted from these transcripts. The synthetic layout diagnostics have
geometry for that purpose.

From the source root using the layout environment, run the following with
a new output path on private storage.

```sh
umask 077
python3 -B scan-service/eval/bongabdo.py "$BONGABDO" "$TRIAL"
```

The Python 3.12, OpenCV 5.1.0 and NumPy 2.5.5 build produced 1,752 unique
PNG crops. The manifest and the separate page mapping are pinned in
[bongabdo.py](bongabdo.py). Use only `$TRIAL/crops` for inference. Follow
the [adapter evaluation instructions](../../finetune/ocr_adapter/README.md)
for stock v1 and mixed v1. Score both completed runs together on the
machine with the reference data. A crop earns one prediction. If two
methods use the same crop, or one method emits it twice, every occurrence
contributes to the appropriate page.

```sh
python3 -B scan-service/eval/bongabdo.py "$BONGABDO" "$TRIAL" --score "$V1_RUN" "$MIXED_RUN"
python3 -B -m unittest discover -s scan-service -p test_bongabdo.py
```

See [the measured page results](../../results/BONGABDO-PAGES.md), including
the additional page counts and concentration of edits on the capped page.
