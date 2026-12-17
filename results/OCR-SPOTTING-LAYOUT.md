# Scan-service layout on the spotting development pages

## Frozen comparison · 17 December 2026

Use the [28 spotting pages and reference hashes](OCR-SPOTTING.md) from
`c56f251`. Keep the original 928 × 704 pixels. Run the unchanged
[v3](../scan-service/app/segment.py) and default
[v5](../scan-service/app/segment_v5.py) detectors on each page. Use their
original-frame polygons and their own ordered crops, including deskew
and any rule removal. No new padding, filtering, reordering or tuning.

Each crop occurrence has a separate opaque ID bound to page, method,
index, angle, geometry and PNG digest. Only the anonymous `inputs/`
directory goes to inference. The [scorer](../scan-service/eval/spotting_layout.py)
reconstructs the complete stage and verifies the files, both run manifests
and settings. Crop manifest SHA-256 is
`36e8e7975af769b47f8699885dfb7e96e085d8e4a201e4baab82413aedb74695`.

1. Use the [spotting matcher](../eval/spotting.py) on original polygons
   at IoU ≥ 0.5, one-to-one and independent of text. Count misses, extras,
   duplicates and order inversions. Also report [center coverage](../scan-service/eval/layout_trial.py).
   A merged grid row has one crop covering both cell centers.
2. Score all 120 lines. Exact requires a geometric match and uncapped
   [normalized](../eval/gcer.py) text equality, preserving digit script.
   Exact pages require all lines in order with no extras. Page GER pools
   edits across all 24 text pages over 1,842 reference graphemes, joining
   lines with spaces in detector order. Keep extra and capped text and
   charge all omissions. Report the four blank controls separately.
3. Use one L40S for both stock parents. Run ordinary `OCR:` in BF16,
   SDPA, seed 42, greedy, 256 tokens, batch one and one warmup. Count
   repeated byte-identical inputs whose raw output or token counters differ.
   Per-method usage sums warm processor, generation and decode time.
   It excludes detector and crop time, model loads and transfers between hosts.

## CPU observations

Both methods returned identical ordered polygons and PNG bytes on these
pages. Each found 84 of 120 lines, with 84 single-center matches outside
the grids and no order inversions among 156 comparable pairs. Both
returned zero regions on all four blanks.

On six 3 × 2 grids, both covered all 36 cell centers in 18 merged row
crops. No cell was tagged or matched. The [v5 table check](../scan-service/app/segment_v5.py#L259-L262)
found four horizontal and three vertical rule clusters on every grid.
It requires at least five horizontal clusters, so these pages used
ordinary line grouping. Merging cells can preserve every word while
losing the boundaries. Large tables remain untested here. These runs
provide no scored word positions for Reader or approval for a Gateway route.

## Reproduction

Use the frozen page render from the spotting protocol and fresh private
paths. The CPU benchmark environment used Python 3.12, OpenCV 5.1.0 and
NumPy 2.5.5. Keep the references local. Run the GPU step once per parent
in the [isolated benchmark](../docs/OCR-BENCH.md).

```sh
"$CV_PYTHON" -B scan-service/eval/spotting_layout.py "$PAGES" "$STAGE"
# Mount "$STAGE/inputs" at /data. Use separate output paths for base and v1.
# python3 -B scripts/bench_ocr.py --lab /lab --model "$MODEL" --input /data --out /out/run --batch-size 1
"$CV_PYTHON" -B scan-service/eval/spotting_layout.py "$PAGES" "$STAGE" --score "$BASE_RUN" "$V1_RUN"
```
