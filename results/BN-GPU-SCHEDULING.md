# Batch scheduling on verified handwritten lines, 17 December 2026

## Development protocol

The [frozen schedule and scorer](../eval/handwriting_schedule.py) at
`5d1f99401bd8da0a76defaad1ed69c8cc5fe389b` use the 499 verified
[BN-HTRd](https://data.mendeley.com/datasets/743k6dm543/4) development lines
from four writer folders. Md Ataur Rahman et al. released the data under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image bytes
are unchanged. The [crop audit](BN-CROP-AUDIT.md) explains the exclusions
and historical v1 exposure. This study concerns offline inference on a
known development set. It uses no training, held-out pages, adapters,
Reader requests or changes to v1 weights.

The two orders contain the same 499 distinct JPEGs. Each input record
contains only a content hash as ID, a hash-based filename and a checksum.
Original filenames, labels and writer IDs stay on the scoring machine.

| Manifest | SHA-256 |
| --- | --- |
| Verified development source | `00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521` |
| Anonymous original order | `8f970e7d0c43e80a385199f835942562174de5c3b494c90882c4769a4f0d5168` |
| Anonymous geometry order | `85ed7f3025b397bd50e2e6e044066c1b273edbd2a46c7b0f5b4b6b4eec860b00` |

### Scheduling choice

Use only image dimensions. Sort by descending pixel area and take blocks
of 64 images. Within each block, sort by descending width divided by
height and form batches of eight. Run full batches by descending maximum
area, leaving the last three images together at the end. All sorts are
stable. This requires the full list of shapes before dispatch.

Before inference we compared simple estimates of padding for several
orderings. For each dimension, multiply each batch maximum by the actual
batch size and sum. Sorting solely by aspect ratio increased this cost for
area by 25.5%. The chosen order reduced it by 21.1% for area, 19.8% for
aspect ratio and 9.8% for width. These estimates use no labels or outputs.
Actual prompt and output padding must be measured with the model.

A separate local CPU timing of `plan` on an Intel Xeon Gold 5420+ with
Python 3.12.3 and Pillow 10.2.0 used one warmup then 20 passes. Median
times were 39.3 ms to inspect all image headers, 1.4 ms to schedule and
106.2 ms total including integrity checks and writing both manifests.

### Controls

Use the [offline OCR procedure](../docs/OCR-BENCH.md) with stock handwriting
v1 at `89dff80b34cb7c70e914d75deb67d3ab414a3c02`, batch eight,
RGB, `OCR:`, BF16, seed 42, SDPA, greedy decoding and a 256-token cap.
Keep each run in a fresh private directory on the same reserved L40S.
The dynamic control uses `scripts/bench_ocr.py`. Graph and static runs use
the pinned `scripts/bench_ocr_graph.py` wrapper with the corresponding
`--strategy`. Graph mode replays one-token decode against a static KV
cache. Static control mode runs that cache without graph replay.

1. Run `original-dynamic`, `geometry-graph`, `geometry-dynamic` and
   `original-graph`, in that order.
2. For either order whose dynamic and graph prediction files differ,
   run the corresponding `original-static` or `geometry-static` control.
   Compare every field to separate a cache change from a replay change.
3. Choose the fastest of the three alternatives to `original-dynamic`
   by images per second alone. Repeat that alternative, then repeat
   `original-dynamic`. Prefix both new directories with `repeat-`.
   An initial speed lead may shrink under this reversed order.

### Reproduction

Use new output paths outside Git. Run `plan` locally with the original
verified validation folder. For `stage`, use the approved existing JPEGs
and the two anonymous order files. Staging reads no source manifest or
labels. Bind only `$INPUTS/original` or `$INPUTS/geometry` for each run.

```sh
umask 077
python3 -B -m unittest discover -s eval -p test_handwriting_schedule.py
python3 -B eval/handwriting_schedule.py plan "$VAL" "$ORDERS"
python3 -B eval/handwriting_schedule.py stage "$JPEGS" "$ORDERS" "$INPUTS"
```

On the scoring machine, use one `$RUNS/<name>/run` per control above.
`compare` checks each ordered manifest, model, GPU, batch timing and
graph counters. It recovers the original sequence by content hash and
writes private aligned copies with untrimmed answers. Only aggregates
go to standard output.

```sh
python3 -B eval/handwriting_schedule.py compare "$VAL" "$ORDERS" "$RUNS" "$ALIGNED"
```
