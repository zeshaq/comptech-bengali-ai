# Batch scheduling on verified handwritten lines, 17 December 2026

With the original batch order, **CUDA graph decoding reached 19.09
lines/s, up 15.8%**, and reproduced all 499 dynamic-cache predictions
byte for byte. This is the most promising setting for further offline
tests where preserving readings matters. The fastest setting, graph
decoding with geometry-based batching, reached **20.16 lines/s** across
two passes. Regrouping changed 21 readings and cost one exact line.
Keep the ordinary dynamic runner as the default and rollback target.

## Timing

The first four rows each represent one pass. We then repeated the fastest
alternative and the original dynamic control in reverse order. All passes
used the same L40S on GPU-1, driver 580.196.07, PyTorch 2.8.0+cu128 and
Transformers 5.14.1. Each covers 62 full batches and one batch of three,
after warming up the first batch separately.

| Order | Mode | Seconds | Lines/s | Batch p50 ms | Batch p95 ms | Peak allocated MiB | Peak reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Dynamic | 30.274 | 16.48 | 498 | 627 | 2500 | 4274 |
| Original | Graph | 26.143 | 19.09 | 379 | 613 | 2656 | 3718 |
| Geometry | Dynamic | 29.269 | 17.05 | 468 | 702 | 2643 | 3348 |
| Geometry | Graph | 24.780 | 20.14 | 382 | 647 | 2804 | 3866 |
| Geometry | Graph repeat | 24.726 | 20.18 | 385 | 625 | 2804 | 3866 |
| Original | Dynamic repeat | 30.056 | 16.60 | 491 | 621 | 2500 | 4274 |

The combined change increased throughput by 22.2% initially and 21.6%
on reversal. Dividing 998 lines by each configuration's summed seconds
gives 20.16 versus 16.54 lines/s, a **21.9%** increase. It used 304 MiB
more peak allocated memory and had a slightly higher batch p95 on both
passes. Changing only the order under dynamic decoding gained 3.4% in
one pass. With the graph runner, changing order gained 5.5%.

Times run from opening images through decoding. They exclude planning,
file checks, startup, warmup, queueing and transport. Memory figures
come from the PyTorch allocator. Other work on the host could affect
timings. These short offline runs do not measure a live request stream.

## Accuracy and padding

We scored every answer in its original position. Within each order,
graph and dynamic prediction files were byte-identical. Both repeats
also matched their first passes. The static-control condition therefore
did not trigger. Timing differences for graph mode combine the change
to a static KV cache with replay.

| Order | Grapheme edits / 11,850 | Error rate | Exact / 499 | Raw changes | Exact gains | Exact losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 488 | 4.118% | 311 | 0 | 0 | 0 |
| Geometry | 490 | 4.135% | 310 | 21 | 3 | 4 |

Exact matches and grapheme errors use the [handwriting normalization](../eval/hw_score.py).
All 21 changes persisted after normalization. No response was empty or
hit the token cap. This fresh 499-line benchmark has different batch
neighbors from the [historical 608-line validation slice](BN-CROP-AUDIT.md).

The 28 digit-bearing lines contained 74 decimal digits. Five readings
differed from the reference digit sequence and four still differed after
comparing decimal values across scripts. No decimal sequence changed
between modes or orders. No digits appeared on a line without them.
This check preserves leading zeroes but ignores separators.

| Order | Prompt tokens | Padded prompt slots | Output tokens | Padded output slots | Decode steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 157476 | 208716 | 11304 | 14654 | 1785 |
| Geometry | 157476 | 171215 | 11299 | 14282 | 1726 |

Padded slots sum each batch's longest sequence times its actual size.
Output lengths count the first EOS. Prefill emits the first token, so
decode steps sum each batch's longest output length minus one. Geometry
ordering cut padded prompt slots by 18.0% but padded output slots by
only 2.5%. Regrouping the original token lengths without changing
answers would have used 14,250 output slots, a 2.8% reduction.

Including warmup, the original graph run captured eight times and
replayed 1,801 times. Geometry order started at the maximum padded width
of 773 tokens. Both geometry graph passes captured twice and replayed
1,747 times. The last partial batch needs a new cache. Warmup validation
assumes the first batch repeats its longest output length after verifying
the same token total. Independent recomputation matched all six runs.

The [Gateway review](reader-gateway.md) still excludes these OCR weights
under the reviewed licence policy. No model files, training sets or
application routes changed.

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
