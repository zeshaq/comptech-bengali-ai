# Native Bengali line localization

## Development protocol · 17 December 2026

The [printed model card](https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla/blob/1429249a4aff1455812af052e58701cf2462684c/README.md)
describes a native `Spotting:` prompt for line text and four corners.
Test both the printed checkpoint and its handwriting
[descendant](https://huggingface.co/zeshaq/comptech-paddleocr-bangla/tree/89dff80b34cb7c70e914d75deb67d3ab414a3c02).
Then give each model a second pass with `OCR:` on crops derived from its
own predictions. Compare against the same crop rule on the known ink
regions. These are offline development measurements. Document Reader
continues to own layout and evidence checks.

* The [fixture generator](../eval/spotting_pages.py) uses invented text
  and bundled [fonts](../eval/fonts/FONT-LICENCES.md). There are 28
  grayscale pages of 928 × 704 pixels. Six paragraphs, six mixed lists,
  six grids with repeated cells and six tilted pages supply 120 reference
  lines in total. Four controls are white, gray, ruled and gridded. The
  corners tightly enclose rendered ink. Grid rules are background.
  No Reader pages, handwriting scans or previous holdouts enter the study.
* The frozen render at `f7257a7` used Python 3.12, Pillow 10.2.0,
  RAQM 0.10.1 and FreeType 2.13.2. The manifest SHA-256 is
  `e6fa15dfe12ef324eb5a1e02482f075d15cefe59f018ae681d21ec54e44bf373`
  and reference SHA-256 is
  `d19bafc8564febc4c8b57c522dde1d6a7e4a50b66d22d25cbe5f1763c269279e`.
  Another rasterizer changed ten images. Check both digests.
* Use [bench_spotting.py](../scripts/bench_spotting.py) for one warmup
  followed by all pages, then [bench_ocr.py](../scripts/bench_ocr.py)
  for one warmup followed by the blind crop manifest. Use batch one, BF16,
  SDPA, greedy decoding, seed 42 and the ordinary cache on the same
  L40S. Use the pinned processor on the original image. The generation
  limits are 512 tokens per page and 256 per crop. Keep the raw location
  tokens and remove only the final EOS on the page run.
* The [scorer](../eval/spotting.py) requires a nonempty single line of
  text followed by eight contiguous location tokens with canonical
  decimal values from 0 through 1000. Scale x by width and y by height.
  Expect a strictly convex clockwise quad from top left, ordered top
  right, bottom right, bottom left. For these near-horizontal lines the
  first point must uniquely minimize x + y in page pixels. Check
  orientation before floating-point conversion. A cap, malformed output or illegal
  quad discards **all** regions on that page. Count failures separately
  and charge every missing reference. Report nonempty blank responses
  before and after trimming whitespace, even if parsing failed.
* Assign predictions to distinct references using polygon intersection
  over union (IoU) of at least 0.5. Maximize the number of pairs, then
  their total IoU. Resolve ties by earlier indices. No transcription
  enters matching. Count an unassigned prediction with IoU at least
  0.5 as a duplicate. Count order inversions among matched pairs.
* For every valid prediction and every reference use the axis-aligned
  bounding rectangle, padding each side by 10% of that rectangle’s
  height, rounding outwards and clipping to the page. Do not deskew.
  Preserve duplicates, missing regions and original prediction order.
  Rebuild every crop at score time and verify its identity and hash.
* Count line matches against all 120 references. Each needs a geometric
  match and exact [normalized text](../eval/gcer.py), including digit
  script. A capped crop cannot count as exact. A correct text page needs
  every exact line in order with no extras. Measure page grapheme edits
  on all 24 text pages after joining lines with spaces, even on failures.
  This second measure includes erroneous extra text. Count the four
  blanks separately. Report warm processor, generation and decode time and
  token totals by pass. Exclude control crops, crop creation, model loads,
  transfer between hosts and application overhead from the two-pass time.

## Reproduction

Use the [isolated runtime](../docs/OCR-BENCH.md) and fresh private
directories. Only the anonymous PNGs and their manifests go to inference.
Keep references, runs and reconstructed joins on the scoring machine.
Repeat for each model using different output paths.

```sh
python3 -B eval/spotting_pages.py "$PAGES"
# Run scripts/bench_spotting.py --lab /lab --model "$MODEL" --input /data --out /out/run
# with "$PAGES/inputs" at /data. Copy /out/run to "$SPOTS".
python3 -B eval/spotting.py "$PAGES" "$SPOTS" --prepare "$CROPS"
# Run scripts/bench_ocr.py --lab /lab --model "$MODEL" --input /data --out /out/run --batch-size 1
# with "$CROPS" at /data. Copy the new /out/run to "$READS".
python3 -B eval/spotting.py "$PAGES" "$SPOTS" --score "$READS"
```

Neither prompt provides native Reader JSON, scored word positions or a
crop-version echo. A line polygon or a region cut from a reference cannot
supply these missing outputs. Both checkpoints remain evaluation-only
under [Gateway policy](../docs/MODEL-OPERATIONS.md).

## Results

**The printed base found 106 of 120 lines and cells.** It read 102
exactly on the first pass and 103 after rereading its own locations.
Rereading added 13.70 seconds without improving the number of correct
pages. Giving the same model all 120 reference regions instead yielded
118 exact readings. Finding the regions accounts for most of the gap
on this small invented set.

The protocol, runner and scorer were frozen at `c56f251`. Both
checkpoints ran on the same L40S with the standard offline
[configuration](../docs/OCR-BENCH.md). Each row below includes missed
regions in its denominators. The three text columns give counts of
correctly located and transcribed lines. Reference crops are an
oracle control, unavailable to a real page reader.

| Parent | Kind | Regions | Located | Native exact | Reread exact | Reference crop exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base | Paragraphs | 30 | 30 | 29 | 30 | 30 |
| Base | Mixed | 30 | 30 | 27 | 27 | 28 |
| Base | Grid cells | 36 | 24 | 24 | 24 | 36 |
| Base | Tilted | 24 | 22 | 22 | 22 | 24 |
| **Base** | **All text** | **120** | **106** | **102** | **103** | **118** |
| v1 | Paragraphs | 30 | 28 | 27 | 24 | 29 |
| v1 | Mixed | 30 | 23 | 2 | 4 | 8 |
| v1 | Grid cells | 36 | 20 | 10 | 13 | 28 |
| v1 | Tilted | 24 | 11 | 10 | 10 | 22 |
| **v1** | **All text** | **120** | **82** | **49** | **51** | **87** |

| Parent and pass | Correct text pages / 24 | Grapheme edits / 1,842 | GER |
| --- | ---: | ---: | ---: |
| Base native | 17 | 154 | 8.360% |
| Base reread | 17 | 155 | 8.415% |
| Base reference | 22 | 4 | 0.217% |
| v1 native | 6 | 580 | 31.488% |
| v1 reread | 3 | 579 | 31.433% |
| v1 reference | 10 | 83 | 4.506% |

All retained polygons matched distinct regions. The base missed 14
and v1 missed 38. The average IoU of matched polygons was 0.918 and
0.885 respectively. Neither model had an extra region, duplicate or
inversion among accepted proposals (199 and 139 ordered pairs).
Failed pages contribute no proposals. Three six-cell grids for base
and four for v1 stopped after the first row. On complete grids, both models
located the two repeated cells separately. The base got both readings
right on three of six grids on both passes. v1 did so on one grid in
the native pass and two grids after rereading.

The base returned nothing for two blanks and non-alphanumeric output
without locations on the other two. v1 returned alphanumeric text
without locations on all four blanks. These counts are the same before
and after trimming. v1 also emitted an invalid answer for one tilted
page and exhausted the 512-token cap on a mixed page. None of the 428
crop readings across both models was empty or capped.

A descriptive check after scoring compared decimal sequences on matched
lines. Of 66 digit-bearing lines, the base missed 12 and v1 missed 23
altogether. The base changed none of 54 digit-bearing references on its
initial pass and changed one digit sequence on reread. v1 changed
30 of 43 initially, including 26 changes that preserved the decimal
values. On reread it changed 25, including 19 with unchanged values.
Reference crops had one change for the base and 30 for v1 among 66 lines.
This comparison conditions on detection and ignores separators.
The primary scores count digit-script changes as errors.

## Runtime

| Parent and pass | Calls | Input tokens | Generated tokens | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Base native | 28 | 23,464 | 2,467 | 21.09 |
| Base reread | 106 | 18,509 | 1,615 | 13.70 |
| Base reference | 120 | 21,057 | 1,772 | 16.78 |
| v1 native | 28 | 23,464 | 2,517 | 20.33 |
| v1 reread | 82 | 14,465 | 1,277 | 11.27 |
| v1 reference | 120 | 21,057 | 1,773 | 15.68 |

Warm two-pass totals were 34.79 seconds for base and 31.60 for v1.
They processed different numbers of crops. Page p95 was 1.144 and
1.155 seconds, crop p95 including reference controls 0.185 and 0.192.
Peak allocated / reserved MiB were 1,874 / 1,990 and 1,883 / 2,036 for
pages and 1,779 / 1,846 and 1,778 / 1,848 for crops. These are single
runs alongside other work on the second card. No Gateway calls, serving
benchmarks or policy changes were made.
