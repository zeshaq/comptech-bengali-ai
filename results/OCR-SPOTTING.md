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
