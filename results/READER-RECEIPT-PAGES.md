# Reader preparation on 96 original receipt pages

## CPU preparation · 17 December 2026

Document Reader located all **768 printed lines** on these clean synthetic
pages. Each of its 768 bands contained the complete reference ink rectangle
for the corresponding line in order. No preparations failed, and no lines
were missed, split or merged. This is a segmentation check on deliberately
separated typeset lines. Recognition and content acceptance are measured
separately.

The [offline harness](../eval/reader_receipt_pages.py) uses the original
PNG rasters from the [48 receipt pairs](RECEIPT-PAGES.md). It archives
Reader revision `0f0e18cd95a66b09354f01d116af5885a710526d` locally through
the [content exercise](READER-LINE-CONTENT.md). It uses no network,
Gateway exchange, model identity, usage receipt or caller grant.

### Page construction and preparation

* Paste the eight complete grayscale rasters onto their existing paper
  tone. Use a reading canvas of 832 × 864 pixels with a 32-pixel left
  inset. Center each raster vertically in its 100-pixel row starting at
  y = 32. Keep margins, word spacing and every original pixel. There is
  no resizing, retyping, masking or touching up.
* Turn the assembled sheet counterclockwise by the assigned quarter turn.
  Give Reader the corresponding **known** clockwise correction. Both
  members of each pair share the same turn. Each turn covers six pages
  per style, six per intervention and eight per focal field. Original
  page boxes use the upper-left origin and half-open pixel bounds.
* Encode the original in Reader's bounded grayscale PNG format. Run
  Reader's `png.decode`, `layout.prepare_with_pixels`, `layout.line_bands`
  and `layout.line_png` in order. Only original pixels, dimensions and the
  correction angle enter preparation. Keep each detected band at full
  copy width. The assignment of words and lines to a page is scoring data.
  No expected line count or box enters detection.
* Retain preparation failures, including zero or more than 32 bands.
  Reject a page outside the model crop limits without modifying its
  bands. Separately compare each full-width band to original reference
  line rectangles. A complete detection has exactly one band per
  rectangle in order, contains it fully and has no extra bands.

| Clockwise correction | Pages | Bands | Original word occurrences |
| --- | ---: | ---: | ---: |
| 0° | 24 | 192 | 734 |
| 90° | 24 | 192 | 748 |
| 180° | 24 | 192 | 754 |
| 270° | 24 | 192 | 740 |
| All | 96 | 768 | 2,976 |

All 96 original pages and all 96 prepared copies were distinct.
The 432 distinct Reader crops were 832 pixels wide and 45–76 high.
Use one observation per distinct PNG and replay every occurrence.
There are 336 inputs used twice and 96 used once. Independent checks
reversed the turns, recomputed contrast adjustment, verified the source
raster placements, remeasured every word rectangle, accounted for
all original ink and compared all bands with their prepared pixels.

### Private stage and replay

The stage holds `originals/`, `copies/`, `pages.jsonl`, `metadata.json`
and `inputs/`. Each occurrence has a separate local crop version, assigned
before inference with a fresh random page nonce and the band index. The
private page ledger records original coordinates and text, both image
digests, turn, copy version, actual Reader regions, bands, errors and crop
versions. Fresh stages differ in their nonces. Verification uses the
recorded nonces to reproduce and compare every file byte for byte.

| Frozen artifact | SHA-256 |
| --- | --- |
| Receipt source metadata | `905fec500343b0dfbcf1f9af5be22e2b813cdfd63d4f2fed91c330076a87171a` |
| Prepared input manifest | `c069b4537d5dbf04087537b57997a19afd3494509f95bd8f95e38c50916b87d7` |
| Local page ledger | `a6ca01dde58d286aa116fefd399e3badf1c80b565b7d5fbbc1b23e47dda6ccc7` |
| Stage metadata lock | `d560d4afc4ffb8a1cb1153c3c7ae29fdc5e72da9fb536b3b18b5921d0ece2ab9` |

Use a new destination under an owner-only directory outside Git for a
fresh stage. For the frozen stage start with `verify` and its recorded
metadata digest. Only `inputs/` belongs in the offline observation job.
Its five-key manifest contains image SHA-256 as ID, anonymous filename,
image checksum, width and height in digest order.

```sh
umask 077
S=eval/reader_receipt_pages.py
python3 -B "$S" stage "$RECEIPTS" "$NEW_STAGE" --reader "$READER_REPO"
python3 -B "$S" verify "$RECEIPTS" "$STAGE" --reader "$READER_REPO" --lock-sha "$LOCK_SHA"
python3 -B "$S" score "$RECEIPTS" "$STAGE" --reader "$READER_REPO" --lock-sha "$LOCK_SHA" \
  --observations "$OBSERVATIONS" --scored "$SCORED"
python3 -B -m unittest discover -s eval -p test_reader_receipt_pages.py
```

### Prespecified recognition scoring

Bind the model, observation and confidence runs independently. The local
scorer checks the entire inventory, measured extents, gap decisions, word
regions, scores and ordering before scoring. Corrupt or mismatched records
invalidate the run. Exercise each occurrence through
`reader_line_content.exercise` with its recorded crop version, band offset
and prepared copy. The exercise verifies Reader's content checks, original
text, confidence preservation and inverse geometry. It does not test
native model replies, deadlines, service limits or usage accounting.

If one crop is rejected, discard all lines on that page. Exercise remaining
crops only to count reasons. Retain failed pages and every reference line
and word in the denominators. A legal content response can still be
incorrect, incomplete or out of order.

Match line rectangles and word rectangles independently in original page
coordinates. Use the tight original line ink envelope and Reader's placed
line extent. Use the [text-blind matcher](../eval/printed_evidence.py)
with intersection over union at least 0.5. Solve each connected overlap
component separately. Maximize one-to-one matches, then total overlap,
then prefer the earliest prediction and reference indices. Compare literal
strings including script and leading zeroes. Count matched exact and wrong
readings, misses, extras and ordered exact pages. A positioned exact page
requires both ordered lines and ordered words, with all positions matched,
all text exact and no extras. The pair diagnostic tracks the single edited
word at both original positions across all 48 pairs.
