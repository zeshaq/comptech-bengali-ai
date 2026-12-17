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

## Frozen recognition results · 17 December 2026

**Reader accepted the content on all 96 pages. Only 58 were entirely
correct.** At the original ink positions, the model read 2,930 of 2,976
words correctly (98.45% recall, 98.32% precision) and 722 of 768 lines
correctly (94.01%). All 2,976 reference words had a match. There were
46 wrong readings and four additional word regions. All 768 line
rectangles matched in order. Every line on 58 pages, including all
words in position and in order, was correct. No page was discarded.

| Group, 24 pages each | Exact pages | Exact lines / 192 | Correctly read and placed words | Extra words |
| --- | ---: | ---: | ---: | ---: |
| 0° | 12 | 172 | 714 / 734 | 2 |
| 90° | 16 | 184 | 740 / 748 | 0 |
| 180° | 16 | 184 | 746 / 754 | 0 |
| 270° | 14 | 182 | 730 / 740 | 2 |
| Sans regular | 12 | 180 | 732 / 744 | 4 |
| Sans bold | 14 | 174 | 726 / 744 | 0 |
| Serif regular | 16 | 184 | 736 / 744 | 0 |
| Serif bold | 16 | 184 | 736 / 744 | 0 |

The first four rows and last four rows partition the same pages in
different ways. Text and digit scripts vary by angle. Reader was given
the correct rotation. This does not test orientation detection.

* In all 48 pairs the model located **both edited words**, changed the
  reading and read both exactly. Only 29 pairs had both entire pages
  correct. Each pair shares seven line rasters and is the natural unit
  for comparison.
* The ordered digit subsequence was exact for 668 of 672 reference
  words with digits, including 284 of 288 starting with zero. No
  script-only differences or dropped initial zeros were observed.
  All four extra words contained digits. Decimal subsequences ignore
  punctuation, currency and other characters. Field and word exactness
  use complete strings.
* These counts coincide with the separate [original raster
  study](RECEIPT-CHAIN.md) on the same templates. The two studies share
  the underlying text and do not constitute independent replications.
  Neither tests handwriting, dense columns, photographs or release traffic.

The frozen [recognizer and confidence model](PRINTED-CONFIDENCE.md)
were unchanged. The GPU observer used the anonymous Reader crops at
batch 32. The workstation ran `printed_confidence.py apply` on the
locked manifest and verified its receipt against the collector summary,
the observation file, the score file, the manifest and the confidence
model. Both content file hashes from the page scorer matched the receipt.
The page scorer alone does not authenticate model origin. An independent
CPU review reproduced the blind crop manifest and checked inversion and
assignment against pixel masks and full matching.

| Artifact | SHA-256 |
| --- | --- |
| Observer summary | `4b11b5e9cfe94c15340c5aa6855bcd25b800856aeb0e9e25055ddaae9c31a990` |
| Observations | `1dc1b3e5b8200205ca2f895f9c93c0196d1a26d017902df86f78a87e91978ebf` |
| Calibration receipt | `7a543a22281d1d28a99e96921f3b37579931585285d48c0589193b0eb5209ba8` |
| Scores | `32978a414f25022a935da3b93dd95d833752aecb61499f893d97201c52e1e7f9` |
| Aggregate page report | `b47dfe16d714e55544ffd7439863ef196698d80e1f4c9521c6c8035d4070b4ee` |

This is an offline reading and placement test. The harness supplied
the crop versions and assembled JSON. No model server supplied native
JSON or billed usage. No Gateway route, grant or release was created.
