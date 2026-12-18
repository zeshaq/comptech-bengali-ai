# Reader formats on the same printed pages

## Frozen protocol, 17 December 2026

Can one frozen recognizer preserve ordered text and positions across four
encodings of a page, including an edited number on the second TIFF frame?
The primary comparisons are paired gains and losses in **whole pages
correct in order and position** and **exact words in position** versus PNG.
Measure raw OCR first. Separately describe score reliability and how many
correct readings survive the local Reader content checks.

The [offline harness](../eval/reader_formats.py) exports only local Reader
modules at `0912773fb9b05cad75ceda32fc39e7e1b21575dd` into an isolated
temporary package. Reader's own sandboxed decoders handle PDF, JPEG and
TIFF. PNG uses its grayscale path. No server, Gateway exchange, model
identity in a reply, caller grant or usage record is involved.

### New sources and paired controls

Eight invented bilingual notices each have a numeric edit pair and a
digit-script edit pair. In each pair only one noninitial digit of a
five-digit identifier changes. Both members start with zero. Script edits
preserve every digit value while changing one Bengali or ASCII glyph.
They produce mixed numerals beside unedited numeric anchors. Each source
has a heading, subtitle, instructions in both languages, a numbered field
and a mixed footer. The two edit kinds have different labels and positions.
Compare members **within** each pair. Topic, field language, face and
spacing can vary between pairs.

Each format has 32 pages, 192 lines, 672 words, 96 numbers, 64 leading-zero
strings and eight mixed-script numbers. Tight half-open boxes enclose every
nonwhite source pixel of each independently typeset word. Source labels
use NFC. Never normalize predictions. The four Noto Sans and Serif styles
use regular and bold Latin and Bengali faces from Debian fonts-noto-core
under SIL OFL 1.1. A number keeps the same Bengali-capable font through an
edit. Pillow 10.2 with RAQM renders one 880 × 624 grayscale source per page.

* PNG preserves the source. PDF embeds that same scan losslessly on a
  440 × 312 point page without text. Reader displays it at 144 dpi.
* Quality-85 grayscale JPEG stores the page sideways, 16 pages per EXIF
  orientation 6 and 8. Use the upright raster for reading, stored pixels
  for source boxes. Check Reader's inverse with an independent quarter turn.
* Each of 16 TIFFs holds a pair in order, A then B. Eight files have raw
  BlackIsZero strips and eight have inverted WhiteIsZero strips. Check
  the actual strip bytes and both page indices. Check the returned raster
  against each original. TIFF frame and edit member coincide by design.
* Use Reader's `printed-lines` preparation with no caller turn. Run the
  original contrast adjustment, band finder and crop encoding. Do not use
  reference boxes to detect lines, alter gaps or choose examples.

### CPU preparation and lock

All four formats yielded 32 pages with all 192 reference ink rectangles
fully covered in order, zero split or merged bands, and no extra or missed
lines. These counts describe capture only. The column for identical bands
requires equal band coordinates for the whole page. Each format compares
17,571,840 upright grayscale pixels to PNG before preparation.

| Format | Identical rasters | Identical prepared pages | Identical bands | Changed pixels | Mean absolute gray difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| PNG | 32 | 32 | 32 | 0 | 0 |
| Scan PDF | 0 | 0 | 0 | 597,419 | 1.4841 |
| EXIF JPEG | 0 | 0 | 28 | 770,198 | 0.1944 |
| TIFF | 32 | 32 | 32 | 0 | 0 |

Poppler 24.02 extracted the exact source image from every PDF. Separate
text extraction found no text, and the 32 rendered previews were inspected.
The PDF comparison includes Poppler's rasterization. It measures the displayed
grid, never PDF text coordinates or physical dimensions.

Across 768 band occurrences, 336 unique PNG crops suffice. Each format
contributes 112 distinct inputs. TIFF reuses the exact PNG observations.
64 crops occur once, 192 twice and 80 four times. Hash order controls the
frozen batch layout. No random replication or independent sample count
can be inferred from duplicate occurrences.

| Artifact | SHA-256 |
| --- | --- |
| Anonymous input manifest | `44488a1b01f0254495177a2d0887954db623816d51f28571312ea48c37972854` |
| Private page ledger | `8e3ee7d577f05116cc33dceb3555c27ba21a8bda964ce1a08393312367c8d266` |
| Metadata lock | `1b1d9309df2ccc84498b6a6d12274c46557c60c9cfc230bac49fee81f6684c18` |
| Recognizer | `ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2` |
| Prior confidence estimator | `e3c2ee9a15fab3e56ed5069ce9210aec49faa99189798b4c6d651838336e1d61` |

Keep all generated files owner-only outside Git. Each stage creates fresh
local crop versions. Verification reuses its recorded nonces and rebuilds
every page, band, label and byte. Only `inputs/` belongs in the observer
job, with digest, anonymous filename, checksum and dimensions. The ledger,
documents and copies stay local. Independently record the observer summary
digest before scoring. Run the unchanged [observer](../finetune/printed_words/observe_confidence.py)
with `--tag syllable-27`, the pinned model and manifest, and batch 32.

```sh
umask 077
S=eval/reader_formats.py
python3 -B -m unittest discover -s eval -p test_reader_formats.py
python3 -B "$S" stage "$NEW_STAGE" --reader "$READER"
python3 -B "$S" verify "$STAGE" --reader "$READER" --lock-sha "$LOCK"
python3 -B "$S" raw "$STAGE" --reader "$READER" --lock-sha "$LOCK" \
  --run "$RUN" --summary-sha "$SUMMARY"
python3 -B eval/printed_confidence.py apply "$STAGE/inputs" "$RUN" "$MODEL" \
  "$ESTIMATOR_SHA" "$CALIBRATION" --inputs-sha "$INPUTS_SHA"
python3 -B "$S" score "$STAGE" --reader "$READER" --lock-sha "$LOCK" \
  --run "$RUN" --summary-sha "$SUMMARY" --model "$MODEL" --calibration "$CALIBRATION"
```

### Prespecified scoring

1. Recheck observation provenance, order, masks, logits and every region.
   Preserve empty words. Lift each emitted line and word to its source
   frame and compare independently by [one-to-one assignment](../eval/reader_receipt_pages.py)
   at IoU ≥ 0.5, maximizing count then overlap before comparing strings.
   A positioned page needs all lines and words exact, in order, with no
   extras. Failures and omitted predictions stay in the denominators.
   Report digit subsequence exactness, script-only changes, digit values
   including length, dropped initial zeros and extra digit regions.
   Count both edited words exact separately from observed changes.
2. Recompute [frozen confidence estimates](PRINTED-CONFIDENCE.md) and
   verify the score file and receipt byte for byte. Count every emitted
   word and line occurrence, including extras as incorrect. A correct
   line score target requires location and all its words positioned and
   exact in order. Missing emissions get no invented score. Retain all
   reference denominators. Describe Brier error, reliability bins and
   errors at 0.90 and 0.99 without tuning or selecting outputs.
3. Separately assemble one local JSON line per occurrence with the
   recorded version, measured boxes and calibrated scores. Use the
   [content exercise](READER-LINE-CONTENT.md) and Reader's document binding
   to check page identity and source coordinates. Rejection of one crop
   discards the whole page only in this branch. Compare the same metrics
   again, counting refusals and discarded lines. A legal reply can be wrong.

Results apply only to these invented, high-contrast single-column pages.
The 16 pairs share eight topics and repeated content. This is a descriptive
format comparison with no release threshold. It does not measure camera
capture, automatic orientation detection, scans of handwriting, native
structured model replies, full service limits, deadlines or billing.

## Results and independent audit

**Every format read six of the eight edited digit-script positions
correctly.** PDF gained one complete page against PNG by fixing errors
elsewhere in the same number. The two failures at the edited position
passed both the word and line confidence checks at 0.99 in every format.

### Accuracy and location

| Format | Exact pages | Exact lines | Exact words | Exact numbers | Exact leading-zero strings |
| --- | ---: | ---: | ---: | ---: | ---: |
| PNG | 29/32 | 189/192 | 669/672 | 93/96 | 61/64 |
| Scan PDF | 30/32 | 190/192 | 670/672 | 94/96 | 62/64 |
| EXIF JPEG | 29/32 | 189/192 | 669/672 | 93/96 | 61/64 |
| TIFF | 29/32 | 189/192 | 669/672 | 93/96 | 61/64 |

Across all encodings, each of 768 lines and 2,688 words had exactly one
candidate at IoU ≥ 0.5 after mapping to the source frame. All matched in
order. No extra, missing or empty regions occurred. Reader accepted all
128 pages and all 768 crops in the local content exercise, so the table
applies to both raw and accepted readings. The checks preserved locations
and text even when a digit was wrong.

Against PNG, PDF gained one page, one line, one word and one number with
zero losses. JPEG and TIFF had zero gains and losses on all four measures.
Exact pages split 14/16 and 15/16 across JPEG orientations 6 and 8, and
14/16 and 15/16 across TIFF BlackIsZero and WhiteIsZero. TIFF frame one
scored 16/16 and frame two 13/16. The frame index identifies the edit
member, and TIFF reused the PNG observations. Those counts cannot
separate a frame effect from content differences.

### Edited numbers

All 16 pairs in each format had both edited words located, and the output
changed in every pair. All eight **value** pairs had both words and both
whole pages correct. For the eight **script** pairs, the following
character audit distinguishes the deliberately edited position from
other positions in the five-character word.

| Format | Edited position exact in B | Both full identifiers exact | Both pages exact |
| --- | ---: | ---: | ---: |
| PNG | 6/8 | 5/8 | 5/8 |
| Scan PDF | 6/8 | 6/8 | 6/8 |
| EXIF JPEG | 6/8 | 5/8 | 5/8 |
| TIFF | 6/8 | 5/8 | 5/8 |

In the same two B identifiers across all formats, OCR used the surrounding
digit script and substituted a different value at the edited position.
The other four characters were correct. In a third B identifier, PNG,
JPEG and TIFF read the edited position correctly but substituted a letter
for one unchanged digit and changed both script and value at another.
PDF read that whole word correctly. Every failure retained the initial
zero. None was a script-only error. Comparing decimal values alone gave
the same exact counts as comparing digit strings.

### Confidence on emitted occurrences

Each format contributes 672 words and 192 lines. At 0.90 the estimates
retained 668 words and 186 lines per format, with two errors in each
set. At 0.99 the estimated word score retained 666 words per format,
again with two errors. Raw CTC retained 668 and 664 words respectively,
also with two errors at each threshold.

| Format | Raw CTC word Brier | Estimated word Brier | Estimated line Brier | Line errors / retained at 0.99 | Mixed number errors / retained at both 0.99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PNG | 0.004021 | 0.004512 | 0.019358 | 2/170 | 2/5 |
| Scan PDF | 0.004381 | 0.005128 | 0.020787 | 2/174 | 2/6 |
| EXIF JPEG | 0.004052 | 0.004536 | 0.019469 | 2/170 | 2/5 |
| TIFF | 0.004021 | 0.004512 | 0.019358 | 2/170 | 2/5 |

Lower Brier scores are better. The word estimate had higher Brier loss
than CTC in all four encodings. Among the eight mixed-script numbers
per format, six reached 0.99 on word confidence alone, including both
recurring errors. The last column additionally requires the enclosing
line to reach 0.99. This descriptive subset is small and repeated.
Within each format the two word errors among 666 retained words were
concentrated in just six retained mixed-script numbers. These identifiers
still need verification even when the content and confidence checks pass.

### Audit evidence

The CPU replay at `1cc8710` reproduced the full report byte for byte.
Independent checks covered PDF scan extraction and rendering, TIFF strip
polarity and frame order, EXIF rotation, prepared pixels, crop membership,
source coordinates, paired edits and aggregate counts. Recomputing the
frozen estimators from recorded observations reproduced every score.
Reliability bins, Brier and log loss, expected calibration error and
threshold counts agreed. No new model inference entered this audit.

| Evidence | SHA-256 |
| --- | --- |
| Observer summary | `a816e942285ca91fbfd95bbc437762063d2e45817d32655c1a306b7c06335c48` |
| Observations | `05e1ecb5be982db46a471ff887f96d0aed264bbc3050213ac5ab1cb715190f1b` |
| Prediction projection | `0409435509e117b7bd006a1162bf6601461540abcdc71792ba285542081854a5` |
| Confidence scores | `0bc379a4c89b5ccf72ad7420305051b12db770290c7e64faf190315549e2aac5` |
| Calibration receipt | `50e0b0f5157d5288bf88419b378c65a22d53d8201ca38b5911aefbdcbf65b7e6` |
| Raw report | `17b80d31a45f786f8989295f8acf9a87bfec233428f967e56929de78dd5be320` |
| Full report | `a2af35cded79d0b0bd55079569dc20384c899e01b164c4b2e826a136492363fe` |
