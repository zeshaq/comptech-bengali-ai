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
