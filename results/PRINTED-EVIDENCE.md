# Printed Bengali and English word evidence · 17 December 2026

**Prospective offline test.** Can a model locate and read *every* word
in order on a short bilingual line? The primary outcome is the number of
128 positive images with every word correct and located, in order, with
no extra regions. Separately report the number of 32 blank images with
no detected regions. This document specifies the
[test and scorer](../eval/printed_evidence.py) before predictions.
It makes no claim about a trained model or integration.

## Independent cases

The synthetic source uses eight groups of eight minimal pairs. Each pair
changes one visible code point in one word. The groups cover Bengali
letters, Bengali marks, Latin letters, case, leading-zero numbers, digit
script, punctuation and letter/digit confusions. Edits are substitutions.
At least one unchanged word in each language remains in every pair.
No training renderer, label samples, model output or existing evaluation
images were used to construct the lines.

Each group crosses Noto Sans or Serif, small or ordinary size, and
faint or clear contrast. Within each combination, weight alternates by
group. Text is 22–26 or 34–44 pixels in size. The nominal background
level is 231–250 with two levels of grain on either side. Faint ink is
40–65 levels darker than the nominal background. Clear ink is 8–38.
The paired lines use the same baseline, image and word positions. The
edited word can change width. The original background alone accompanies
four pairs per group. Its style and edit tags refer to the positive pair.

**All 32 blanks accompany bold lines.** The overall `bold` group includes
96 images and counts every false detection on blanks. The `regular_weight`
group contains only 64 positive lines. Their pooled precision and F1
confound weight with the presence of blank controls. Compare the
`positive_bold` and `positive_regular_weight` groups instead, each with
64 positive lines and 288 reference words. The strings vary across
weight groups, so the comparison is descriptive.

Rendering uses librsvg 2.58.0 with Pango 1.52.1 and Cairo 1.18.0, then
Pillow 10.2.0 composites the words on grayscale paper and encodes PNG.
The generator pins the eight Latin and Bengali regular and bold font
files. Each box tightly encloses pixels changed by that word after
compositing. The [tests](../eval/test_printed_evidence.py) check every
unchanged box and crop, the visible edit and all ink against the blank.
The renderer runs under Python 3.12.3 with the local Rsvg bindings.
Hash verification and scoring use only the standard library.

| Fixed population | Count |
| --- | ---: |
| Unique lines of 3, 4, 5 and 6 words | 32 each |
| Word occurrences in 128 lines | 576 |
| Bengali / Latin / mixed / neutral words by strong script | 297 / 262 / 2 / 15 |
| Words containing decimal digits / with leading zeroes | 52 / 22 |
| Blank backgrounds | 32 |
| Distinct images | 160 |

| SHA-256 of file bytes | Digest |
| --- | --- |
| Anonymous input manifest | `2416f2a1bca895c5e1e674a67d2dba3767b23bac7bb06a3128b484e35c060c3a` |
| Ordered private references | `56ca72943a633d8c3a813d07fa44c02891bb397bafd62a8c47b769100b602120` |

These crisp, horizontal invented lines share the training character
inventory and font families. Several contexts repeat words. A pair is
the sampling unit. Even with no exact line or PNG overlap, common words
can be familiar. Neither the small subgroups nor these layouts establish
performance on scans, handwriting, longer pages or customer documents.

## Freeze and one-use procedure

Keep `STAGE` and `RUNS` owner-only (0700) and outside Git. Create the former once
at a fresh path. Before locking, compare its sorted `labels.sha256` and
`images.sha256` with training and development inventories. Use only
hashes of positive NFC labels in UTF-8 and hashes of all image files.
Record the intersections. Resolve any collisions before inference.

```sh
umask 077
CHECK_PRINTED_RENDER=1 python3 -B -m unittest discover -s eval -p test_printed_evidence.py
python3 -B eval/printed_evidence.py prepare "$STAGE"
python3 -B eval/printed_evidence.py check "$STAGE"
python3 -B eval/printed_evidence.py lock "$STAGE" --model "$TAG" "$MODEL_SHA"
```

Supply the independently verified checkpoint SHA-256. For a paired
comparison add `--model "$CONTROL_TAG" "$CONTROL_SHA"` to that same
lock command. Choose all training, decoding and detection settings and
one primary checkpoint plus at most one distinct control before the
first prediction. Record the printed lock digest independently. Do not
select checkpoints, tune thresholds, change labels or repeat inference
after seeing answers. The lock binds roles, script, input, references
and score convention within a trusted workflow. It cannot attest that a
particular server loaded those weights.

Transfer only `inputs/`. Its ordered `manifest.jsonl` records have keys
`id`, `img`, `image_sha256`, `width`, `height`. Both digests identify
the PNG bytes. For each tag return these files in `RUNS/TAG/`.

* `predictions.jsonl` echoes the five identity fields on each row in
  order and adds only `words` or a nonempty `error` string. Each of
  at most 256 words has exactly `text`, `box`, `score`. Text has up to
  256 Unicode characters with no whitespace or control characters.
  Use integer, in-image half-open pixel bounds `[left,top,right,bottom]`
  from the original top left. A region whose best reading is empty
  stays in the list with its own score. No regions means an empty list.
* `summary.json` supplies `tag`, `model_sha256`, `score_kind` set to
  `ctc`, `input_sha256` of the exact manifest bytes and
  `predictions_sha256` of the returned JSONL. A score is the raw CTC
  probability of the decoded string given that proposed crop, in [0, 1].
  Preserve it without length normalization, thresholding or recalibration.
  Decimal scores must lie in range before conversion to floating point
  and retain the same numeric value when converted back to decimal.

```sh
python3 -B eval/printed_evidence.py score "$STAGE" "$RUNS" --lock-sha "$LOCK_SHA" > "$PRIVATE/report.json"
```

The first score commits both returned file hashes per model to an
owner-only receipt before examining the answers. Only identical bytes
can be rescored. A changed input, script, role or checksum stops scoring.
Missing, malformed, duplicate, unknown, reordered, changed-identity and
explicit error records appear in the audit. Affected known images with
no unique valid record fail with zero regions, including no blank credit.
Unique valid rows are joined by identity even if out of order. Malformed
JSON and unknown IDs are counted separately from missing images. Any
such protocol defect sets `complete` false. Treat incomplete metrics as
diagnostics only, since unusable records cannot supply false positives
or scores.

## Metrics

* Match within each image using half-open intersection over union
  **at least 0.5**. Maximize the number of one-to-one matches, then
  total exact rational overlap. Break ties by the lexicographically
  earliest list of prediction and reference index pairs. Text and
  confidence never break ties. Count missing, extra, empty and misread
  regions. Localization and joint precision use all emitted regions,
  including extras on blanks. Recall uses all reference words.
* Exact text is case-sensitive NFC. Whole-line text compares the ordered
  list of words. Location requires every reference matched without
  extras. Order further requires the matched indices to follow the
  original sequence. Report inversions even on partial sets. Joint
  success requires all three. Empty recognized regions may localize
  correctly and always fail transcription. Blank region, visible text
  and invented-number counts use the same 32 negative images.
* On each reference word containing digits, compare the ordered Unicode
  decimal characters and their per-digit values separately. A missing
  match fails both. Count changed script with the right values, exact
  deletion of a leading zero from a multi-digit value and unexpected
  digits in other words or extras. Ignoring nondigits applies only to
  these diagnostics. Report reference script, edit category, face,
  size, weight and contrast separately.
* For each edited pair report localization, both target words read
  correctly, changed versus identical nonempty readings, unchanged
  context correctness and both entire lines correct. Include the blank
  conjunction for the 32 groups that have one. With two models, compare
  primary minus control success, gains and losses. Resample whole pairs
  with replacement 2,000 times using seed 9180, including their word
  denominators. Use sorted draws 51 and 1,950 as descriptive 95% bounds.
* On matched crops report wrong words by raw score, their mean and
  maximum score, Brier score and count-weighted absolute calibration
  gaps. Bin edges are 0, .01, .1, .25, .5, .75, .9, .99, 1 with the last
  interval closed at 1. Count extra proposals separately in the same
  bins. Missing regions have no score. Undefined rates are null. The
  probabilities condition on detected crops and omit detection risk.

## Remaining Reader and AI Gateway requirements

Reader `f7fbb54`, `reader/engine.py` requires page and copy identity,
nonempty lines, nested nonempty words, script tags, confidence and
contained bounds for both levels. Line calls need one crop-relative line.
Reader also needs the mapping to the prepared and original page.
This test supplies no line confidence, model script fields, transform,
page identity or accepted representation for empty regions and blanks.
The script groups here describe reference text only.

Gateway `836d5dc2eb`, `gateway/comptech/reader_backend.py` checks the
approved model and completion envelope with measured usage and normal
termination. The [local contract checks](READER-BODY-PROBE.md) also
require authenticated callers, image approval, deadlines, receipts and
accounting. A CTC probability cannot supply an approved product
confidence or token count. There is no service, release, Gateway call
or product acceptance test in this protocol.
