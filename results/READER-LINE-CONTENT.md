# Reader line content exercise

[Local CPU harness](../eval/reader_line_content.py) for **invented line crops only**.
It exports seven Python modules from Document Reader Git revision
`0f0e18cd95a66b09354f01d116af5885a710526d` into a temporary directory.
The source checkout stays untouched. The harness calls Reader's own
`engine.parse`, `engine.evidence` and `engine.place_line`.

## Run privately

Keep images, inputs, observations, scores and content outside Git in a
private directory. Supply the input manifest digest recorded before
inference. The CLI prints only aggregate counts and input file digests.

```sh
python3 -B eval/reader_line_content.py "$INPUTS" "$OBSERVATIONS" "$SCORED" \
  "$MANIFEST_SHA" --reader "$READER_REPO"
python3 -B -m unittest discover -s eval -p test_reader_line_content.py
```

* `INPUTS` contains `manifest.jsonl` and anonymous grayscale PNGs.
  Each row has `id`, `img`, `image_sha256`, `width` and `height`. The ID is
  the SHA-256 of the PNG bytes and the filename adds `.png`.
* Each `observations.jsonl` row repeats those fields and adds
  `words` (text, box and raw score per word), `extent`, `contrast` and
  `gaps` (left, right and logit). The Pillow check reproduces the
  [ink rule](../finetune/printed_words/ink.py), measured extent, all gaps
  and original half-open rectangles for logits greater than or equal to zero.
* Each `scored.jsonl` row contains only `id`, `word_scores` in region order
  and `line_score`. Scores must be finite numbers from zero to one.
  The line score is null exactly when no regions were reported.
  A record, schema, ordering, geometry or score binding failure aborts the
  exercise. The caller verifies model and calibration provenance separately.

Each crop is a one-line page with the original dimensions. The harness
assigns a unique local crop version before assembly, echoes it in a
page-one content object and checks for exactly one line. The measured
extent bounds the line. The exact word strings are joined by single
spaces. Reader's strong scripts determine Latin, Bengali or Mixed.
Neutral-only strings use Latin. The two levels of calibrated scores pass
through unchanged. The entire crop fails on an empty word, a word over
256 code points, internal whitespace or control characters. These are
local word-profile checks. Unsupported script evidence and content alone
larger than Reader's 256 KiB reply budget also fail. A crop without
regions remains in the denominator as `no_regions`, even on blank input.

## Reuse on recorded bands

```python
from eval import reader_line_content as local

rows = local.validated(inputs, observations_path, scored_path, manifest_sha)
with local.pinned(reader_repo) as engine:
    for item, obs, scores in rows:
        version, top, copy = recorded_band(item["id"])
        placed = local.exercise(engine, item, obs, scores, version, top=top, copy=copy)
```

The caller supplies `recorded_band` and retains private results in memory.
Use a distinct recorded version per occurrence, including repeats. Each
band spans the copy width. Supply `width`, `height`, `clockwise` and
`copy_version` on the copy, plus the recorded `column-shift-v1` transform for
a scan. A matching `engine.scan.ScanMap` can also be passed as `geometry`.
The harness checks each box after the top offset and independently inverts
column shifts and quarter turns into original page coordinates. Catch
`local.Rejected` for a whole-crop refusal. A page replay should discard
partial lines if any required crop fails. The caller owns crop-to-page
pixel identity, order and coverage.

## Limits

The tests use new invented geometry and a typeset Bangla–English line
using installed Noto Sans and Noto Sans Bengali. Scores in unit tests are
synthetic. Integration tests require a local Reader checkout at
`~/comptech-document-reader`. The optional NumPy test compares 256 fresh
rasters with the original extractor. All eleven tests passed locally.

Passing proves local content acceptance and placement for the supplied
crops. It says nothing about recognition accuracy, confidence calibration,
which words were missed or whether a model emits native structured content.
There is no model identity, usage, AI Gateway request, service or grant in
this exercise. End-to-end authorization, artifact eligibility, native
evidence, usage, full response budget, deadlines, cancellation and
reader-owned page processing remain untested.

## Measured model content · 17 December 2026

The scratch recognizer's [calibrated results](PRINTED-CONFIDENCE.md)
were replayed locally through the pinned Reader content code at
`0f0e18cd95a66b09354f01d116af5885a710526d`. The harness supplied crop
versions. Both exercises used distinct line images, before reusing any
shared receipt lines at page level.

| Input | Accepted crops / supplied | Accepted / observed word regions | Rejected crops |
| --- | ---: | ---: | --- |
| Confidence validation | 3,616 / 4,096 | 13,084 / 13,167 | 478 without regions, two with an empty reading |
| [Receipt rasters](RECEIPT-PAGES.md) | 432 / 432 | 1,672 / 1,672 | None |

Of the 478 missing lines, 446 were blanks and 32 contained text. The
two empty readings caused all 83 regions on those two crops to be
discarded. The accepted validation lines comprised 1,314 Bengali,
872 Latin and 1,430 mixed-script lines by Reader's classification.
The receipt rasters yielded 363 Bengali and 69 mixed lines. There
were only 1,670 reference words across these 432 distinct inputs.
Passing every content check can coexist with extra regions and
wrong text. See [the page test](READER-RECEIPT-PAGES.md) for the
separate reading-copy experiment with known rotations.
