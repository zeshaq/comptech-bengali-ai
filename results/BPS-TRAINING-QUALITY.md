# BPS2025 numeral quality in training · 17 December 2026

**Review 14 masks before a future paired trial.** They contain a separate
mark that may be removable while retaining the writer's digit. These masks
occur 172 times in 102 training lines. This inspection changed no training
data and used no model outputs, development images or reserved examples.

## Exposure and screening

After the [four-sheet quarantine](BPS-GLYPH-AUDIT.md), 2,659 of 3,044
training lines contain digits. The 281 allowed sheets supplied 2,797
distinct digit JPEGs. The [extractor](../finetune/v2/build_bps_lines.py)
yielded 2,780 distinct opacity masks. The training labels use **2,770
sheet and class pairs in 28,638 positions**, up to 31 times per pair.
All 271 masks in the [short-field experiment](OCR-HAND-FIELDS.md)
already occur in those lines.

We froze the screening rules after inspecting those 271 masks. Measure
positive pixels before resizing. Flag multiple 8-connected components
(146 masks), ink coverage below 13% (57) or above 50% (3), width divided
by height below 0.40 (3) or above 1.50 (105), or at least three enclosed
4-connected background regions of 12 pixels each or more (32). Rules
overlap. Their union covers **289 masks**, 2,974 positions and 1,154 lines.

One reviewer compared each JPEG and its extracted mask in mixed order.
The declared class was visible. Selection and earlier ratings were hidden.
The screen caught eight of nine earlier concerns. All nine retained their
earlier ratings, six with extra ink and three ambiguous.
Controls used the first 20 per class in fixed SHA-256 order among 2,236
unflagged masks outside the earlier 271. These are descriptive judgments
on a selected sample. They cannot estimate the corpus error rate. Different
masks can share a sheet or a training line.

| Reviewed once per mask | Clear | Minor artifact | Extra ink | Ambiguous | Clear label conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flagged, 289 | 117 | 76 | 82 | 14 | 0 |
| Unflagged controls, 200 | 183 | 15 | 0 | 2 | 0 |
| Remaining earlier concern, 1 | 0 | 0 | 0 | 1 | 0 |

The 82 extra-ink masks occur 894 times in 457 lines. A second look
separated 62 distant specks affecting scale or spacing from 20 other
cases including crossed-out digits. Of the 20, 14 have a potentially
separable mark, five have overlapping strokes and one lost faint strokes.
The 17 ambiguous forms could not be confirmed confidently in isolation.
No definite alternate label was identified. Human review can disagree,
especially on small flecks. Do not exclude a glyph solely on geometry.

## Proposed sensitivity check

Have an independent reviewer confirm each proposed component on the 14.
A crossed-out form can exceed the intended digit in area. Keep uncertain
cases unchanged. Reproduce every original training JPEG byte for byte,
then compare that control with only confirmed extra opacity zeroed before
resizing. Preserve the original mask rectangle, writer, positions, random
draws, labels, row order, model parent and update count. Verify unaffected
lines are identical. Freeze both recipes before measuring paired digit
value, script changes, omissions and blank false readings. Keep existing
experiments unchanged.

## Reproduce locally

Use the [short-field environment](OCR-HAND-FIELDS.md) and original printed
training controls. The [CPU audit](../finetune/ocr_adapter/bps_training_quality.py)
prints aggregate counts. Add `--observations "$PRIVATE_REVIEW"` only with
the frozen local annotations to recount visual decisions and exposures.
The screen alone cannot reproduce human judgments.

```sh
python3 -B finetune/ocr_adapter/bps_training_quality.py "$BPS_TRAIN" "$BPS_RAW" "$PRINTED_TRAIN"
python3 -B -m unittest discover -s finetune/ocr_adapter -p test_bps_training_quality.py
```

[BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3) by Md Monir
Ahammod Bin Atique, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Extracted and resized ink for local inspection. Keep individual observations
and contact sheets private.
