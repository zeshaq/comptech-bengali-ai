# Four views of a table and two controls

## Study 62 · Decisions fixed before running any detector

Use the [frozen page protocol](GRID62-PROTOCOL.md). Compare the default scan-service v5, [small grids](OCR-SMALL-GRID.md)
and the new [closed-cell proposal](../docs/GRID-METHOD.md) on 32 fresh
invented sources. The proposals each receive the same original baseline
and pixels, independently. A deferral must preserve the original order,
tags, angle, crop bytes and masks. Keep all deferrals. Identify a table
from a detector's declared flag alone, without consulting the reference.
Run OpenCV 5.1.0 single-threaded with NumPy 2.5.5. No tuning, training,
service changes or application grants.

For each source render an upright table, tilted table, upright table with
title and footer, and tilted table with title and footer. Pair control
pages upright and tilted. The four control families are ruled lines,
columns, detached rules and blanks. The [generator](../eval/grid62.py)
at `7892b4b` supplied 128 tables with 1,184 cells (1,120 occupied),
64 spans, 64 wrapped cells and 1,312 lines including surrounding text.
There are 240 lines across 64 controls, including 16 blank pages.
Views of one source are dependent. They are development evidence.

| Private input | SHA-256 |
| --- | --- |
| Summary | `10397f401b162eea328595458ebdae8be8e6a239b8aded5b40e1fdd9347d97fb` |
| Blind pages | `d0be4ac913a862d65039070f1032f0f2003bd6aab686eb47f6dbd97260fe187d` |
| Original-coordinate references | `47a3bf88ffd205f1afc11f53b377539e9d4ab498ff25a221c903a5b7d094deb5` |

## What counts

The primary contrast is closed cells minus v5 in complete structured
table pages under a 16-crop budget. Use the [paired scorer](../eval/grid62_metrics.py)
at `cddb786`. Require exact lines and words in original order with
one-to-one polygon IoU at least 0.5, correct membership, no extra crop
or word, a table declaration, correct ownership of all occupied anchors
and rows and coherent tags, spans and parts. Report the additional
requirement of explicit cell polygons, including empties, separately.
Score all 128 tables, also showing small grids versus v5 and both
proposals against each other. Give paired gains and losses. Require
no newly declared tables on controls for a favorable development
result. No pilot follows from this study.

Report layout coverage before recognition, including splits, merges,
source containment, empty intrusions and missing tags. Keep geometry
success separate from correct text. Also report words, both digit
scripts, leading zeroes, order, surrounding lines, full-cost endpoints,
excess calls and paired tilt and surrounding-text effects. For the
interaction subtract both single changes from the combined change on
common occurrences. Count duplicate strings at their own positions.
Separate blank text, blank regions and false declarations.

## Blind observations

Pin v5, small grids, closed cells (`78e2b0a`), the [previous observation
path](OCR-GRID-RECOGNITION.md) and scoring sources. Freeze full-resolution
integer crops from the actual deskewed page, checking the optional v5
rule mask by independent nearest-neighbor reconstruction and whitening.
Use the pixel-edge inverse affine throughout. Independently check the
closed method's exact inverse and source polygons on every activation.
Preserve explicit cell polygons. Count crops outside 4–2048 pixels
wide or 4–256 pixels tall as unsupported with zero recognition credit.
Never resize or clip them to fit.

Only the digest-sorted union of eligible grayscale PNGs and their
five-key manifest goes to the unchanged syllable-27 observer. Preserve
one private version per occurrence even on identical images and reserve
one call for each. No grouping of guesses, extra recognition, threshold
selection or resampling. Verify model and confidence receipts before
scoring. Measure raw projected regions on every page and the effect of
withholding all readings on a page with any unsupported or rejected
crop in the pinned Reader content check. A withheld blank gets no
successful delivery credit. Content checks concern individual crops.
No native usage, table service or live Gateway path is exercised.
