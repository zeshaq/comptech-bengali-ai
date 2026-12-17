# Small ruled grids · prospective CPU experiment

## Challenge freeze · 17 December 2026

The [earlier spotting pages](OCR-SPOTTING-LAYOUT.md) are development
data. Their six 3 × 2 tables exposed row merges. Use them and unit
tests for design. Freeze the offline candidate and scorer in Git before
running either detector on this separate challenge. Report that first
comparison, including every fallback. No prompt, model or service changes.

[Render](../scan-service/eval/grid_challenge.py) in a fresh private folder
with Python 3.12, Pillow 10.2.0, RAQM 0.10.1 and FreeType 2.13.2.
Use the bundled [OFL fonts](../eval/fonts/FONT-LICENCES.md) Hind Siliguri
and Noto Sans Bengali. Both renders produced these SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| `inputs/manifest.jsonl` | `c4d39894eead41e3a8113b94398a309204115b5b95836fe073dd9f1ed54c8c94` |
| `refs.json` | `a1efdb463eae608dcf1715d8b7386cee7f63d06c6cc472266c9051c41799d021` |

```sh
python3 -B scan-service/eval/grid_challenge.py "$CHALLENGE"
python3 -B -m unittest discover -s scan-service -p test_grid_challenge.py
```

The 48 new images and their normalized lines are disjoint from the
development pages. Each condition uses 2 × 2, 3 × 2, 3 × 4 and 4 × 3
slots, unequal widths and heights and varied margins, shading and rule
weights. Shape and style vary together, limiting causal comparisons.

* The 28 positive pages include full grids, omissions, spanning cells,
  wrapped text, faint rules, tilt and surrounding text. Each repeats a
  field in different cells. There are 231 physical cells, including
  eight empty, seven spanning and ten wrapped cells. Score all 241 lines
  and 490 word rectangles, including the eight surrounding lines.
* The 20 controls include plain notices, ruled writing, open borders,
  disconnected junctions and completely empty grids. The open and
  disconnected examples deliberately leave table structure ambiguous.
  The required behavior on all controls is unchanged default v5.

## Predeclared measures

1. Give both detectors only the original pixels. Compare v5 with the
   complete alternative including its unchanged v5 fallback. Reuse the
   [one-to-one polygon matcher](../eval/spotting.py) at IoU ≥ 0.5 without
   text. Count misses, extras, duplicates, inversions and independent
   [center hits](../scan-service/eval/layout_trial.py). A geometrically
   exact page has every line matched in output order with no extras.
2. Also require every associated word rectangle inside its crop and
   each table crop inside its physical cell. For tilted pages rotate
   the original rectangles with the page. For unrotated replacements
   check actual word pixels against the source. Count split or shared
   coverage even when two fields have identical text.
3. For structural exactness require those checks and the zero-based
   anchor row, column, row span, column span and within-cell line index.
   Use row-major anchor order, then line order. Empty slots retain their
   coordinates and receive no crops. Repeating a cell ID is allowed only
   for distinct lines of that same physical cell.
4. Report activations and per-condition results. Count control changes,
   added crops and false splits separately. Deferrals must reuse the
   original v5 regions, order and crop bytes. Treat any changed control,
   incorrect replacement or new missed match as a failure of the
   conservative criterion. Also require a gain in both matched lines
   and structurally exact pages across all positives. Even a pass on
   these invented layouts gives no real-scan or Reader word evidence.

## Candidate and scorer freeze

The [offline candidate](../scan-service/eval/small_grid.py) starts from
the original default v5 result. It defers existing tables and requires
an isolated axis-aligned frame. It finds long horizontal and vertical
strokes by morphological opening and clusters contiguous intersections.
Require continuous sides between junctions, a closed perimeter and a
rectangular partition with 2 or more rows and columns and fewer than
25 slots. Missing interior sides can yield spanning cells. Reject partial
sides, text beyond the frame, ink touching cell edges, tiny fragments
and support confined to one row or column. Inside each cell, keep runs
separated by at least eight blank rows as distinct lines. Bound padding
to two through four pixels. The method assumes bright paper and clean
strokes. It has no general skew, scale or photograph guarantee.

The [paired evaluator](../scan-service/eval/small_grid_trial.py) uses
Python 3.12, OpenCV 5.1.0 on one CPU thread and NumPy 2.5.5. Deferral
requires the original v5 object, unchanged geometry and identical crop
pixels. Compare matched reference sets on each page before pooling gains
and losses. A split means two or more crops overlap the same reference
with positive area. Check all word corners with 0.0001 pixel tolerance.
Check each replacement against the complete original pixel rectangle.
A default cell tag implies unit span and line index zero if unspecified.

On **development**, v5 matched 0/36 cells. All six replacements matched
36/36 in order, with correct IDs, intact ink rectangles and no pixel
changes. The other 22 pages deferred. Run ordinary singleton stock OCR
only on these 36 new occurrences, keeping the six repeated inputs.
The crop manifest SHA-256 is
`8cf79500732f6d44f393e94e91eb05d2abe0f5f7e81876143fc95a15bb468c7c`.
Use the [same OCR protocol](OCR-SPOTTING-LAYOUT.md). Report normalized
exact cells and complete ordered grids, plus exact digit sequences with
and without script identity. Both digit checks retain leading zeros,
ignore separators and exclude capped responses from credit.

```sh
"$CV_PYTHON" -B scan-service/eval/small_grid_trial.py "$PAGES" --crops "$DEV"
# Run scripts/bench_ocr.py for each parent on "$DEV/inputs" with batch size one.
"$CV_PYTHON" -B scan-service/eval/small_grid_trial.py "$PAGES" --crops "$DEV" --score "$BASE_RUN" "$V1_RUN"
"$CV_PYTHON" -B scan-service/eval/small_grid_trial.py "$CHALLENGE" --challenge
```

## First challenge result

The fixture froze at `2d6a355` and the detector and scorer at `f21858d`
before the first comparison. Aggregate JSON SHA-256 is
`12e81670b3a5823076527874e1ebf2ff44bfcd54d2b23e42e1f1d1fdd99c0aaa`.
An independent replay from a fresh render reproduced the report byte for
byte. The trial passed the prespecified criterion. On all 28 positive pages,
matched lines rose from **43 to 173 of 241**. All 130 additional matches
were gains against individual references. No old match was lost.

| Condition (four pages each) | Replacements | v5 matches | Trial matches | Reference lines |
| --- | ---: | ---: | ---: | ---: |
| Full | 4 | 0 | 34 | 34 |
| Empty cells | 4 | 4 | 26 | 26 |
| Spanning cells | 4 | 7 | 27 | 27 |
| Wrapped lines | 4 | 24 | 44 | 44 |
| Faint rules | 4 | 0 | 34 | 34 |
| Tilted | 0 | 0 | 0 | 34 |
| Surrounding text | 0 | 8 | 8 | 42 |

Across all positives, exact geometry rose from 1 to 20 pages and exact
structure from 0 to 20. All 20 replacements passed the structural checks,
including all spans, holes and wraps. They placed 165 of the 233 table
lines in the correct cell and line index, with no ID collisions or altered
pixels. All eight deferred pages retained v5. Only their eight surrounding
lines matched. None of these pages had correct table structure.

* Proposed OCR calls increased from 119 to 201. Misses fell from 198 to 68,
  extras from 76 to 28, order inversions from five to zero and splits
  from six to zero. Both arms had zero duplicate detections.
* Both covered every word somewhere. Word rectangles fully inside the
  crop matched to their own line rose from 94 to 354 of 490. This is a
  containment check. No OCR ran on the challenge.
* All 20 controls deferred with identical regions and crop bytes, zero
  added crops and zero splits. Both arms matched all 24 notice and
  ruled lines, produced no output on four empty grids, and still merged
  68 fields on open or detached rulings into 24 crops.

An independent OpenCV check confirmed 330 contained word rectangles
in the 165 replacement crops and unchanged pixels on all 84 deferred
crops. The [v5 polygon](../scan-service/app/segment_v5.py#L403-L417)
uses rounded coordinates while the actual crop uses integer bounds.
Two reported v5 polygons extended beyond their matched cells. Neither
extension persisted when the reviewer mapped the actual crop bounds
back to the page. The count of repeated centers changed from one to
two, with no change to matches, word containment or the pass criterion.

The remaining weakness is clear on pages with tilt or surrounding text.
Splitting cells also raises the number of potential model calls. These
results support further offline evaluation only.

## Development OCR · six previously studied grids

Both stock parents read the same 36 detected cells on one L40S using
the frozen `f21858d` protocol. All 36 polygons matched in order. The
30 distinct PNGs included six repeated fields, each read twice with
identical output within each model. Neither run had blanks or caps.

| Parent | Exact cells | Exact digits including script | Exact digit values | Exact grids | Page grapheme edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Printed base | 36/36 | 36/36 | 36/36 | 6/6 | 0/374 (0%) |
| Handwriting v1 | 25/36 | 25/36 | 35/36 | 1/6 | 22/374 (5.882%) |

All 11 v1 errors changed both Bengali digits to ASCII. Ten preserved
both values and one substituted a digit. The surrounding text stayed
exact. Each run used 6,237 prompt tokens. Base generated 367 tokens in
3.392 warm seconds and v1 generated 370 in 3.444. These single passes
include processing, generation and decoding and exclude layout work.

The [v5 row crops](OCR-SPOTTING-LAYOUT.md) yielded zero individual cell
matches despite zero base and six v1 page edits. Splitting rows restored
cell boundaries but increased v1 page edits from six to 22. These six
grids informed development. The 48-page challenge remains geometry-only.
Neither checkpoint supplies scored word positions for Reader.
