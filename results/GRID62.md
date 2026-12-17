# Reading complete tables with tilted rules and surrounding text

**Closed cells recovered the structure of all 128 table views. The
reader completed only 44.** Those successes came from the same 11
sources in every view. Every failed table contained a mixed-script
number error. Keeping the columns separate fixed a layout problem.
The remaining number errors require a recognition comparison.

## Comparison and budget

Each of 32 new invented sources appears flat, tilted, surrounded by
a title and footer and with both changes. Another two views per source
serve as controls. See the [source protocol](GRID62-PROTOCOL.md),
[observation plan](GRID62-OBSERVATION.md) and
[closed-cell method](../docs/GRID-METHOD.md). Each proposal runs
independently on the original v5 result. Keep every deferral and
every repeated occurrence. No page exceeded 16 logical crops, so raw
and budgeted page endpoints agree.

The primary change was **44 gains and zero losses** in complete
structured table pages versus default v5, or +34.38 percentage points.
Against small grids there were 33 gains and no losses. A success
requires correct text, position, order, membership and structure.
For closed cells every success also had a verified explicit cell
inventory. The previous methods supplied no explicit inventory.

| Tables only | Default v5 | Small grids | Closed cells |
| --- | ---: | ---: | ---: |
| Declared / 128 | 0 | 32 | 128 |
| Logical calls | 698 | 858 | 1,312 |
| Distinct images | 527 | 752 | 688 |
| Crops touching more than one reference line | 352 | 265 | 0 |
| Lines reached by multiple crops | 40 | 32 | 0 |
| Empty cells touched / 64 | 52 | 40 | 0 |
| Whole pages with ordered crop geometry | 0 | 32 | 128 |
| Whole pages with all returned positions and no extras | 0 | 32 | 126 |
| Located words / 2,624 | 2,371 | 2,432 | 2,624 |
| Exact located words | 2,129 | 2,208 | 2,448 |
| Extra words | 639 | 503 | 4 |
| Located lines / 1,312 | 318 | 565 | 1,312 |
| Exact located lines | 281 | 494 | 1,136 |
| Extra lines | 380 | 293 | 0 |
| Exact numeric words / 512 | 259 | 278 | 344 |
| Complete structured pages / 128 | 0 | 11 | 44 |

Each route included every reference word within at least one crop.
Many v5 regions spanned columns. Even when a line has one intact
crop another may intersect it. Each closed-cell line was isolated
in a single crop. All 1,184 physical cells were matched to the right
anchor, span and number of lines, including 64 empty cells, 64 spans
and 64 two-line cells. The minimum cell polygon IoU was 0.98349.
Four word splits on two pages account for the difference between
complete crop geometry and full word placement.

## Tilt and surrounding lines

The small-grid method activated only on the flat bare grid. The
closed-cell method produced each of the following results in both
orientations. All 128 surrounding lines were read exactly.

| View, 32 sources each | v5 calls / exact lines | Small calls / exact lines | Closed calls / exact lines | Closed complete |
| --- | ---: | ---: | ---: | ---: |
| Flat | 136 / 39 | 296 / 252 | 296 / 252 | 11 |
| Tilted | 149 / 38 | 149 / 38 | 296 / 252 | 11 |
| With surrounding text | 200 / 103 | 200 / 103 | 360 / 316 | 11 |
| Both | 213 / 101 | 213 / 101 | 360 / 316 | 11 |

Neither the paired tilt nor the surrounding-text change gained or
lost any whole closed-cell page. Their interaction on this endpoint
is zero. Four of 296 body-line positions changed their returned word
sequence across views. There were 176 wrong body lines across 84
incomplete pages. Of those pages 76 had numeric errors alone and
eight also had other errors. The four views of a source are correlated.
Do not count them as independent evidence.

## Digit script and leading zeros

All 128 pure ASCII and all 128 pure Bengali numeric words were exact
with closed cells. Only 88 of 256 mixed numeric words were exact. Of
168 failures, 90 had the right decimal sequence with different script.
Across all 512 numbers this is 434 correct by value. Both occurrences
of the repeated word were right on 44 pages and wrong on 84. The
two answers agreed literally on **124 pages**, including 80 failures.
Agreement between repeated fields would let those errors through.

Of the 128 leading-zero targets, 24 were literal matches and 94
preserved the entire decimal sequence. All retained a zero value in
the first position, 48 with the right digit script. None was exactly
a single dropped initial zero. The other mixed words had 64 correct
of 128. The repeated entries are the mixed entries. Only those entries
can have leading zeroes. This design cannot isolate those factors.
The [fixed-reader transfer study](GRID69-PROTOCOL.md) keeps the same
boxes to measure the next recognition change.

## Controls and content rejection

All methods used identical control crops, with no new declarations or
cell tags on the 64 controls. The 48 positive controls required 136
calls, giving 400 of 480 correct words, 30 of 240 exact lines and
four exact pages. All four were ruled lists. Neither unruled columns
nor detached rules produced a complete page. On the 16 blank controls
there were 14 with no call and **two ruled sheets with seven false
regions containing text**. Absence of a table declaration does not
protect a blank sheet from spurious readings.

Reader at `0f0e18cd95a66b09354f01d116af5885a710526d` checked the
individual crop responses locally. Thirteen distinct observations
had an empty word. This caused 30 rejected occurrences, including
14 v5 and 13 small-grid table pages and one positive control on each
route. Withholding the full page on any rejection reduced exact table
words to 1,928 and 2,022 respectively. Closed cells had no table
rejection. All three complete table counts were unchanged. A rejected
page gets no reading credit. These content checks contain no live
usage records, caller grants or transport.

## Cost and verification

The [staging code](../eval/grid62_stage.py) created 3,297 unique
occurrence versions. Deduplicating grayscale PNGs within and across
routes reduced the offline observer to 1,357 inputs, including controls.
No input was oversized or masked. The unchanged syllable-27 recognizer
read 4,030 regions and measured 17,256 gaps in 1.634 seconds on one
L40S. Loading took 0.160 seconds. Batch 32 gave median and p95 times
of 37.64 and 46.42 ms. Peak allocated and reserved memory were 299.61
and 852 MiB. Offline reuse of identical inputs cannot reduce the
logical call budget in this comparison.

A second process rebuilt the stage byte for byte. Independent blind
image replay verified every crop, version and original coordinate.
The maximum edge transform difference was below 0.000001 pixel.
A separate scorer matched 702 geometry checks, 12,756 recognition
counters, 132 rejection slices, 30 endpoint contrasts, 120 paired
view checks and 30 interaction checks against the
[scoring harness](../eval/grid62_study.py). No production settings changed.

| Private artifact | SHA-256 |
| --- | --- |
| Crop stage | `50bcd66aecbbf6f824cf3744d961babbb23f3dba5794eb6e2a05cdd999a66ce6` |
| Blind manifest | `cd26506cf5b6b0e5a2ae5f7e6790fc8dd3d440c19ea7a435d8d1f3c6b31a6597` |
| Geometry | `18387d807fd2c1687c0df664b5f7bcf6210ba3ac74329c65edec80f32fa53e85` |
| Observations | `b8fcdaca9be178a2711ef927cb5d7223a5223d6f8350fc9652eaf8628c8858ec` |
| Fitted scores | `4be11f896d156415ab757e6405ffb67c4328b4f7bd3d2a0243462e3733b60a65` |
| Recognition | `bcca7427d59d1db3c8354c422880e0dd8a3bc9f0920b72480d0822eb2c204f4f` |
