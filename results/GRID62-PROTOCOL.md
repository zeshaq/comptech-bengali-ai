# Grid 62 · paired development pages

The [earlier comparison](OCR-GRID-RECOGNITION.md) deferred all eight
tables with tilt or surrounding text. This new panel separates the two
changes on identical table bodies. It is synthetic development material.
No training, detector, recognition, threshold selection, Reader or Gateway
exercise belongs to this pack.

## Design fixed before rendering

Each of **32 independent source groups** yields six pages. Keep all six
together in any comparison. There are 128 tables and 64 controls.

* Draw a flat grid once. Compare it with the same grid plus a title and
  footer. Rotate both around the original image center without expansion
  by one signed angle, −4°, −1.5°, +1.5° or +4°. Eight groups use each.
  Keep paper, rules, outer margins, canvas, lexical choices and body
  positions fixed. Rotation includes interpolation. The title and footer
  are separate lines outside the table.
* Cross shapes 2 × 3, 3 × 3, 3 × 4 and 4 × 3 with three binary factors.
  Include or omit a two-slot span, an empty physical cell and a two-line
  cell. Divide spans equally between horizontal and vertical. Use unequal
  row heights and column widths, two text sizes, four paired Noto Sans
  and Serif faces in regular or bold, and varying rule styles. Balance
  the angle, control type, face, shape and three binary factors pairwise.
  Higher interactions and directions of spans are descriptive.
* Each cell line has two words. Invent compounds as fictional place labels
  using fresh Bangla and English word parts. They make no factual claims.
  Repeat one whole mixed-script numeric line at two different anchors.
  Include separate ASCII and Bengali number words in two other cells.
  Keep leading zeros in half the repeated codes. Other entries pair
  a Bangla word with an English word. A single source group can use
  the same spelling across paired pages and in its repeated line.
* Each group also gets two **non-table** pages, flat and at its assigned
  angle. Eight groups each use horizontal ruled lists, aligned columns
  without rules, disconnected vertical dividers and horizontal rules,
  or text-free surfaces. The first three reuse text from their own source
  and preserve its typography. Score those lines in their declared order.
  Empty controls comprise four blank ruled sheets and four sheets with only
  faint paper shading. Each occurs at every angle. Distinguish table
  activation on any control from a false reading on a text-free sheet.
  The target on columns and disconnected rules is conservative deferral.
  They can be ambiguous in real work.

Use Python 3.12, Pillow 10.2 with RAQM and the local pinned OFL Noto
faces. Measure actual ink rectangles after compositing at common word
baselines. Transform continuous half-open pixel edges about the canvas
center, positive angles counterclockwise, y downward. Vertex order is
top left, top right, bottom right, bottom left in source orientation.
The rotated gold polygon maps the unrotated ink rectangle. Resampling
can create a fringe outside it.

Use the 46 [existing opaque inventories](../eval/alpha2_guards.py)
and eight replacement lists for [54b](ALPHA2.md), all SHA-256 pinned.
Read only sorted digests. Exclude exposed word forms, families, line
strings and page PNGs. For six-digit codes check both literal and stripped
ASCII keys in the 128–159 development band and every leading-zero alias
up to 24 places, including pure Bengali and ASCII spellings. For lexical
words use the same band on folded family digests. No historical image,
reference, model or prediction may enter generation. These checks cannot
establish absence from unlisted corpora, hidden strings, normalized
crops or differently formatted historical material.

## Blind and local records

Keep the stage owner-only outside Git. Only `inputs/` is blind.
It contains shuffled `manifest.jsonl` rows with `id`, `img`,
`image_sha256`, `width` and `height`. Each grayscale PNG is named
by its SHA-256 plus `.png`. Keep `summary.json`, opaque output
inventories and `refs.json` local. The last is an ordered array of pages
compatible with the reference fields in [the geometry trial](../scan-service/eval/small_grid_trial.py)
and [the recognition trial](../eval/grid_recognition.py). Their frozen
challenge loaders remain bound to the original material.

* Pages carry `group`, `view`, `kind`, `table`, `blank`,
  `surrounded`, `angle`, `shape`, `affine`, `cells` and
  `lines`. Views are `grid`, `tilt`, `surround`, `both`,
  `control` and `control_tilt`. Only `kind=table` has cells.
* A cell carries zero-based anchor `cell`, `span` as row count then
  column count, `count` of lines and `quad`. Keep every empty cell.
  Read title, row-major physical anchors, lines within each anchor in
  top-down order, then footer. A line carries `ref`, `role`,
  `cell`, `part`, `quad` and `words` as ordered quadrilaterals
  matching the space-separated text. Only role `cell` has an anchor.
  Title, footer and control `item` lines cannot earn cell credit.

## Later comparison

Give methods only blind pixels. Freeze code and mappings before comparing
them. Preserve every occurrence, failure and fallback. Separate crop counts
from distinct images. Compare complete ordered pages and structural tables
at full cost and under a common ceiling of **16 logical crops per page**.
Every reference page fits that budget. An over-budget proposal fails the
budgeted page endpoint. Never choose crops using reference positions or
silently omit a tail. Report observed crop counts and overflow independently.

1. Match lines and words independently over the original page by polygon
   IoU ≥ 0.5. Maximize cardinality, then total IoU, then prefer earlier
   pairs, without text. Count missing, wrong, extra, split, repeated,
   shared, uncovered and inverted items. Check actual crop pixels against
   the method's reading canvas and back-project integer crop bounds with
   pixel-center to pixel-edge correction. Keep rounded detector geometry
   separate. Deferred routes must preserve default ordering and pixels.
2. Require exact literal lines with their own positioned words in order
   and no extras. Also measure exact digit strings including script,
   value ignoring only script, leading zeros, and extra digit readings.
   A complete positive page needs every line and word exactly once,
   correctly placed and in order, including any surrounding text.
3. Structural completion additionally requires exact anchor, span and
   part, all reference word corners in the assigned crop, the entire
   crop in its cell, ordered complete occupied cells and anchor rows,
   no false empty-cell fills and no incorrect tags outside the table.
   Report erroneous table declarations and changed fallback bytes on
   controls separately. Text-free sheets score only absence of spurious
   boxes or text. Do not award them successful reading credit.
4. Pair within source before aggregation. Report gains and losses by
   table view, common body, surroundings, control type and role. Compare
   the tilt change separately with and without surroundings, and the
   surroundings change separately at each tilt state. Show their
   difference of differences. Use whole source groups for any resampling.
   These 32 groups cannot establish real document accuracy or service cost.

## Frozen stage and checks · 17 December 2026

The plan was committed at `0c2f730` before rendering. Use
[the generator and verifier](../eval/grid62.py) from `7892b4b`.
The first stage succeeded and a separate process regenerated all
200 files byte for byte. The source uses Python 3.12.3, Pillow 10.2.0,
RAQM 0.10.1, FreeType 2.13.2 and HarfBuzz 8.3.0 via GI. The imported
guard helpers require NumPy. The render used NumPy 2.5.5. Fonts and
their OFL package notice are checked locally.

```sh
umask 077
L="$HOME/bengali-lab-1217"
P=10397f401b162eea328595458ebdae8be8e6a239b8aded5b40e1fdd9347d97fb
python3 -B -m unittest discover -s eval -p test_grid62.py
python3 -B eval/grid62.py verify "$L/grid62" --lab "$L" --pin "$P"
```

For a fresh replay substitute a new unoccupied directory under the same
owner-only parent and run `stage` without `--pin` first. The Python API
`grid62.verify(root, pin, lab)` takes two paths and the intervening summary
digest. It returns verified page dictionaries in blind order. The
`box` and `word_boxes` fields describe unrotated source edges. Use
`quad` and `words` for matching on the supplied page. The two-row
`affine` maps source edges to those page edges. On blank controls
`surface` distinguishes `ruled` from `unmarked`.

| Views | Pages | Cell lines | Other lines | Words |
| --- | ---: | ---: | ---: | ---: |
| Grid | 32 | 296 | 0 | 592 |
| Tilt | 32 | 296 | 0 | 592 |
| Surround | 32 | 296 | 64 | 720 |
| Both | 32 | 296 | 64 | 720 |
| Non-table, flat | 32 | 0 | 120 | 240 |
| Non-table, tilted | 32 | 0 | 120 | 240 |

The 128 tables contain 1,184 physical cells, including 64 empty,
64 spanning and 64 wrapped. Of 512 numeric word occurrences, 256
mix scripts, 128 use Bengali digits and 128 use ASCII. There are 128
leading-zero targets. These include repeated occurrences. Across all
192 pages, 328 distinct line strings use 656 distinct word types
including 96 numeric codes. No page has more than 15 reference lines.
Controls contribute 48 ruled lines, 96 aligned-column items and 96
items with detached rules. The 16 text-free surfaces have no references.

All five unit tests passed. A separate CPU check verified the 192 blind
identities and dimensions, all flat word bounds and visible ink in each
of the 1,552 rotated word regions. Inverse OpenCV rotation of all 2,920
tilted word, line and cell quads recovered source corners within
0.000001 pixel. Minimum word clearance from a cell edge was 16 pixels.
Differences between each bare and surrounded pair were confined to the
outer bands on all 64 comparisons. The 64 empty cells remained unfilled
in the source designs. No detector or recognizer result informed this check.

| Artifact | SHA-256 |
| --- | --- |
| Summary | `10397f401b162eea328595458ebdae8be8e6a239b8aded5b40e1fdd9347d97fb` |
| Blind manifest | `d0be4ac913a862d65039070f1032f0f2003bd6aab686eb47f6dbd97260fe187d` |
| Local references | `47a3bf88ffd205f1afc11f53b377539e9d4ab498ff25a221c903a5b7d094deb5` |
| Families | `2983f7913a28917471a10b71480df3fabc863a76e905a3810a7d0508a2ceb58e` |
| Images | `426eb37545450bfd4f52622ec7919e3525fc5dd126b44f59cd683c9ca0bc87fd` |
| Lines | `8a71386b86216ead0dd8666864a80b1d6eeddd5519529c98e03bcedb02aa5f12` |
| Decimal keys | `2f3d412db3455514c02f3aec8b23a827335102f4a39884e27d7f6b7f652af78e` |
| Words | `81e1bd5a819bf91aa3cce629808dd8a9a47fcda7bb78ade607d086bd0738f8a5` |
