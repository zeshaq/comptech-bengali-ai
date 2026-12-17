# Printed line spacing study

Freeze a classifier and all calibration choices on **fit** before scoring
**test**. Transfer only each split's `inputs/` directory for inference.
Each anonymous row holds `id`, `img`, `image_sha256`, `width`, `height`.
The sibling local `manifest.jsonl` uses the existing boundary reference
fields, including group, text, ordered half-open ink boxes and factors.
Always compare and resample by group. The images within a group repeat
the same text, typeface, glyph masks, background dimensions and baseline.

## Design per split

| Words | Groups | Spacing views | Images with two papers |
| --- | ---: | --- | ---: |
| 0 | 96 | None, truly blank and ruled | 192 |
| 1 | 96 | Regular, no cut needed | 192 |
| 2 | 96 | Regular, middle, narrow | 576 |
| 3–7 | 480 | Regular, middle, narrow, uneven | 3,840 |

Each split totals 4,800 images, 768 groups, 672 distinct positive lines,
2,688 word families and 20,544 printed word occurrences. Half the
multiword groups mix scripts. The four paired Noto faces use RAQM at
22–46 px. Cross each positive line with plain paper and one marked
sheet (frame, rule, dust or crease). Assign a single ink intensity per
group, balanced across lengths, faces and script modes. Strong, moderate
and weak subtract 128–160, 73–104 and 27–54 levels at full coverage.
Contrast comparisons are between groups. Paper and spacing comparisons
are paired within groups.

Measure empty columns after applying opacity and trimming the masks.
For the same glyphs, regular gaps exceed middle gaps which exceed
narrow gaps. For three or more words, randomly pair gap positions and
replace each pair of middle gaps by one narrow and one regular gap
with the same sum. An unpaired gap stays unchanged. Compare uneven
against middle at **identical outer ink extent** on these groups.
Compare the other three spacings on lengths two through seven.
Keep the single-word and blank controls separate.

| Count including paired repeats | Fit | Test |
| --- | ---: | ---: |
| Digit words | 5,994 | 5,964 |
| Leading ASCII zero | 1,176 | 1,078 |
| Leading Bangla zero | 1,090 | 1,214 |
| Words containing virama | 2,448 | 3,320 |
| Narrow gaps of 1–2 px out of 4,032 | 2,048 | 2,054 |

## Exclusions and limits

[The renderer](spacing_render.py) reads 20 pinned sorted SHA-256 lists.
It recreates the earlier original, supplemental and confidence word
plans in memory, checks the label sets and adds both prior boundary
family lists. The guard covers 108,141 distinct prior families. Family
identity ignores case, outer punctuation and numeric formatting,
including script and leading zeros. Fit and test also partition the
invented lexical components. Prior receipt and independent evidence
lists cover complete labels and image hashes only. No prior examples
or predictions enter rendering. Shared fonts and invented components
from earlier generators limit generalization to real print.

The input loader verified every PNG. All 9,600 decoded rasters are
distinct. Subtracting each fixed paper reproduced every word's ink
extent and the same glyph mask across all paired views. No text
touches another word's box. These are checks of the images only.

## Independent replay

Use Python 3.12.3, Pillow 10.2.0, RAQM 0.10.1, FreeType 2.13.2,
HarfBuzz 8.3.0 and the pinned local fonts. Use a fresh private folder.

```sh
umask 077
cd finetune/printed_words
python3 -B -m unittest test_spacing_render test_boundary_render
L="$HOME/bengali-lab-1217"
D=$(mktemp -d "$L/spacing-replay.XXXXXXXX")
python3 -B spacing_render.py "$D/copy" --lab "$L"
diff -qr "$L/spacing39" "$D/copy"
```

| File | SHA-256 |
| --- | --- |
| summary.json | `d341b7fd6e9c7699187aa76cf3c8fc744cb4ba5269edf290e4906989c6c9c509` |
| fit/inputs/manifest.jsonl | `4b66c568ab26a809d554ee714736d3321b33670829a2996db1d34adef5227730` |
| fit/manifest.jsonl | `f328ccf4f43e335a107e865867cd30edf7e8ff6542f3bac9f3b0fa51c44bce7e` |
| test/inputs/manifest.jsonl | `3f786f87c81d539ae29a6c1b4e23a5060951d262343d95b28ea66fc8b7fe13a2` |
| test/manifest.jsonl | `bfb409171e1122d8b7148bee2fac2bc134039af227e96c986192fa8c056bce9f` |
