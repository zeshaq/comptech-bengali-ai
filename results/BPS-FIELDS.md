# BPS2025 short handwritten fields

## Development protocol · 17 December 2026

Do adapters that see short handwritten numbers preserve Bengali digit
script and distinguish a faint entry from an empty field? Freeze the
[generator and scorer](../eval/bps_fields.py) and both file digests
before any predictions. The primary outcome is **all four views
correct** for a field. Also report positive accuracy, blank abstention
and digit errors separately so a tendency to emit nothing remains visible.

### Source, rights and prior exposure

Adapted from Md Monir Ahammod Bin Atique,
[BPS2025 v3](https://doi.org/10.17632/mt6jfkxprj.3),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The experiment extracts, resizes, recombines and lightens handwritten
digit crops on synthetic backgrounds. Keep attribution with any reuse.
The dataset licence does not change model or Gateway permissions.

Pool the publisher's original folders by sheet. The [project split](BPS-GLYPH-AUDIT.md)
reserves IDs divisible by five. All 41 sheets ending in 1 belong to
development and are excluded from current training. No other sheet
contributes an image. The ID is a contributor proxy. Different sheets
cannot establish different authors.

Of 408 distinct source JPEGs, two yielded no [usable ink](../finetune/v2/build_bps_lines.py)
and 28 had more than one connected component. Directory classes and
filename suffixes agreed on all 408. Selecting from 378 single-component
masks favors clean examples and cannot verify every class label.

Each of the 164 selected glyphs is used in one field. No field repeats
a standalone token from that sheet's earlier 401-line development set.
No three-digit string recurs even as a substring on its own sheet.
However, **163 of 164 sheet-digit pairs** appeared in those composites,
and earlier v2 recipes included current development sheets. These are
new placements of familiar glyphs. Treat outcomes as developmental.

### Matched views

Each sheet supplies one isolated digit and one three-digit number from
different source classes. Twenty numbers start with zero. Among the
other 21, ten contain zero elsewhere. Two sheets have no zero image.
The 82 fields intentionally repeat 24 strings across sheets. The prefix
subgroups describe different sheets and cannot isolate a causal effect.

For each field, keep one background and one location. Use 44-pixel-high
writing at normal contrast, the same ink support at one fifth contrast
rounded to at least one gray level, and a 17-pixel-high rendering at full
contrast. The fourth image is the background alone. Backgrounds use
light grain with no border, a frame or a lower rule. All 328 images
are distinct. The glyphs are real, but the spacing, fields, faintness
and scale are synthetic. No Reader pages or reserved data enter.

### Fixed scoring

* Use the [ordinary development benchmark](OCR-VERIFIED-TRAINING.md)
  with matched settings and verified model identities. Count all 246
  positive and 82 blank occurrences. A cap always fails. Exact requires
  [normalized](../eval/gcer.py) string equality including digit script.
  Also count empty positives, nonempty blanks, caps, and fields lost
  or omitted at faint or small size following exact normal recognition.
* Compare ordered decimal digits with script preserved and again by
  per-digit value. Ignore nondigits only for those two diagnostics.
  Keep leading zeros. Track pure script substitutions and cases where
  dropping the leading zero exactly explains the numeric sequence.
* Report all fields, isolated digits, all three-digit fields and the
  leading and ordinary subsets. For paired comparisons count gains and
  losses individually and improved, tied and worse sheets. Report
  candidate minus control in percentage points. Use 2,000 paired
  bootstrap draws of complete sheets with replacement, seed 7289, and
  the central 95% interval. The small subgroups warrant caution.

### Reproduction

Render with Python 3.12, OpenCV 5.1.0 and NumPy 2.5.5. The source
inventory and prior BPS manifest are pinned. Transfer only `inputs/`
for isolated inference. Keep `refs.json` and the returned runs local.

| File | SHA-256 |
| --- | --- |
| `inputs/manifest.jsonl` | `7ff02a6ff3e0f64bf652a2cd493744e450009bfcd6063a109eea10d3640814c0` |
| `refs.json` | `ec6010bc1f6b91099d7c7ce520b333bd73f7e244867644ccb57dec26c0ba9e5b` |
| Canonical benchmark input | `9a0f8298bc52823ab842375f47aab83e9758a37e41a5cf1294d13deebcb8a0e9` |

```sh
"$CV_PYTHON" -B eval/bps_fields.py "$STAGE" --prepare "$DATA_ROOT"
python3 -B eval/bps_fields.py "$STAGE"
"$CV_PYTHON" -B -m unittest discover -s eval -p test_bps_fields.py
```

With `eval` on the Python path, call `items, refs = bps_fields.load(stage)`.
Validate each run against `items` with [load_run](../eval/score_ocr_lines.py),
checking pinned adapters and hardware independently. Pass the resulting
rows to `bps_fields.score(refs, candidate_rows, baseline=control_rows)`
for aggregate `counts` and `paired` comparisons. Omitting the baseline
returns counts only. Loading and scoring require just the standard library.
