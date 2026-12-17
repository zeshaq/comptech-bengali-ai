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
