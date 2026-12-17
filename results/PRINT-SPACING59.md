# Matched ordinary spacing study 59

## Before rendering or fitting

Test whether varying the spaces in otherwise identical, centered receipt
lines improves ordinary word boundaries while retaining the distinction
between one wide identifier and two adjacent identifiers. This is a new
synthetic development experiment. No routing, model selection, threshold
search, private documents or prior test examples enter it.

### Equal training exposure

Both arms replay the 63,370 original contextual training views and all
8,192 [Expanded code views](../finetune/printed_words/TRACKING.md).
Add 1,024 fresh ordinary lines with four presentations apiece. The
control repeats each compact view four times. The varied arm instead
uses compact, middle, narrow and uneven in order. This tests the entire
spacing mixture, including its different distribution of average widths.

Within a line preserve every word, glyph raster, font, scale, baseline,
tone, canvas and background. Center the ink block in the same canvas.
Only whole-word translations and the associated change in ink span
are allowed. Check all four original-coordinate masks, gap count,
ordered ownership, flags, padding and non-spacing geometry before fit.
Keep only fully valid **training groups**, drawing replacements in their
assigned stratum and accounting for failures. Preserve the 51-candidate
maximum. The private training ledger stays on the workstation.

Use the frozen narrow encoder, contextual head, initial state, batch
256, 14 epochs, seed 1217, AdamW schedule and nonnegative cut rule
from study 52. Verify equal permutations, targets and valid positions
for all 75,658 line presentations per epoch. Only the new supplemental
gap masks, numerical geometry, flags, offsets and receipt may accompany
the earlier training arrays. No recognition inputs enter the fits.

### Separate grouped development

Cross four Noto Sans/Serif faces and weights, four type sizes, four
paper conditions and four code-script patterns over 256 independently
drawn groups. Each group has Bengali, English, mixed and ordinary
numeric receipt bands. Use reusable ordinary terms, invented compounds,
variable word positions and non-code numbers, including purely decimal
words. Render the same four ordinary spacing conditions on each band.
Place narrow spaces in varied slots. Generate paired one- and two-code
intents at two pitches with identical glyphs, equal outer width within
pitch, and a variable slot among other words. Include one blank per
group, half plain and half with a detached rule. Freeze all inputs
independently of outcomes. Keep all development foreground and reading
failures in the denominator.

Run each of 5,376 distinct bands once per method and reader. Only
anonymous L-mode PNGs and the five-key input manifest go to inference.
Cross the four ordinary layouts with the four code views in the local
page maps. Each of the 4,096 pages uses one band of each kind in the
same shuffled order within a group. The maps preserve the original
boxes under vertical placement. These pages test provided line crops.
They do not test discovery of lines on a page.

### Integrity and endpoints

Use new source and image plans and pinned Noto files under SIL OFL.
Screen prior material only through pinned opaque inventories, including
the study 52 and both study 54 editions. Separate training and
development by SHA-256 first byte, respectively 0–95 and 128–159,
for lexical families and literal and zero-stripped decimal sequences.
Protect both code halves and their union, plus ordinary numeric words.
Check aliases padded to 24 digits against earlier inventories, and
verify disjoint labels, families, values and PNGs across the two new
splits. Reused components or fonts and gaps in older inventories limit
any generalization claim.

Measure exact ordinary partitions per distinct band before reading,
counting every missing and extra cut. Report by spacing, language, face
and word role. Preserve losses as well as gains. Separately report
genuine pair separations, joins, single-code splits, numeric-boundary
errors and both negative types. Use the same three frozen mixed readers
and study 52 ordered geometry and NFC exactness endpoints, including
misses, extras and unchanged-box checks. Report complete ordinary lines,
placed words and full pages with every positive band correct and no
negative emission. For paired intervals resample 256 whole sources
2,000 times with NumPy PCG64 seed 5901, pooling all views, page uses
and reader seeds within a draw. Never treat the reused bands or seeds
as independent observations. Require independent review before fitting.


## Reproducing the private stages

The [source assignment](../eval/print_spacing59_keys.py) and
[renderer](../eval/print_spacing59.py) at `7963728` use Python 3.12.3,
Pillow 10.2.0, NumPy 2.5.5, RAQM 0.10.1, FreeType 2.13.2 and HarfBuzz
8.3.0. Use the original pinned fonts. In this workstation environment
the system packages supply Pillow and GI, with NumPy from the local
environment. Only existing opaque inventories are read from older sets.
Set `LAB` to the private parent. The replay commands below check every
file. To reproduce in new owner-only storage, omit `--verify` and set
`T` and `D` to unused paths.

```sh
umask 077
export PYTHONPATH="/usr/lib/python3/dist-packages:$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
T="$LAB/spacing59-train"
D="$LAB/spacing59-dev"
PIN=d979ea61a54b1e0d98a13c63d4009e172b404a0e3f9882117e4d2b76e6ad4712
python3 -B -m unittest discover -s eval -p print_spacing59_test.py
python3 -B eval/print_spacing59.py "$LAB" train "$T" --verify
python3 -B eval/print_spacing59.py "$LAB" dev "$D" --verify \
  --train-inventory "$T/inventories.json" --pin "$PIN"
```

| Artifact | SHA-256 |
| --- | --- |
| Requested training sources | `87f9a23d083926164cc6a58d2b87686210d0a3bf24974b602c19feaf0f6c35b1` |
| Realized training sources | `74fd76221712454993a35d074be2408e49980866a68ea8c69c1f3b903fd965d2` |
| Training `train/hashes.json` | `4f62c8415eb69be8d072eb36e420642abca29b22dd91392a5b82a7446de29456` |
| Development sources | `c73970b70e61743439071f658ad22fa3ad4426d01a3708499b8682286e14daa8` |
| Development `summary.json` | `624115b54bbff364f408ff40fedc85d6bee69cd949b91568192346b84233e748` |
| Blind `inputs/manifest.jsonl` | `4865541d0deac1765224ae4d899d31a4f6eb13a17220f0d0ca3bdb299e10c506` |
| Local `pages.jsonl` | `7134471b8c3cfb0ddf84219d83727492933ce389d930c3c852f351af75a6fbd5` |

Two training groups, one English and one amount, required lexical
redraws after four attempts exceeded 51 candidates. The accepted
replacements retained roles, numeric strings, language, layout factors
and type settings. The four presentations have identical flags and
non-spacing geometry. Every source has 2–51 candidates. The new training
arrays contain 73,340 candidates with 11,776 true spaces. In each
four-row block control uses indices 0, 0, 0, 0 and varied uses 0, 1, 2, 3.
Both fits should therefore consume 1,319,625 real candidates with
206,336 positives per epoch, including earlier replay.

The independent development panel keeps every planned line. Each
ordinary kind has 256 distinct sources across four spacings. Half the
amount lines have a decimal point, the remainder pure decimal digits.
Half the mixed lines include an attached stock reference. Each target
has four surrounding words. Its one or two code regions have explicit
zero-based `code_indices` in the reference only. Of 256 code groups,
128 begin with zero and 32 repeat a half's decimal value. The 128
plain and 128 ruled negatives appear 16 times each. Every positive
line appears on four pages. A page hash covers the concatenated bytes
of the L-mode bands, top to bottom, without PNG headers.

Both stages reproduced byte-for-byte. The seven checked inventories,
including padded aliases, PNG and pixel digests, had no intersections.
The 21,504 unique word occurrences give 86,016 placements. A separate
mask-only check found 103,830 candidates and a gap containing each of
16,384 reference space midpoints. Cutting at those gaps gives the full
ordered partition at box IoU ≥ 0.5 on all 5,120 positive lines. No
negative has foreground. These are geometry ceilings. Purely decimal
words in non-code contexts make a digit-only observation insufficient to
identify a target. Ordinary lines are synthetic register fragments with
shared headings and paired item modifiers, limiting language coverage.


### Scoring contract before inference

The [offline scorer](../eval/print_spacing59_metrics.py) takes the
development root, pinned summary digest, prediction paths and verified
digests. Supply both mappings as method → integer seed → value, with
methods `expanded`, `control`, `varied` and reader seeds 1217 through
1219. Each JSONL must have one strict study 52 observation per blind
key in order. Check training, execution and model receipts separately.

```python
from eval.print_spacing59_metrics import PACK, score

report = score(root, PACK, paths, pins=digests)
primary = report["paired"]["varied-control"]["estimates"]["ordinary_partition"]
```

* The primary contrast compares exact partitions on 4,096 ordinary
  bands. Require every true space midpoint cut, no extra cuts, and an
  ordered IoU ≥ 0.5 match per word with no extra regions. Count
  geometry once and fail on reader-dependent boxes. Role counts
  attribute each space separately to the word on its left and the
  word on its right. Sum one side for a total. Ink isolation requires
  one matched region touching the word's actual ink and no other word's
  ink. A high-overlap fragment can match despite failing isolation.
* The `geometry`, `seeds` and `pooled` tables separate geometry from
  readings. Pooling counts 64,512 distinct-band word readings and
  258,048 placements from three readers. A blank must emit zero
  regions. For each script, `amount/<script>` counts only the amount
  words. `ordinary/amount/<script>` counts their full lines. Decimal
  sequence agreement alone can hide lost punctuation. A script-only
  change preserves all non-digit characters. The raw CTC score ≥ 0.99
  counts are descriptive and have no acceptance role.
* For a metric called `X`, `X_gained` counts changes from zero to one.
  An increase in a split or join is detrimental. Resample by whole
  group as specified above. Report the earlier Expanded baseline as
  a descriptive comparison because it had fewer training presentations.

Independent reconstruction found a width limitation. At the original
ink boxes 507 of 512 whole codes exceed the 248 px nominal content width
after height normalization. Cutting the actual foreground at the true
spaces gives 508. Both counts are zero on the 1,024 separate codes.
`wide_ref` uses the former definition and `wide_match` counts actual
matched output rectangles. Neither implies that a reading is correct.
Code placement also interrupts modifier and item adjacency on 51 of
256 sources and follows a heading without punctuation on 13. Evaluate
these synthetic fragments only as visual and segmentation evidence.
