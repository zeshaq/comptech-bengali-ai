# Historical line diagnostic

These are the two previously evaluated [real-document rounds](FINETUNE-V2-RESULTS.md).
Use them only for a private, paired comparison on the workstation. They
already informed earlier model decisions. Keep them out of training,
tuning, checkpoint selection and release decisions. Do not transfer
crops, private manifests, hashes or predictions to any other machine,
service, repository or log. Anonymous filenames do not redact pixels.

## Scope and integrity

The [historical builder](../finetune/v2/build_real_test.py) selected
deskewed service regions for ground-truth lines and skipped unmatched
regions. The [page study](SCAN-SERVICE-RESULTS.md) reported 129 second-round
lines and five missed by one segmenter. These fixtures have 124. The
crop-only comparison cannot establish exactly which lines were absent
or measure localization, page coverage or reading order. The manifests
also carry prior service readings. They are excluded from the scorer
and differ from the published line benchmark. The service influenced
crop selection, and label independence is unknown.

| Prespecified group | Lines | Pages | Script-preserving graphemes | Legacy graphemes |
| --- | ---: | ---: | ---: | ---: |
| Round one | 46 | 9 | 758 | 704 |
| Round two | 124 | 14 | 3,541 | 3,474 |
| All historical rows | 170 | 23 | 4,299 | 4,178 |
| Excluding conflicting crops | 164 | 23 | 4,232 | 4,111 |
| Excluding conflicts, high confidence | 129 | 19 | 3,489 | 3,416 |

All 170 JPEGs decode. Round one has three identical-image pairs on
three distinct pages. Within each pair the JPEG bytes and RGB pixels
match, yet the two references differ under **both** scoring rules.
Five of these six rows have high-confidence labels. Keep both members
of each pair with distinct observation keys. Report the historical
totals and exclude all six together for sensitivity. Count pairs with
different normalized predictions to reveal possible batch effects.
Do not choose one label based on model output. Round two contains
one repeated reference on distinct crops. Keep both. No byte-identical
or decoded RGB duplicate crosses rounds.

The 134 high-confidence and 36 medium-confidence references use two
spellings for medium. There are no empty normalized references. Retain
punctuation as annotated, including question marks and unmatched
parentheses, before the specified normalization. Do not infer a censor
mask. Recompute conjuncts from normalized text because the manifest
class annotations are placeholders. Report all six second-round groups
separately, with 29 typed, 48 clean, 29 hard, six table and two other
groups of four and eight lines. Confidence and category are constant
within each second-round page. Differences can reflect page composition.

## Workstation interface

[historical_lines.py](../eval/historical_lines.py) does no inference.
Import it from the repository's `eval` directory under Python 3.12
with Pillow. The root is the local `data/testsets` directory. It reads
only the `notes_lines` and `r2_lines` fixtures.

* `prepare(root)` returns paired lists `(private, inputs)` without
  writing. The first holds references and anonymous grouping data.
  The second holds only `id`, `img` and `image_sha256`. The observation
  ID combines the original row ordinal with the image hash. Shuffle
  once with Python seed 1217. Keep that order fixed for all runs.
* `stage(root, destination)` returns the same lists and creates a fresh
  mode-0700 directory outside the sources and Git. It writes unchanged
  JPEG bytes and a final blind `manifest.jsonl` only. Give the local
  benchmark access only to the blind inputs. Keep source and run locks
  private. Reconstruct the labels in memory and verify both lists
  against those locks before scoring.
* `score(private, predictions)` and `paired(private, control, treatment)`
  accept complete ordered lists of benchmark records after separate
  run validation. They check observation IDs, strings, boolean cap
  flags, and image names and hashes when supplied. They return aggregates
  indexed by `script` and `legacy`, then by group. The run owner verifies
  the model, adapter, runtime, prompt, limits, input lock and full
  benchmark evidence before comparison.

## Counting rules

Apply each normalizer to both sides. Use [hw_score.hn](../eval/hw_score.py)
for the script-preserving view, including whitespace, quotation and
punctuation cleanup. For comparability, the second view reproduces
`hn_notes` from the [v2 scorer](../finetune/v2/score_v2.py). It maps
Bengali digits to ASCII, removes bullets, quotes, brackets and certain
leading markers, strips numeric list prefixes and standardizes dashes
and punctuation spacing. A leading decimal can also match that prefix
rule. The two views have **44 versus 24** digit-bearing references
and **120 versus 84** decimal positions.

Count normalized exact lines and pool code point and grapheme edits
using the [project alignment](../eval/gcer.py). Keep capped outputs in
full. Report empty answers before and after normalization, plus caps.
Recompute these counts in every group because the historical scorer
hard-coded zero empties for some summaries. Low overlap means nonempty
normalized output with less than 30% shared character multiset after
removing spaces, divided by the longer nonspace length. Count it over
all observations. It is a warning signal and cannot identify every
fabrication.

Compare the ordered decimal characters without separators, preserving
leading zeros. Separate changes of decimal value from changes of script
alone. Count introduced digits on references without digits separately.
The legacy view cannot expose all such changes.

Paired changes are treatment minus control. Report gained and lost exact
lines and newly introduced or resolved errors. For round two, draw all
14 page clusters jointly with replacement 10,000 times using seed 1217.
Each draw recomputes the pooled GER difference in percentage points.
Report sorted entries 250 and 9,749, zero-based, as a descriptive 95%
interval. The small set of pages, repeated source styles and historical
reuse limit generalization. Do not treat lines as independent writers.
