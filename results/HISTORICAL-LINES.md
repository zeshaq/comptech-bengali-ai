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

## Locked workstation comparison

The [local driver](../eval/historical_runs.py) runs the following sequence
once. Compare base with v1, each final adapter with its own stock parent,
each field recipe with the same parent's paired recipe and the vision
tail with the paired base. The first two recipes use the
[verified handwriting inputs](OCR-VERIFIED-TRAINING.md). Training
never uses these historical lines.

1. Printed base and handwriting v1.
2. Full paired base and v1 with 512 blank controls.
3. Full field base and v1 replacing 256 blanks with synthetic printed fields.
4. Full base with the last four vision attention blocks adapted as well.

Keep an independent copy of the public training report and measured
Safetensors digest for each adapter. Recheck both against the
[training verifier](../finetune/ocr_adapter/study.py). Freeze all
five digests together with the dataset, group sizes, label denominators,
software and comparison order in the private lock before prediction.
Check both parent packages. Aggregate scoring rechecks the bindings,
strictly increasing run times and the complete ordered inputs.

The [CPU harness](../scripts/bench_ocr_cpu.py) uses native Transformers
5.25.1, PyTorch 2.14.0+cu132, Pillow 13.0.0 and tokenizers 0.23.3 in
the local image pinned in the driver. Its entrypoint runs Python only.
Disable networking, Docker log collection, repository code, Hub access
and GPUs. Use eight CPU threads on cores 42–49 of the workstation,
one interop thread and 18 GiB per container. Use one fresh process per
model, BF16, SDPA, left padding, batch eight, seed 42, greedy `OCR:`
with a 256-token cap and dynamic cache. Repeat the first batch after
warmup and require identical answers and counters.

Run only on the workstation, with owner-only workspace directories
outside Git. The launcher checks for a basic JPEG header and requires
temporary blind inputs. It removes its temporary copies on exit. Keep
the original inputs and private raw results local. The reported times
exclude startup and warmup.

```sh
umask 077
python3 -B eval/historical_runs.py "$TESTSETS" "$ADAPTERS" "$WORK/lock.json" \
    --run "$MODELS" "$WORK/runs"
python3 -B eval/historical_runs.py "$TESTSETS" "$ADAPTERS" "$WORK/lock.json" \
    --score "$WORK/runs" > "$WORK/aggregate.json"
```

Compare the [two development controls](../eval/ocr_cpu.py) by identical
input pixels and batch order before interpreting the private results.
Hardware, Torch, Transformers and supporting libraries changed together.
Use the workstation controls for all paired private comparisons. Keep
estimates from historical services and GPU development runs separate.

## Development runtime checks

Both controls used batch eight with the same image checksums, order,
prompt, parent revision, BF16 format and token cap. The earlier GPU
runs used PyTorch 2.8.0 and Transformers 5.14.1 on an L40S. Both
workstation runs used the [CPU comparison](../eval/ocr_cpu.py) from
`bbbfcc2` on a Xeon Gold 5420+. Their first warm batch reproduced exactly.
All 627 prompt lengths agreed between runtimes. Neither runtime had
an empty or capped response on either control.

| Set | GPU → CPU exact | GPU → CPU grapheme edits | Changed raw / normalized lines | GPU → CPU warm seconds |
| --- | ---: | ---: | ---: | ---: |
| Base print, 128 lines | 113 → 113 | 17 → 17 of 2,596 | 2 / 2 | 5.12 → 135.52 |
| v1 handwriting, 499 lines | 311 → 321 | 488 → 465 of 11,850 | 67 / 66 | 30.62 → 1,150.72 |

CPU process peak RSS was 2,939 and 5,347 MiB respectively, rounded up.
The two sets of normalized handwriting answers were **180 grapheme
edits apart**, even though their reference error totals differed by
only 23. Output token counts changed on 46 handwriting lines and one
printed line. A change this large can obscure a small training effect.
Do not transfer the workstation scores to an L40S service estimate.
