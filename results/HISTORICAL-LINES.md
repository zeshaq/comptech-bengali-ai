# Historical line diagnostic

These are the two previously evaluated [real-document rounds](FINETUNE-V2-RESULTS.md).
Use them only for a private, paired comparison on the workstation. They
already informed earlier model decisions. Keep them out of training,
tuning, checkpoint selection and release decisions. Do not transfer
crops, private manifests, hashes or predictions to any other machine,
service, repository or log. Anonymous filenames do not redact pixels.

**Workstation result.** Stock handwriting v1 made the fewest grapheme
edits across both rounds, 602 against 4,299 reference graphemes.
Only 51 of 170 lines were exact. It changed digits on 30 of the 44
lines containing digits. [Full results](#completed-workstation-study)
include all failures, both normalization rules and a separate check
of the effect of capped answers.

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

CPU process peak RSS was 2,939 and 5,348 MiB respectively, rounded up.
The two sets of normalized handwriting answers were **180 grapheme
edits apart**, even though their reference error totals differed by
only 23. Output token counts changed on 46 handwriting lines and one
printed line. A change this large can obscure a small training effect.
Do not transfer the workstation scores to an L40S service estimate.

## Completed workstation study

The seven runs on 17 December 2026 used `dceb788`. The launcher
restarted after an interruption with the original lock. The final
scorer checked all seven completed runs, their order, software, inputs,
adapters and prompt lengths under that same lock. The measured times
below sum the warm batches for each completed run. They exclude the
interruption, model load and warmup. Peak RSS is per process, rounded
up to MiB.

Base and v1 are the stock controls. Paired, Fields and Vision denote
the full `paired10`, `fields11` and `vision12` adapters respectively.
**Every capped answer counts in full.** A cap means the model reached
256 generated tokens without an end token. An end token in the last
slot counts as a normal stop.

| Model | Script exact / 170 | Script GER | Legacy exact / 170 | Legacy GER | Caps | Seconds | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 18 | 44.62% | 20 | 35.69% | 2 | 445.24 | 4,633 |
| v1 | 51 | 14.00% | 62 | 12.71% | 0 | 517.95 | 4,884 |
| Paired base | 22 | 38.45% | 22 | 32.96% | 1 | 448.78 | 4,772 |
| Paired v1 | 36 | 28.38% | 43 | 27.74% | 2 | 551.77 | 4,797 |
| Fields base | 22 | 48.17% | 22 | 48.90% | 3 | 413.65 | 4,681 |
| Fields v1 | 40 | 29.08% | 47 | 28.46% | 2 | 444.86 | 4,757 |
| Vision base | 24 | 38.24% | 24 | 38.22% | 2 | 373.73 | 4,821 |

Removing all six conflicting labels together left v1 at **539 edits
in 4,232 graphemes**, with 50 of 164 lines exact. With only the 129
high-confidence labels in that subset, v1 had 360 edits in 3,489
graphemes and 42 exact lines. Stock v1 and Paired base each returned
different normalized readings on one of the three identical-image
pairs under both scoring rules. All other runs agreed within every pair.
Repeating the first batch checks that batch alone. Identical pixels
elsewhere can have different batch companions.

### Error counts on all 170 lines

Cells with a slash show **script / legacy** counts. Code point denominators
are 6,582 / 6,461. Both rules found 413 reference conjuncts and the
same number correct per model. A raw answer counts as empty if it
contains only whitespace or no characters. Normalization can also
remove every character in a nonempty answer.

| Model | Code point edits | Correct conjuncts | Raw empty | Empty | Low overlap | Digit value changed | Script alone | Digits introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 2548/2120 | 232 | 0 | 0/2 | 12/9 | 20/13 | 6 | 3/9 |
| v1 | 844/775 | 336 | 0 | 0/0 | 6/6 | 18/14 | 12 | 0/0 |
| Paired base | 2159/1884 | 239 | 1 | 1/2 | 11/9 | 18/13 | 10 | 7/8 |
| Paired v1 | 1514/1452 | 330 | 0 | 0/1 | 9/8 | 17/14 | 16 | 8/10 |
| Fields base | 2642/2613 | 240 | 0 | 0/2 | 15/13 | 18/12 | 10 | 6/8 |
| Fields v1 | 1573/1510 | 329 | 0 | 0/0 | 9/9 | 19/15 | 14 | 6/9 |
| Vision base | 2324/2278 | 261 | 1 | 1/4 | 14/10 | 17/12 | 12 | 6/7 |

Value changes and changes of script alone count lines among the
44 / 24 digit-bearing references. Introduced digits count lines among
the other 126 / 146. The legacy rule recorded zero script-only changes
for every model. For example, v1 changed decimal values on 18 of 44
script-preserving references and changed only the digit script on 12
more. The legacy view reports 14 changes on a different set of 24.

### Grapheme edits by group

Each reference and model column gives **script / legacy** counts.
Divide a model's edits by the corresponding reference count for pooled
GER. Insertions can push GER above 100%. Groups overlap. All round two
rows are conflict-free. The final six rows partition round two.

| Group | Lines | Pages | Reference | Base | v1 | Paired base | Paired v1 | Fields base | Fields v1 | Vision base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 170 | 23 | 4299/4178 | 1918/1491 | 602/531 | 1653/1377 | 1220/1159 | 2071/2043 | 1250/1189 | 1644/1597 |
| Round one | 46 | 9 | 758/704 | 626/590 | 313/270 | 619/602 | 835/807 | 877/860 | 852/826 | 297/264 |
| Round two | 124 | 14 | 3541/3474 | 1292/901 | 289/261 | 1034/775 | 385/352 | 1194/1183 | 398/363 | 1347/1333 |
| Conflicts | 6 | 3 | 67/67 | 74/74 | 63/63 | 65/65 | 81/81 | 54/54 | 86/86 | 58/58 |
| Round one without conflicts | 40 | 9 | 691/637 | 552/516 | 250/207 | 554/537 | 754/726 | 823/806 | 766/740 | 239/206 |
| All without conflicts | 164 | 23 | 4232/4111 | 1844/1417 | 539/468 | 1588/1312 | 1139/1078 | 2017/1989 | 1164/1103 | 1586/1539 |
| High without conflicts | 129 | 19 | 3489/3416 | 1182/1129 | 360/302 | 1280/1010 | 985/939 | 1706/1684 | 1002/957 | 1261/1227 |
| High | 134 | 19 | 3541/3468 | 1233/1180 | 407/349 | 1331/1061 | 1048/1002 | 1746/1724 | 1068/1023 | 1306/1272 |
| Medium | 36 | 10 | 758/710 | 685/311 | 195/182 | 322/316 | 172/157 | 325/319 | 182/166 | 338/325 |
| Round one high | 36 | 9 | 540/496 | 510/480 | 207/169 | 515/502 | 768/743 | 775/762 | 766/744 | 212/186 |
| Round one medium | 10 | 6 | 218/208 | 116/110 | 106/101 | 104/100 | 67/64 | 102/98 | 86/82 | 85/78 |
| Round two high | 98 | 10 | 3001/2972 | 723/700 | 200/180 | 816/559 | 280/259 | 971/962 | 302/279 | 1094/1086 |
| Round two medium | 26 | 4 | 540/502 | 569/201 | 89/81 | 218/216 | 105/93 | 223/221 | 96/84 | 253/247 |
| Typed | 29 | 3 | 1341/1339 | 174/172 | 24/19 | 80/79 | 46/41 | 438/437 | 87/83 | 400/399 |
| Clean | 48 | 5 | 1356/1329 | 468/454 | 102/89 | 368/363 | 158/142 | 436/428 | 164/145 | 337/329 |
| Hard | 29 | 3 | 554/546 | 506/135 | 106/102 | 183/181 | 104/101 | 185/183 | 88/85 | 490/485 |
| Table | 6 | 1 | 84/54 | 7/7 | 8/2 | 15/15 | 12/3 | 10/10 | 11/2 | 9/9 |
| Other (4) | 4 | 1 | 150/150 | 113/113 | 24/24 | 104/104 | 33/33 | 103/103 | 37/37 | 82/82 |
| Other (8) | 8 | 1 | 56/56 | 24/20 | 25/25 | 284/33 | 32/32 | 22/22 | 11/11 | 29/29 |

The eight-line group shows how sensitive totals can be to scoring
rules. Paired base had 284 script-preserving edits against 56 reference
graphemes there, compared with 33 under the legacy rule. No answer
in that group hit the cap. Keeping both normalizations exposes this
difference without attributing a cause to a particular reading.

### Paired results

Changes are in GER percentage points. A negative change means fewer
edits. The script and legacy changes use all 170 lines. The final
two columns use the 124 second-round lines with script preserved and
the 14-page resampling procedure above. Gains and losses count exact
lines under the script-preserving rule.

| Comparison | Gained/lost | Script change | Legacy change | Round two change | Round two 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base → v1 | 39/6 | −30.61 | −22.98 | −28.33 | [−54.51, −11.53] |
| Base → Paired base | 10/6 | −6.16 | −2.73 | −7.29 | [−33.70, +20.19] |
| v1 → Paired v1 | 2/17 | +14.38 | +15.03 | +2.71 | [+0.99, +5.65] |
| Base → Fields base | 10/6 | +3.56 | +13.21 | −2.77 | [−31.73, +16.99] |
| v1 → Fields v1 | 3/14 | +15.07 | +15.75 | +3.08 | [−0.53, +6.93] |
| Base → Vision base | 11/5 | −6.37 | +2.54 | +1.55 | [−25.93, +24.88] |
| Paired base → Fields base | 1/1 | +9.72 | +15.94 | +4.52 | [−23.94, +25.98] |
| Paired v1 → Fields v1 | 4/0 | +0.70 | +0.72 | +0.37 | [−2.50, +2.92] |
| Paired base → Vision base | 6/4 | −0.21 | +5.27 | +8.84 | [−20.31, +32.39] |

The next counts give errors **introduced / resolved** on the same
170 script-preserving rows. A change between two error types can
resolve one and introduce another on the same line.

| Comparison | Empty | Cap | Low overlap | Digit error | Value | Script alone | Spurious digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base → v1 | 0/0 | 0/2 | 2/8 | 6/2 | 4/6 | 8/2 | 0/3 |
| Base → Paired base | 1/0 | 1/2 | 6/7 | 3/1 | 2/4 | 5/1 | 5/1 |
| v1 → Paired v1 | 0/0 | 2/0 | 4/1 | 4/1 | 2/3 | 5/1 | 8/0 |
| Base → Fields base | 0/0 | 3/2 | 10/7 | 3/1 | 2/4 | 5/1 | 4/1 |
| v1 → Fields v1 | 0/0 | 2/0 | 6/3 | 4/1 | 2/1 | 4/2 | 6/0 |
| Base → Vision base | 1/0 | 2/2 | 7/5 | 3/0 | 2/5 | 6/0 | 4/1 |
| Paired base → Fields base | 0/1 | 2/0 | 6/2 | 1/1 | 1/1 | 0/0 | 0/1 |
| Paired v1 → Fields v1 | 0/0 | 0/0 | 3/3 | 1/1 | 2/0 | 0/2 | 0/2 |
| Paired base → Vision base | 0/0 | 2/1 | 8/5 | 1/0 | 2/3 | 3/1 | 1/2 |

### Post hoc sensitivity to long generations

Twelve cap events occurred on eight distinct rows. None belonged to
the six conflicting rows. Starting from the 164 conflict-free rows,
remove those same eight rows from **every** model. That removes 119
reference graphemes, leaving 156 rows and 4,113 script-preserving
graphemes. The first numeric column counts edits on each model's own
capped rows before the exclusion. All remaining columns use the common
156 rows. This subset depends on model outputs and cannot replace the
prespecified comparison.

| Model | Edits on own capped rows | Common edits | Common exact | Common GER |
| --- | ---: | ---: | ---: | ---: |
| Base | 635 | 1124 | 18 | 27.33% |
| v1 | 0 | 487 | 50 | 11.84% |
| Paired base | 254 | 1214 | 22 | 29.52% |
| Paired v1 | 512 | 597 | 35 | 14.51% |
| Fields base | 855 | 1057 | 22 | 25.70% |
| Fields v1 | 511 | 587 | 39 | 14.27% |
| Vision base | 568 | 907 | 24 | 22.05% |

After the locked `--score` check above, run the following from the
same checkout on the same workstation with unchanged private files.
It recalculates the extra totals in memory. The standard report keeps
every row.

```sh
PYTHONPATH=eval python3 -B - "$TESTSETS" "$WORK/runs" <<'PYTHON'
from pathlib import Path
import sys
import historical_lines as lines
from historical_runs import ADAPTERS, PARENTS, load_run

private, manifest = lines.prepare(Path(sys.argv[1]))
predictions = {
    tag: load_run(Path(sys.argv[2]) / tag / "run", manifest, cpu=True,
                  allow_adapter=tag in ADAPTERS, adapter_parents=(parent,))[1]
    for tag, parent in PARENTS.items()
}
measures = {
    tag: [lines._measure(label, row, lines.hn)
          for label, row in zip(private, rows, strict=True)]
    for tag, rows in predictions.items()
}
keep = [i for i in lines._groups(private)["conflict_free"]
        if not any(rows[i]["caps"] for rows in measures.values())]
assert len(keep) == 156
for tag, rows in measures.items():
    assert sum(rows[i]["g_ref"] for i in keep) == 4113
    print(tag, sum(r["g_err"] for r in rows if r["caps"]),
          sum(rows[i]["g_err"] for i in keep), sum(rows[i]["exact"] for i in keep))
PYTHON
```

**Interpretation.** The ranking changed when capped rows were
excluded. Fields base had 153 more edits than Base on all rows and
67 fewer on the common subset. Both v1 adapters still had more edits
and fewer exact lines than stock v1 on that subset. In round two,
none of the three v1 runs hit the cap. Stock v1 read 45 of 124 lines
exactly, Paired v1 read 30 and Fields v1 read 34.

**Decision.** Keep the historical diagnostic isolated. These reused,
selected crops cannot qualify a checkpoint for Reader, justify an
acceptance threshold or establish page-level performance.
