# Page layout, OCR accuracy and paired GPU load · 17 December 2026

**Keep the printed base for offline printed lines.** Preserve source digit
scripts. The v5 change fixes a reading-order defect on the diagnostic
tables. It does not solve cell spans, handwriting, margins or word geometry.
Neither model is approved for live Reader calls. See the
[Gateway drill](reader-gateway.md) and [printed trials](OCR-GPU-TRIALS.md).

All measurements used the two pinned snapshots, image digest, software
and generation settings in [OCR-BENCH](../docs/OCR-BENCH.md). Printed base
is `1429249a4aff1455812af052e58701cf2462684c`, handwriting v1 is
`89dff80b34cb7c70e914d75deb67d3ab414a3c02`. The benchmark was
`5ea307457ce9f1759e3238ab261bd5ff54892015`, RGB followed by `OCR:`,
BF16, greedy, cache enabled, 256 tokens on L40S. Cold loading and one
warmup batch are excluded. No application service was started.

## Reader holdout

Reader `1237a40150a38675b4d4a2679c03ce43c47225cc` exported six prepared
pages and 28 nonoverlapping lines from `synthetic-line-pages-1`. Only PNGs
and an ID/path/hash manifest went to the inference harness. We ran both
models at batch one with no empty or truncated results. Reader independently
scored the untrimmed outputs at `b7b2178` with its `76d5f92` protocol and
the Bengali AI `b48b057` grapheme scorer. These examples remain excluded
from prompt, model and training choices.

| Model | Input | Bangla grapheme edits / 116 | English word edits / 46 | Mixed line edits / 10 | Exact mixed pages / 2 |
|---|---|---:|---:|---:|---:|
| Base | Page | 64 | 40 | 8 | 0 |
| Base | Lines | 0 | 0 | 0 | 2 |
| v1 | Page | 99 | 40 | 9 | 0 |
| v1 | Lines | 0 | 0 | 4 | 1 |

All four mixed line errors on v1 substituted Latin digits for Bengali
digits. Whole and line inputs together took 3.33 s for base and 3.16 s
for v1. Peak allocations were 1,785 and 1,787 MiB. The crops require
four or five requests per page if sent individually. The trial measured
plain text only. No line or word scores or positions were manufactured.

To reproduce, run `python3 -B -m bench.line_pages.check --export "$INPUT"`
in an isolated Reader archive at the export revision, then from that
private PNG directory create the unlabeled manifest.

```sh
python3 - <<'PY'
import hashlib, json, pathlib
with open("manifest.jsonl", "x") as out:
    for path in sorted(pathlib.Path(".").glob("*.png")):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        print(json.dumps(dict(id=path.stem, img=path.name, image_sha256=sha)), file=out)
PY
```

Manifest SHA-256 was
`1fe54a665223621efe747405c60f8ba3983af5b50502918d69e34521f1713291`.
Run the offline benchmark and use Reader's
`python3 -B -m bench.line_pages.score "$RUN/predictions.jsonl"` at the
scoring revision. The [preflight](../eval/reader_preflight.py) pins both
original prediction digests.

## Legacy v3 and v5 diagnostics

The [trial](../scan-service/eval/layout_trial.py) at `fde2fdf` renders
two fonts per condition. The same eight lines occur on the clean,
dark-edge and scribbled pages. Each grid has four columns, eight rows,
two horizontally merged cells and recurring values. The unit is a source
region, independent of its text. Original-frame polygons are tested for
containment of each source centre. A single match needs one centre in a
crop and no other crop covering that centre. Order inversions count
reversed pairs among those single matches. Centre coverage alone cannot
establish complete ink coverage.

| Condition | Method | Regions | Crops | Single | Combined crops | Unmatched crops | Inversions |
|---|---|---:|---:|---:|---:|---:|---:|
| Paragraph | Each | 16 | 16 | 16 | 0 | 0 | 0 |
| Dark edges | Each | 16 | 16 | 16 | 0 | 0 | 0 |
| Margin scribbles | Each | 16 | 26 | 16 | 0 | 10 | 0 |
| Grid | v3 | 60 | 16 | 0 | 16 | 0 | N/A |
| Grid | v5 before | 60 | 60 | 60 | 0 | 0 | 20 |
| Grid | v5 after | 60 | 60 | 60 | 0 | 0 | 0 |

No missed or repeated centres in any row. V3 combines cells, losing the
individual cell geometry even when the text is correct. V5 first sorted
text in a row by x, then undid that work by sorting on individual glyph
heights. Revision `04d8726` uses the row centre in the final sort.
The cell tag indexes text within the detected row. It does not encode a
merged cell's column span. Rollback for this change is `fde2fdf`.
The service default remains v3.

Page transcription uses all crops in emitted order, joined by spaces.
Pool per-page Levenshtein edits after `gcer.norm`. CP counts code points,
G counts grapheme clusters. Both include spaces. The two model columns
are CP / G edits.

| Condition | Method | CP / G units | Base edits | v1 edits |
|---|---|---:|---:|---:|
| Paragraph | v3 and v5 each | 496 / 320 | 0 / 0 | 6 / 6 |
| Dark edges | v3 and v5 each | 496 / 320 | 0 / 0 | 6 / 6 |
| Margin scribbles | v3 and v5 each | 496 / 320 | 21 / 20 | 27 / 27 |
| Grid | v3 | 322 / 242 | 0 / 0 | 80 / 80 |
| Grid | v5 before | 322 / 242 | 93 / 78 | 115 / 100 |
| Grid | v5 after | 322 / 242 | 0 / 0 | 60 / 60 |

Separate batch-8 GPU reruns over 192 crops per model and revision had
identical multisets of image hashes and corresponding raw text. No
empty or capped responses occurred. The only change was order.
Before/after wall times were 6.87/6.71 s base and 6.64/6.50 s v1,
with peak allocations 1,965/1,975 MiB respectively by model. An
independent review at 0°, ±1.5° and ±3° found full containment of all
300 reference rectangles, unchanged crop bytes and 95 → 0 inversions.
These are regression cases, not a generalization estimate.

Run from the repository root at each revision with Python 3.12,
OpenCV 5.1.0, NumPy 2.5.5 and Pillow 13.0.0 with RAQM. Use a new private
directory. Only the crops folder needs to go to the offline GPU harness.

```sh
python3 -B scan-service/eval/layout_trial.py "$TRIAL"
# Run each model with INPUT="$TRIAL/crops" and batch=8.
python3 -B scan-service/eval/layout_trial.py "$TRIAL" --score "$RUN"
python3 -B -m unittest discover -s scan-service
```

## Concurrent inference

[Paired workers](../scripts/bench_pair.py) at `5fc01c7` loaded one model
per L40S on GPU-1. Both stayed resident. Four interleaved passes alternated
the order of individual and joint windows. Each worker processed the same
128 development lines in batches of 16 per pass and condition. A barrier
followed warmup. Each joint interval runs from the first worker start to
the last finish, including preprocessing and decoding. The measured
overlap totalled 15.25 s. The data exclude transport, queueing and model
initialization. This is offline concurrent inference, not gateway capacity.

| Active workers | Lines | Seconds | Lines/s | Peak allocated MiB per card |
|---|---:|---:|---:|---:|
| Printed base alone | 512 | 15.16 | 33.78 | 2,175 |
| v1 alone | 512 | 16.98 | 30.15 | 2,196 |
| Both | 1,024 | 17.11 | 59.86 | 2,175 and 2,196 |

The identical serial work took 32.14 s, a **1.88×** speedup for the pair.
The independent reviewer checked each paired window against the separate
batch-16 development run. All decoded strings, token counts and truncation
flags matched. Each model differed from its singleton control on one of
the 128 lines. Keep the distinction between batching and concurrency.

For reproduction use the OCR-BENCH container, lock both verified UUIDs
in a consistent order, recheck both are idle, expose both cards, mount
`scripts/` read-only at `/bench` and the development images at `/input`.
Run the following command inside the isolated container.

```sh
/deps/env/bin/python /bench/bench_pair.py --lab /lab --input /input --out /out/run \
    --base "$FIRST_UUID" --v1 "$SECOND_UUID" --batch-size 16 --repeats 4
```
