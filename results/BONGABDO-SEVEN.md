# Seven frozen OCR models on the same Bengali pages

## Prespecified comparison · 17 December 2026

Measure how the [seven previously locked models](BN-UNUSED-PAGES.md)
transfer to the [existing 111-page comparison](BONGABDO-PAGES.md).
This diagnostic reuses previously evaluated pages. Keep these images,
references, outputs and results out of training, model selection, prompt
choice, layout tuning and application release decisions.

| Run directory in order | Parent | Change from stock |
| --- | --- | --- |
| `base` | base | None |
| `v1` | v1 | None |
| `paired10-base-full` | base | Text adapter |
| `paired10-v1-full` | v1 | Text adapter |
| `fields11-base-full` | base | Text adapter with printed fields |
| `fields11-v1-full` | v1 | Text adapter with printed fields |
| `vision12-base-full` | base | Text and visual attention adapter |

The [CPU tool](../scan-service/eval/bongabdo_seven.py) checks the exact prior
model lock against its published SHA-256, then checks the five adapter
files, their full training reports and the two parent identities. It pins
the existing benchmark and adapter entry point. Choose one reserved L40S
for all seven new runs. This device can differ from the previous study.

## Inputs and execution

Use only the original `crops/` from the [frozen page protocol](../scan-service/eval/BONGABDO.md).
The 1,752 distinct PNGs account for 1,664 v3 and 1,708 v5 crops, including
1,620 shared. Eighty pages have identical ordered lists. Keep `order.json`,
the source corpus, both locks and all results on private storage. No new
segmentation, text correction or image conversion before the benchmark.

On the workstation set `PAGES` to the original stage containing `crops/` and
`order.json`. Set `ADAPTERS` to the local root of five tag directories, each
with `adapter.safetensors` and `training.json`. Set `PRIOR` to the original
seven-arm lock. Use a new `LOCK` path in an owner-only directory outside
Git, separate from the frozen inputs. Review the private lock and digest
before running any inference.

```sh
umask 077
S=scan-service/eval/bongabdo_seven.py
python3 -B -m unittest discover -s scan-service -p 'test_bongabdo*.py'
python3 -B "$S" lock "$PAGES" "$ADAPTERS" "$PRIOR" "$LOCK" --gpu "$GPU_UUID"
python3 -B "$S" validate "$PAGES" "$ADAPTERS" "$PRIOR" "$LOCK" --lock-sha "$REVIEWED_SHA"
```

Follow the [isolated benchmark procedure](../docs/OCR-BENCH.md).
Stage the frozen anonymous crop directory read-only as `CROPS`. Verify
the three inference scripts against the lock and each adapter and report
against its corresponding digest on the host. Use one fresh offline
process per row in the table, with its own output directory. Use the
following arguments inside the isolated runtime, choosing the stock
command for the first two rows and the adapter command for the last five.

```sh
python -B scripts/bench_ocr.py --lab "$LAB" --model "$parent" \
  --input "$CROPS" --batch-size 8 --out "$RUNS/$tag"
python -B finetune/ocr_adapter/predict.py --lab "$LAB" --model "$parent" \
  --input "$CROPS" --batch-size 8 --out "$RUNS/$tag" --adapter "$ADAPTERS/$tag"
```

Use RGB, `OCR:`, BF16 greedy decoding, seed 42, ordinary dynamic cache
and a 256-token cap. The runner records 219 measured batches after
warmup, with SDPA on both paths. Restore the parent by discarding the
process. The summaries identify the benchmark and adapter weights.
Check wrapper and merge code separately because the summaries omit their
digests.

Return the seven sets of `summary.json`, `batches.jsonl` and
`predictions.jsonl` privately under the same run tags. On the workstation
validate all runs before reading any reference. Only `score` opens the
local release, verifies its 223 file hashes and joins the page references.

```sh
python3 -B "$S" validate "$PAGES" "$ADAPTERS" "$PRIOR" "$LOCK" \
  --lock-sha "$REVIEWED_SHA" --runs "$RUNS"
python3 -B "$S" score "$PAGES" "$ADAPTERS" "$PRIOR" "$LOCK" \
  --lock-sha "$REVIEWED_SHA" --runs "$RUNS" --source "$BONGABDO" --workers 4
```

## Interpretation

* `runs` reports timing, peak memory, tokens, empty answers and caps for
  each union of 1,752 crops. There is no separate v3 or v5 timing.
* `pages` reports both layouts per arm. Join predictions with one space
  in detected order. Apply only `gcer.norm` to both sides. Count every
  occurrence including empty and capped answers. Pool edits over 105,615
  code points, 67,844 grapheme clusters and 16,792 words. Identical text
  pairs can share edit calculations. Count caps separately per page and
  layout even when the reconstructed strings match.
* `models` compares stock v1 minus base, each adapter minus its own stock,
  fields minus text for each parent and vision minus text for base.
  `v5_minus_v3` compares layouts within each model. Negative edit deltas
  mean fewer errors. Report percentage point changes and page outcomes.
  Keep pages with a cap on either side in the pooled comparison and show
  their signed contribution to the grapheme edit difference.
* Use the original 2,000 joint writer-group resamples, seed 1217, for
  descriptive 95% percentile intervals on pooled grapheme error changes.
  The 49 labels may conflate or split writers. Repeated wording, shared
  crop predictions and multiple comparisons limit inference. A page
  transcript cannot isolate cause, certify geometry or tell whether an
  empty crop was correctly rejected.

Source [Bongabdo](https://archive.ics.uci.edu/dataset/894/bongabdo),
Ayanabha Ghosh, UCI 2023, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes were automatic segmentation and PNG re-encoding for the original
study. Keep the [models and derivatives offline](../docs/MODEL-OPERATIONS.md).
