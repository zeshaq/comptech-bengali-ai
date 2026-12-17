# Seven frozen OCR models on the same Bengali pages

**Stock v1 had the fewest code point, grapheme and word errors with
both layouts.** With v5 it made 22,324 grapheme edits (32.905%) and
8,141 word edits (48.481%). No model transcribed a page exactly.
All models produced some text on every page.

Adding text and visual attention adapters to base reduced its v5
grapheme errors by 6,419. That still left 9,699 more edits than
stock v1 on the same 111 pages. Both v1 adapters increased grapheme
and word errors with both layouts. This study reuses the
[historical page set](BONGABDO-PAGES.md). Keep it for diagnosis only.

## Page results · 17 December 2026

All runs used the same 1,752 distinct crops. Error rates pool edits
over 105,615 code points, 67,844 graphemes and 16,792 words. The table
counts empty and capped crop occurrences separately for each layout.
The two layouts share 1,620 crop readings per model. Base and v1
denote stock models. Text, fields and text + vision correspond to
`paired10`, `fields11` and `vision12` in the protocol below.

| Model | Layout | Code point edits (%) | Grapheme edits (%) | Word edits (%) | Empty crops | Capped crops (pages) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base | v3 | 57,793 (54.720) | 38,696 (57.037) | 14,620 (87.065) | 0 | 0 (0) |
| Base | v5 | 57,373 (54.323) | 38,442 (56.662) | 14,658 (87.292) | 0 | 0 (0) |
| v1 | v3 | 34,160 (32.344) | 22,887 (33.735) | 8,246 (49.107) | 0 | 0 (0) |
| v1 | v5 | 33,287 (31.517) | 22,324 (32.905) | 8,141 (48.481) | 0 | 0 (0) |
| Base text | v3 | 54,739 (51.829) | 36,232 (53.405) | 12,579 (74.911) | 0 | 4 (4) |
| Base text | v5 | 54,137 (51.259) | 35,798 (52.765) | 12,549 (74.732) | 0 | 6 (5) |
| v1 text | v3 | 34,646 (32.804) | 23,213 (34.215) | 8,350 (49.726) | 3 | 1 (1) |
| v1 text | v5 | 33,841 (32.042) | 22,707 (33.469) | 8,260 (49.190) | 4 | 1 (1) |
| Base fields | v3 | 54,752 (51.841) | 36,048 (53.134) | 12,555 (74.768) | 0 | 3 (3) |
| Base fields | v5 | 54,309 (51.422) | 35,784 (52.745) | 12,541 (74.684) | 0 | 4 (4) |
| v1 fields | v3 | 34,428 (32.598) | 23,179 (34.165) | 8,401 (50.030) | 1 | 3 (3) |
| v1 fields | v5 | 33,670 (31.880) | 22,677 (33.425) | 8,312 (49.500) | 1 | 3 (3) |
| Base text + vision | v3 | 48,516 (45.937) | 32,258 (47.547) | 11,451 (68.193) | 0 | 3 (3) |
| Base text + vision | v5 | 48,057 (45.502) | 32,023 (47.201) | 11,383 (67.788) | 0 | 4 (4) |

## Paired differences

Each row subtracts the second condition from the first. C, G and W
denote changes in code point, grapheme and word edit counts. Negative
values indicate fewer edits. Changes in grapheme error rate (GER)
and their 95% intervals are in percentage points (pp). The changes
use unrounded counts. The descriptive intervals use 2,000 paired
resamples of 49 writer labels. Page outcomes compare grapheme edits.
The last two columns count pages with at least
one capped answer on either side and split the total grapheme difference
between those pages and all remaining pages. These are whole-page
contributions. They cannot isolate the effect of truncation.

### Model changes within each layout

| Difference | Layout | Δ C / G / W | Δ GER (pp) | 95% interval | Better / tied / worse | Cap pages | Δ G caps / rest |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 − Base | v3 | −23,633 / −15,809 / −6,374 | −23.302 | −28.470 to −18.446 | 104 / 2 / 5 | 0 | 0 / −15,809 |
| v1 − Base | v5 | −24,086 / −16,118 / −6,517 | −23.757 | −28.813 to −19.007 | 104 / 2 / 5 | 0 | 0 / −16,118 |
| Base text − Base | v3 | −3,054 / −2,464 / −2,041 | −3.632 | −4.579 to −2.511 | 93 / 1 / 17 | 4 | +48 / −2,512 |
| Base text − Base | v5 | −3,236 / −2,644 / −2,109 | −3.897 | −4.787 to −2.848 | 94 / 1 / 16 | 5 | −36 / −2,608 |
| v1 text − v1 | v3 | +486 / +326 / +104 | +0.481 | +0.118 to +0.880 | 40 / 11 / 60 | 1 | +31 / +295 |
| v1 text − v1 | v5 | +554 / +383 / +119 | +0.565 | +0.183 to +1.018 | 43 / 10 / 58 | 1 | +31 / +352 |
| Base fields − Base | v3 | −3,041 / −2,648 / −2,065 | −3.903 | −4.873 to −2.897 | 99 / 1 / 11 | 3 | −149 / −2,499 |
| Base fields − Base | v5 | −3,064 / −2,658 / −2,117 | −3.918 | −4.846 to −2.938 | 98 / 1 / 12 | 4 | −140 / −2,518 |
| v1 fields − v1 | v3 | +268 / +292 / +155 | +0.430 | −0.163 to +1.349 | 53 / 10 / 48 | 3 | +193 / +99 |
| v1 fields − v1 | v5 | +383 / +353 / +171 | +0.520 | −0.093 to +1.476 | 50 / 12 / 49 | 3 | +199 / +154 |
| Base text + vision − Base | v3 | −9,277 / −6,438 / −3,169 | −9.489 | −11.700 to −7.277 | 100 / 0 / 11 | 3 | −69 / −6,369 |
| Base text + vision − Base | v5 | −9,316 / −6,419 / −3,275 | −9.461 | −11.650 to −7.209 | 101 / 0 / 10 | 4 | +67 / −6,486 |
| Base fields − Base text | v3 | +13 / −184 / −24 | −0.271 | −1.085 to +0.310 | 60 / 9 / 42 | 5 | −205 / +21 |
| Base fields − Base text | v5 | +172 / −14 / −8 | −0.021 | −0.843 to +0.663 | 58 / 8 / 45 | 6 | −112 / +98 |
| v1 fields − v1 text | v3 | −218 / −34 / +51 | −0.050 | −0.550 to +0.800 | 58 / 19 / 34 | 3 | +165 / −199 |
| v1 fields − v1 text | v5 | −171 / −30 / +52 | −0.044 | −0.577 to +0.841 | 57 / 18 / 36 | 3 | +173 / −203 |
| Base text + vision − Base text | v3 | −6,223 / −3,974 / −1,128 | −5.858 | −7.565 to −4.156 | 96 / 2 / 13 | 4 | −135 / −3,839 |
| Base text + vision − Base text | v5 | −6,080 / −3,775 / −1,166 | −5.564 | −7.359 to −3.631 | 94 / 2 / 15 | 6 | +124 / −3,899 |

* Adding visual attention to the base text adapter reduced grapheme
  edits on 96 pages with v3 and 94 with v5. Its v5 gain of 3,775 edits
  includes 124 additional edits on six pages with caps and 3,899 fewer
  elsewhere.
* Adding printed fields to base text saved 184 and 14 grapheme edits
  overall with v3 and v5. On pages without caps it added 21 and 98
  respectively.
  On v1 the same comparison saved 34 and 30 grapheme edits but added
  51 and 52 word edits. All four intervals include zero.
* Compared with stock v1, the v1 fields run added 353 grapheme edits
  with v5. Three pages with capped answers contributed 199 of the
  increase. The other 108 contributed 154. The overall error count
  rose even though 50 pages improved and 49 regressed.

### Layout change within each model

All rows are v5 minus v3. Eighty pages used identical ordered crops.
The other 31 account for every change. Grapheme edits fell for all
seven models, while word edits rose for stock base. With stock v1,
20 pages improved and 11 regressed. Its 563 fewer grapheme edits and
105 fewer word edits match the earlier comparison.

| Model | Δ C / G / W | Δ GER (pp) | 95% interval | Better / tied / worse | Cap pages | Δ G caps / rest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | −420 / −254 / +38 | −0.374 | −0.818 to +0.044 | 21 / 80 / 10 | 0 | 0 / −254 |
| v1 | −873 / −563 / −105 | −0.830 | −1.569 to −0.191 | 20 / 80 / 11 | 0 | 0 / −563 |
| Base text | −602 / −434 / −30 | −0.640 | −1.238 to −0.122 | 20 / 80 / 11 | 5 | −92 / −342 |
| v1 text | −805 / −506 / −90 | −0.746 | −1.423 to −0.121 | 21 / 80 / 10 | 1 | 0 / −506 |
| Base fields | −443 / −264 / −14 | −0.389 | −0.883 to +0.044 | 18 / 80 / 13 | 4 | +7 / −271 |
| v1 fields | −758 / −502 / −89 | −0.740 | −1.452 to −0.084 | 20 / 80 / 11 | 3 | +36 / −538 |
| Base text + vision | −459 / −235 / −68 | −0.346 | −1.192 to +0.740 | 20 / 81 / 10 | 4 | +254 / −489 |

## Runtime and verification

Each run processed 219 batches of eight after warmup on the same L40S.
The 987.85 seconds across all runs cover 12,264 crop readings and
361,044 generated tokens. The union of crops for each run contributes
once to these totals, including five empty and 18 capped readings
across the seven runs. Generation accounted for 860.75 seconds.
Batch timing also includes loading PNGs, preprocessing, transfer and
decoding. It excludes model loading, warmup, page segmentation, output
file writes and application transport. Each model ran once on the
combined inputs, so no per-layout speed estimate is available.

| Model | Seconds | Generation (s) | Crops/s | Batch p95 (s) | Tokens | Empty / capped | Peak allocated / reserved (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 129.62 | 111.64 | 13.52 | 0.958 | 51,241 | 0 / 0 | 3,288 / 5,594 |
| v1 | 143.26 | 125.26 | 12.23 | 1.045 | 50,430 | 0 / 0 | 3,365 / 5,906 |
| Base text | 138.21 | 120.10 | 12.68 | 1.033 | 52,951 | 0 / 6 | 3,288 / 5,646 |
| v1 text | 146.14 | 127.91 | 11.99 | 1.053 | 50,800 | 4 / 1 | 3,364 / 5,958 |
| Base fields | 141.68 | 123.64 | 12.37 | 1.199 | 52,760 | 0 / 4 | 3,288 / 5,646 |
| v1 fields | 151.63 | 133.15 | 11.55 | 1.094 | 51,264 | 1 / 3 | 3,364 / 5,958 |
| Base text + vision | 137.31 | 119.04 | 12.76 | 1.022 | 51,598 | 0 / 4 | 3,288 / 5,646 |

The study protocol and scorer froze at `934b8bc`. The local and GPU
host copies of the benchmark, adapter merge and prediction wrapper
matched `ce09eecae8ab8c2092a3ab67272ef470f6effc40`. The stock v1
prediction file matched the earlier run byte for byte.

| Private aggregate or plan | SHA-256 |
| --- | --- |
| Study lock | `2e0bf769bfb29e6d0aff1c3c8b3428a415f29dcb3c17d5b14923be21d3fef6fd` |
| Measurements | `945c3f263c19564e8ae7566c882efcb2e01327535112540717f963479ab7e884` |
| Scores | `244f7e518f17ccf7a767e88aefeb7d29269638874f95a708f4b3ae8ed5eb7060` |

An independent aggregate audit matched the lock digest, populations
and seven runtime summaries across both reports. It reproduced all
42 error rates, all 75 signed edit differences and their percentage
point changes, and both throughput rates per model. It also checked
the 25 page outcome totals and the bounds on capped page counts.
The reported intervals, page outcomes, signed contributions and p95
timings require finer records to recompute independently.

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
