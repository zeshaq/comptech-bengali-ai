# v1fields44 · printed fields and vision adaptation

Does replacing half the blank rehearsal images with printed fields change
small-field omissions and exact readings when v1 also adapts its last four
vision attention blocks? Measure both outcomes on the 48 small views.
Check false readings separately on the 48 matched blanks and the 96 paper
controls. Report the number of groups passing all four views. Keep each
final checkpoint and report all six pairs, including regressions.

| Role | Run prefix | Trainer | FP32 parameters | Printed fields / blanks |
| --- | --- | --- | ---: | ---: |
| `text` | `paired10-v1-full` | `71cd1bb` | 2,506,752 | 0 / 512 |
| `fields` | `fields11-v1-full` | `5237448` | 2,506,752 | 256 / 256 |
| `vision` | `v1vision41-full` | `ce09eec` | 3,096,576 | 0 / 512 |
| `vision_fields` | `v1fields44-full` | `ce09eec` | 3,096,576 | 256 / 256 |

The first two rows are archived controls. Use the [v1vision41](V1VISION41.md)
run unchanged. For the last row use the same isolated L40S, parent,
full verified BN and BPS manifests, with the [fields11 intervention](README.md#fixed-size-printed-field-comparison)
mounted read-only at `/data/paper/train`. Keep `/data/paper/dev` unchanged.
Both vision recipes adapt the 18 language attention blocks and add
589,824 vision parameters. All four use rank 16, seed 1217, the original
Python epoch shuffles, batch eight, AdamW with learning rate 0.0002,
30-step warmup and cosine decay. Each of two epochs has 15,492 examples.
At 3,874 updates the training report must show 355,383 supervised tokens
per epoch including 256 blank EOS targets in the field arms, and
354,671 tokens including 512 blank EOS targets in the others.

## Private execution and CPU checks

Follow the [isolated lab procedure](../../docs/OCR-BENCH.md) with the
`ce09eec` sources for the new training and fresh prediction processes.
The predictor uses the full merged adapter, BF16, SDPA, ordinary dynamic
cache, `OCR:`, seed 42 and greedy decoding capped at 256 new tokens.
Use the same ordered development manifests for every arm. Keep test
splits unmounted. Keep weights, individual readings and references private.

```sh
python3 -B train.py --model v1 --vision-tail --rehearsal --full --fields \
  --lab /lab --data /data --out /out/run
sha256sum /out/run/training.json /out/run/adapter.safetensors
# In each separate inference container with the matching trained adapter
python3 -B predict.py --model v1 --batch-size 8 --adapter /adapter \
  --lab /lab --input /input --out /out/run
```

Save the training report as `results/PREFIX-train.json` and the prediction,
summary and batch files under `results/PREFIX-SPLIT/` for each of `bn`,
`bps`, `print`, `paper` and `contrast`. Verify all transfers against host
digests. Obtain the two adapter SHA-256 values separately on the training
host. The [CPU scorer](score_v1_fields.py) reads no weights. It checks
the supplied pins against the reports and inference metadata, verifies
the two original report hashes and all 30 historical output files, and
records the new file hashes. It reuses the pinned vision verifier and
keeps the earlier study restrictions intact.

```bash
# From the private lab with REPO pointing at this checkout
umask 077
S="$REPO/finetune/ocr_adapter"
python3 -B -m unittest discover -s "$S" -p 'test_score_v1*.py'
paths=(--bn-small verified-small/train --bn-full verified-full/train
       --bn verified-full/val --bps inputs/dev --paper paper/dev
       --print "$HOME/bangla-ocr-20261217/lines-dev")
python3 -B "$S/score_v1_fields.py" results --verify-controls "${paths[@]}"
pins=(--vision-sha "$V1VISION41_SHA" --fields-sha "$V1FIELDS44_SHA")
python3 -B "$S/score_v1_fields.py" results --verify-training "${pins[@]}"
python3 -B "$S/score_v1_fields.py" results "${pins[@]}" "${paths[@]}" > scores/v1fields44.json
```

## Interpretation

Use the [paired outcome rules](DEFAULT35.md). Exact normalized answers,
digit successes and correct blanks require uncapped responses. An
omission is an empty normalized answer on a positive. A false reading
is a nonempty answer on a blank. Report caps separately and include
the available text in edit totals. Historical `legacy` counts may credit
matching capped answers. Digit checks preserve order and leading zeros,
distinguish values from script, and ignore separators.

* For every event, `interaction` reports all four counts and their common
  denominator. The two field effects are `fields − text` and
  `vision_fields − vision`. Subtract the first from the second to get
  `delta`. The percentage point change is `delta_pp = 100 × delta / n`.
  Positive changes mean more of the named event, including for errors.
  Positive-line edit counts use reference graphemes as the denominator.
* In the 192 matched views, compare normal, faint, small and blank
  separately. `contrast.all_four` in the interaction counts successful
  groups and records four-bit patterns in table order. A one requires
  all three texts exactly right and the corresponding blank correct.
  Pair-specific subsets where both normal readings succeed can differ
  in membership and are excluded from the interaction.
* Keep the 499 BN lines, 401 BPS composites and 128 longer printed lines
  separate. Report BN by four folders and normalized wording overlap
  with small training (23), only full training (31) and neither (445).
  The paired grapheme error intervals resample whole folders or BPS
  sheets 2,000 times with seed 1217. They describe input variation only.

## Historical control check

The local control replay produced these uncapped results before scoring
the new combination. No caps occurred on any of the 1,316 inputs per arm.

| Event | Denominator | Text | Fields | Added / removed |
| --- | ---: | ---: | ---: | ---: |
| Small omitted | 48 | 7 | 0 | 0 / 7 |
| Small exact | 48 | 30 | 34 | 4 / 0 |
| Normal exact | 48 | 43 | 47 | 4 / 0 |
| Faint exact | 48 | 38 | 44 | 6 / 0 |
| Matched blank false reading | 48 | 3 | 6 | 3 / 0 |
| Matched blank containing digits | 48 | 1 | 3 | 2 / 0 |
| Paper false reading | 96 | 0 | 0 | 0 / 0 |
| All four correct | 48 | 25 | 30 | 5 / 0 |
| BN exact | 499 | 313 | 312 | 4 / 5 |
| BPS exact | 401 | 273 | 268 | 5 / 10 |
| Longer print exact | 128 | 91 | 96 | 6 / 1 |
| Longer print digit values correct | 128 | 108 | 107 | 2 / 3 |

More exact printed lines coincided with one fewer line preserving all
digit values. Counts from the two kinds of blank also differed. Report
both tradeoffs in the new comparison.

This is descriptive development evidence. Replacing 256 blanks changes
positive exposure, blank frequency, target weights and token count
(+712 per epoch). Two one-digit BPS development targets also occur in
the synthetic training fields. No entire matched or longer printed
target overlaps those fields. Each cell has one default nondeterministic
fit. Trainer revisions, random-number consumption, capacity and repeated
use of these development sets limit attribution. The records establish
the intended schedule without a per-batch order or gradient trace.
Neither held-out performance nor service readiness follows from this study.
