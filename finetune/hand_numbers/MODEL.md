# Handwritten numeral fields

This is a restricted benchmark for prelocated fields containing zero
to six Bengali digits. All models start from random weights. The only
non-blank outputs are Bengali digits. A nonempty prediction on an
unrelated field can look plausible. Do not substitute this benchmark
for field detection, script identification, a confidence policy or
word evidence.

## Frozen training design

[Training sets](TRAINING.md) at `a8e32a6` share labels and positions.
The private four-array manifest SHA-256 is
`dc2918f1b32d809cc57ae445823f5dd3d51626e5a6a0592d82003301d0f48a3a`.
The two conditions vary *several* properties together including paper,
contrast, rules, blur and glyph size. Each uses all 71,936 examples
for 16 epochs, batch 256, no replacement within epoch. Match random
initialization, order, image scale and update count in each pair.

| Seed | First | Second |
| --- | --- | --- |
| 1217 | Plain | Varied |
| 1218 | Varied | Plain |
| 1219 | Plain | Varied |

The input is full grayscale, inverted to [0,1]. During training only,
scale each field around the center by 1.0, 0.8, 0.6 or 0.4 with
probabilities 50, 20, 20 and 10 percent. Use bilinear interpolation
and repeat the border outside the image. Scaling can make thin strokes
hard to see. Both conditions get identical transforms.

[FieldModel](hand_ctc.py) maps 48 × 288 grayscale fields to 72 frames
using a residual convolutional encoder with batch normalization, a
bidirectional LSTM and 11-way classification. Use BF16 autocast for
the convolutional encoder and FP32 recurrence and CTC. Average the
per-example CTC negative log likelihood divided by the number of target
digits (one for an empty target). Use fused AdamW with weight decay
0.01 and clip the gradient norm to five. Warm up linearly for 240
updates to 0.0015 and follow a cosine curve to 5% of peak by step
4,496. Keep only the final state. GPU operations can be nondeterministic.

Check the GPU reservation, single device and offline container following
[model operations](../../docs/MODEL-OPERATIONS.md). Mount only the
reviewed source files and anonymous training arrays read-only, plus a
new private results directory. Run the tests without the training data.
For each pair in the stated order use a fresh process and output.

```sh
python3 -B -m unittest discover -s "$CODE" -p 'test_hand_ctc.py'
python3 -B "$CODE/fit_hand.py" --train "$TRAIN" --pin "$TRAIN_SHA" \
  --arm "$ARM" --seed "$SEED" --out "$NEW_OUTPUT"
```

## Evaluation plan

Freeze all six checkpoint hashes before transferring test inputs.
Use the [independent set](../../results/HAND-NUMBER-PROTOCOL.md)
at `53c4ff5`. Fit grayscale images proportionally inside 48 × 288
with Lanczos reconstruction, nearest integer dimensions and centered
white padding. Keep the full field without thresholding. Use FP32
inference, no TF32, the same batch order at batch 128 and greedy
collapse with no cutoff, lexicon, reranking or correction. Count every
prediction. Compute raw CTC probability by summing all paths for the
greedy output, including an empty output.

The primary endpoint is the proportion of 570 forms on which **all
four** normal, faint, small and blank fields are exact. Compare varied
minus plain averaged within each form over three paired seeds. Report
per-seed totals and gains/losses. Compute a paired 95% sensitivity
interval from 10,000 seeded (1217) resamples of whole forms including
all views and seeds. The interval is conditional on these three fits
and the sample design. Also report each view, length, adjacent repeats,
leading zeros, digit edit counts, omissions and wrong answers at a
raw CTC score of at least 0.99.

Repeat descriptively on the 41 reserved BPS development sheets
(two four-view cases per sheet, [source](../../eval/bps_fields.py)).
Measure nonempty and high-score outputs on separate invented controls
outside the target alphabet and report mixed digit scripts separately.
No pretraining, tuning or model selection on any of these evaluation
panels. No native word positions, new serving identity or release.

## Frozen blind run

The [reader](read_hand.py) at `3cb3ac4` pins all three anonymous
manifests. Retain the six paired training reports and weight files in
their own tag directories under `$LAB/hand46`. From each remote run
directory record `sha256sum field.safetensors training.json` in a
separate `TAG.hashes`. Run [the verifier](../../eval/hand_numbers.py)
with Python 3.12 to make the lock. Preserve its digest separately.

```sh
python3 -B eval/hand_numbers.py seal "$LAB"
# One new offline container per TAG, in the original training order.
python3 -B "$CODE/read_hand.py" --checkpoint "$STATE" --inputs "$BLIND" \
  --lock "$LOCK" --pin "$LOCK_SHA" --tag "$TAG" --out "$NEW_OUTPUT"
# After all six runs, on the private workstation only
python3 -B eval/hand_numbers.py score "$LAB" --pin "$LOCK_SHA"
```

Mount only the three blind folders as `transfer`, `bps` and `negative`
under the input root. The last is a separate [diagnostic panel](../../eval/hand_negative.py)
at `f187440` with 16 unrelated strings or backgrounds per condition
at two sizes. It contains 224 examples with no Bengali digits, including
ASCII numbers, plus 32 mixed-script controls. The latter cannot be
transcribed literally by this model. Check preservation of decimal
values separately, even when the script is wrong.

For each tag store the results under `$LAB/hand46/reads/TAG` and its host
digest list as `TAG.hashes` alongside that folder. Use the file order
`summary.json transfer.jsonl bps.jsonl negative.jsonl`. Keep labels in
`$LAB/{hand46-transfer,bps-fields20,hand46-negative}` on the workstation.
Scoring checks the full label and input hashes, equal fitted-image
digests across all six runs and every ordered prediction ID. The
resampling interval uses nearest ranks at 2.5 and 97.5 percent.
