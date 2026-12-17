# Line recognition from scratch

Can [reversible sign ordering](ORDER.md) improve a small, original
line reader on unfamiliar handwriting and wording? This pilot uses only
the internal [training split](DATA.md). There are no other weights,
language models, correction rules, external documents or held evaluation
sources. Do not compare the internal scores directly to a development
or published test result.

## Training plan · 17 December 2026

Use all 11,234 fitting lines once per epoch. Compare original logical
order with the length-preserving sign permutation at `c5b60fe`. The
[network](line_crnn.py) and [optimizer](fit_line.py) are identical.
Both output 165 channels, with a CTC blank and three reserved signs.
Start each pair from identical random weights. No validation during
training. Save the final state once, after 64 epochs.

| Seed | First arm | Second arm |
| --- | --- | --- |
| 1217 | Logical | Reordered |
| 1218 | Reordered | Logical |
| 1219 | Logical | Reordered |

Each epoch independently shuffles within each width, splits into
approximately equal batches of at most 64 and shuffles the 179 batches.
Scale the batch loss by its actual size divided by 64. The widest
bucket has only three samples and can influence batch statistics.
Retain all frames, including the right margin. Match the order and
six augmentation draws per image in each seed pair by digest.
Use centered bilinear resampling to shrink the content horizontally
and vertically, with a slight slant, vertical shift, contrast and
brightness change. Leave the input arrays and original labels intact.

The residual encoder uses BF16 autocast. Three bidirectional LSTM
layers use FP32, 256 units per direction and dropout 0.25 between layers.
Use FP32 CTC, clip the gradient norm to five and optimize with fused
AdamW, weight decay 0.01. Increase the learning rate linearly for
three epochs to 0.0012 and anneal by cosine to 2.5% of peak. GPU
operations can be nondeterministic.

Run one model per reserved L40S process in the isolated environment of
[model operations](../../docs/MODEL-OPERATIONS.md). Mount only the
fitting arrays and source read-only in addition to software. Use a
fresh owner-only output.

```sh
python3 -B -m unittest discover -s "$CODE" -p 'test_line_crnn.py'
python3 -B "$CODE/fit_line.py" --train "$FIT" --out "$NEW_OUTPUT" \
  --arm "$ARM" --seed "$SEED"
```

## Decision measure

Seal all six states before decoding the 702 internal images. Use
the original blind array order by width, batch 32, FP32 inference,
TF32 off, greedy CTC and a single deterministic inverse according
to arm. Count malformed markers, retain the literal signs and never
drop a line. Include the line with an unknown character. Score with
one pass of `hw_score.hn` and the usual `gcer.evaluate` normalization.

The primary measure is **reordered minus logical grapheme error rate**
on 564 lines passing the wording filter, averaged over the three paired
seeds. Resample eight writer folders jointly across all seeds. Report
all 702 lines separately, plus per-seed paired changes, exact raw and
normalized readings, conjuncts, code points, words and digit scripts.
Eight folders cannot establish population generalization. This pilot
measures text given a line, with no word geometry or caller evidence.

## Blind replay

Keep each tag's `lines.safetensors`, `config.json` and `training.json` under
`$LAB/lines47/TAG`. Write the host SHA-256 list in that exact order to
`TAG.hashes` alongside the directory. Use [the local verifier](../../eval/line_study.py)
to check all training receipts, random initializations, full schedule
digests, final states and run order. Record the printed pin before
transferring any blind inputs.

```sh
python3 -B eval/line_study.py seal "$LAB"
# In separate fresh offline containers, same order as the six fits
python3 -B "$CODE/read_line.py" --checkpoint "$STATE" --blind "$INPUT" \
  --lock "$LOCK" --pin "$LOCK_SHA" --tag "$TAG" --out "$NEW_OUTPUT"
# On the workstation with the private line map and training references
python3 -B eval/line_study.py score "$LAB" --pin "$LOCK_SHA"
```

Mount the three blind bucket arrays with their hash inventory, no
reference texts, vocabulary or split mapping. Keep the prediction
directory and separate host hash list in `$LAB/lines47/reads` under
the same tag convention. Record hashes of `summary.json`,
`predictions.jsonl` and `paths.jsonl` in that order. The verifier
reconstructs every decoded ID list from the raw argmax trace, and
the [scorer](../../eval/line_pilot.py) checks the blind order and
matches predictions to references on the workstation only. Represent
all 8⁸ folder draws exactly with multinomial weights. Keep the same
writer draw for all seeds when computing the pooled difference.
