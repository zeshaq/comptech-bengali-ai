# Preserving ordinary words during digit training

## Objective

Mixed-script examples introduced single-letter errors in ordinary Latin
words on our [development lines](../../results/PRINTED-NUMERALS.md).
Can more weight on Latin examples or preserving the parent's predictions
on nonnumeric examples protect these words while retaining the ability
to read numbers in multiple scripts? No independent test inputs, scores,
Reader images or field-trial labels are used for selection. This is an
internal development experiment.

## Matched design

Use the [original 73,728 training crops](NUMERAL-TRAIN.md) from
`numbers42-prepare`, including the 24,576 mixed numeric crops. Verify
the dataset receipt
`6de39accd247cf8a333708e9326ad5e4f81421ca4a31258e94a574725c49bafa`
and parent `ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2`.
Keep all boundary parameters and buffers frozen. Start each run afresh.
Use the original six epochs, 384 steps per epoch, batch 192, augmentation,
AdamW, peak rate 0.00015 and schedule. Preserve the CUDA random stream.
Log a digest of the epoch orders. Require every final model and retain
only the final epoch.

| Arm | CTC weight on Latin-bearing original words | Frame penalty on both nonnumeric pools |
| --- | ---: | ---: |
| Control | 1 | 0 |
| Latin | 4 | 0 |
| Preserve | 1 | 0.2 |
| Both | 4 | 0.2 |

Normalize CTC weights by the corpus mean. Retain ordinary CTC target
length normalization. In the last two arms, a frozen evaluation-mode
copy of the initial reader sees the same augmented pixels as the
student. Penalize the KL divergence from its frame distribution to
the student's with temperature 2 and the customary squared-temperature
factor. Mask padding frames and **all** new numeric examples. Divide
by each word's active frame count, then average over the full batch,
including zeroes for numeric examples. The parent never sees any
additional training data. No gradient enters the parent. Report the
added time and GPU memory. This tests soft targets on old examples,
including their possible mistakes.

| Seed | First | Second | Third | Fourth |
| --- | --- | --- | --- | --- |
| 1217 | Control | Latin | Preserve | Both |
| 1218 | Latin | Both | Control | Preserve |
| 1219 | Preserve | Control | Both | Latin |

## Development measures

Evaluate the original 2,176 lines with the original predictor and
ordinary cuts. **Primary** is the number of formerly correct Latin
words on the frozen parent that are still correctly read and located
on those same lines. Count the lost words and newly introduced digits,
all other words, complete lines, digit values and blank false readings.
Compare against the original parent, the original mixed runs and each
paired control. No early stopping.

Use an additional [clean development diagnostic](RETENTION-DEV.md).
Use the same measured all-ink region with cuts suppressed in every
arm. Count missing fields and retain every mistaken digit script.
Report each kind and view, position success, complete groups, Latin
intrusions and decimal values without stripping letters. Summarize
paired changes on all 512 mixed number views and both 512-word Latin
subsets. Resample the 256 entire groups per kind, averaging paired
seeds within group. Use seed 1217 and 2,000 draws. Report regressions
and gains. Identical crops repeated across three seeds do not increase
the test set size. These are diagnostics for development decisions.
No service or release approval is implied.
