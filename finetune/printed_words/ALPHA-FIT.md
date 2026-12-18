# Does one letter in training transfer to several in a code?

## Matched comparison frozen before training

Use only the [replacement arrays](../../results/ALPHA2.md). Their
opaque alias check completed before any fits. Preserve the old
[Latin retention](../../results/PRINTED-RETENTION.md) study, weight
files and predictions. No training, calibration, template choice or
model selection on earlier test sources or Reader references.

Start from the original syllable-27 word reader. Freeze all cut
parameters. Each epoch contains 24,576 lexical examples, 24,576
syllable examples and 24,576 mixed-script numbers from the previous
retention study. Add 12,288 fixed examples, in matched order, with
either all digits (**number**) or one letter in place of a digit
(**alpha**). This necessarily changes some glyphs, widths, frame
counts and character frequencies. Use the same rendered number
positions within both training arms. Number practice and the original
rehearsal get equal per-example weight except for the 9,177 original
Latin-bearing lexical words. Give these four times the ordinary
weight, globally normalized to mean one over 86,016 examples.
Neither supplemental block receives enhanced weight. No distillation.

Reuse the frozen data loader and previous image augmentation. The
older monitoring set shares the rehearsal package. Discard it before
optimization. Never use other development fields or measurements to
choose fitting parameters. Use six epochs, batch 192, 448 steps per
epoch, CTC divided by target length, BF16 inference in the reader
forward pass, FP32 CTC loss, gradient norm clip five, AdamW with
0.015 weight decay and the original schedule peaking near 0.00015.
Use only the final state. Check order digests and GPU random state
digests within each seed. Optimizer kernels need not be deterministic.

| Seed | First | Second |
| --- | --- | --- |
| 1217 | number | alpha |
| 1218 | alpha | number |
| 1219 | number | alpha |

Run each in a new isolated container on the same reserved L40S.
Require the exact historical panel receipt and matching source
scripts. Mount only the eight new arrays and summary for the
supplement, keeping source plans and examples local. Require equal
starting weights, unchanged cuts and no CTC alignment overflow.

## Checks after sealing all six

The primary comparison is **alpha minus number** on correct
recognition of **both** multi-letter variants in each of the 1,248
new groups. Use the [field criteria](../../results/ALPHA-FIELDS.md),
original full-field position, unchanged confidence and no threshold.
Preserve the natural final partial batch of 16 after 175 full batches
of 32. Report complete groups, each individual view, numeric values
and the 312 Latin-only pairs separately. Count gains, losses,
transcription drift, script errors and letter/digit confusion.
Report seeds separately and the equal-weight mean of matched seeds.
Use a common draw of whole source groups for each seed, 5,000 paired
bootstrap draws with NumPy PCG64 seed 5402 in sorted group order.
Use a separate draw for the Latin-only pairs. Give percentile limits
as descriptive intervals conditional on the three fits.

For context, run the parent and previous three Latin-weighted states
on the new inputs. They have different training budgets. Only the six
matched final fits estimate the replacement effect. Recheck the
original 2,176 development lines and 3,072 earlier diagnostic fields
for regressions with the [same prediction paths](read_retention.py).
Keep all 128 blanks and any false readings in the original line
outcome. Existing development sets are diagnostics. Synthetic known
rectangles cannot test crop selection or prove readiness for a live
caller.
