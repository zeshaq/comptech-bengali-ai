# When should a handwritten numeral reader defer?

The [handwritten Bengali numeral reader](../../results/HAND-NUMBERS.md)
often produces plausible numbers on unrelated ink. Test a separate
classifier that looks at the same supplied rectangle. It can only
withhold a reading for review. Keep the original transcript and score
unchanged in every case. This offline experiment has no application
route, word detection or page acceptance policy.

## Design fixed before fitting

Compare three training distributions on the
[same BPS2025 training sheets](DISTRACTORS.md). Each uses 62,944 original
handwritten numeral composites on varied paper, their 62,944 matched
non-targets and all 8,992 existing blank backgrounds. No text labels
enter the classifier. Use the length vector to separate blank and
occupied source rows. Do not use any reference, example or prediction
from an independent handwriting trial. Keep every development sheet,
label and crop out of training.

| Condition | Negative for each number |
| --- | --- |
| Distinct | Replace the entire number with distinct non-target symbols |
| Repeat | Replace the entire number, preserving which slots repeat |
| Intruder | As Repeat, except that 26,976 multi-digit fields contain the original number with just one slot replaced |

An ASCII digit is outside the handwritten Bengali alphabet. The third
condition includes script changes and one-position letter and symbol
intrusions. It changes the number of pure non-targets as well as the
variety of inputs. The first contrast measures sensitivity to repeated
glyphs. No single contrast isolates all possible visual shortcuts.

Start a fresh binary convolutional classifier on each run. Four residual
stages have 16, 32, 64 and 96 channels with stride two on entry. Use
batch normalization, SiLU, spatial means and maxima and one linear
logit. Use ordinary mean binary cross entropy on all 240 inputs. For
each epoch, independently shuffle pairs and blanks, then draw 112
pairs and 16 blanks per step without replacement. Use the exact same
scale draw for the two members of each pair and the
[original shrink transform](fit_hand.py). Use all 562 batches. Keep
the same initialization, permutations and scales across arms within
each seed. Verify their digests.

Run 12 epochs, 6,744 steps in total. Use BF16 convolution with FP32
weights and loss, fused AdamW, weight decay 0.01, gradient norm clipping
at 5, a linear warmup of 240 steps to 0.0015 and cosine decay to 5%
of that rate. Keep the final state only. Train on one isolated L40S
with the original libraries. Keep file digests and elapsed GPU work
for all fits. Rotate the order to distribute warm host effects.

| Seed | First | Second | Third |
| --- | --- | --- | --- |
| 1217 | Distinct | Repeat | Intruder |
| 1218 | Repeat | Intruder | Distinct |
| 1219 | Intruder | Distinct | Repeat |

## Blind comparison

Freeze all nine fits before making predictions on the
[3,444 development crops](../../results/HAND-ROUTE-PROTOCOL.md).
Use the exact existing varied-paper CTC state for the same seed and
the original FP32 reading procedure at batch 128 on both networks.
Compare the original nonempty reading policy to returning a nonempty
reading only when the classifier sigmoid is at least **0.50**. Count
empty reads and all referrals. The 0.90 and 0.99 cutoffs are additional
diagnostics. All raw scores are uncalibrated.

**Primary contrast** is Intruder minus Repeat in the proportion of
mixed controls receiving a nonempty answer at 0.50. Negative differences
mean fewer false readings. Each seed sees the same 246 mixed images.
Always report the effect on exact positives, including formerly correct
readings lost to referral. Track false readings by control kind, view
and seed, whole groups correct under all three views, nonempty deliveries,
exact deliveries per delivery and high-CTC errors. Count a rejected
positive as a miss. Require identical CTC transcripts and scores across
the three classifiers for a seed.

Use the [precommitted scorer](../../eval/hand_route_metrics.py) to
pool counts and resample 41 whole development sheets 10,000 times
with seed 1217. Keep every image, pair and fitted seed together within
a sheet. Report the central 95% interval and paired gains and losses.
This describes variation among these sheets conditional on the fits.
Panel prevalence, printed fonts, repeated masks and isolated glyph
assembly limit transfer. No cutoff or fit is approved by this study.
