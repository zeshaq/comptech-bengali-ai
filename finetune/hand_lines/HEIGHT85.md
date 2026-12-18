# Can a line reader learn which heights to emphasize?

A Bengali line can distinguish marks near the headline, middle or
baseline. Once the convolutional encoder reduces a column to a single
vector, the language decoder cannot recover a missed stroke. In an
[earlier diagnostic](../../results/RERANK82.md), none of 16 proposed
paths was exactly right for 298 of 564 lines. That motivates an
experiment in visual recognition. It does not identify the cause
of those errors.

## One architectural change

Use the [logical-order network](line_crnn.py) and the combined
shape and stroke augmentation from the [writer study](WRITER-VARIATION.md).
Between the last 128-channel residual block and the stride that
reduces height from six to three, retain all six rows and all
columns. Add a bias-free, zero-initialized 1 × 1 convolution with
128 inputs and eight output logits. It sees only the current pixel
of the feature map. For each head and column, normalize the six
logits with a softmax over height in FP32. Multiply a consecutive
group of 16 input channels by 0.5 plus three times that probability,
using the feature dtype for the multiplication. Each head averages
one over height before rounding. Keep the existing final learned
3 × 1 projection, all recurrent layers and CTC head intact.

* **Uniform** multiplies the logits by a fixed zero before softmax.
  The new parameters must remain zero. This preserves the baseline
  forward path while performing the same operations.
* **Adaptive** multiplies by one, so subsequent updates can learn
  position-specific weights. Report the final weight norms.

Both networks have 1,024 extra parameters. Create the common model
first with its original initialization, then add the projection.
Check common starting states against the original three fits.
The new projection must draw no dropout randomness. Test equivalence
at initialization, axes, layout, nontrivial gradients and the
disabled control on invented data before training. Confirm FP32 and
BF16 behavior on the reserved device before the first fit. Compare
the new Uniform fits with the archived Both results separately.
Changing the graph can change GPU training numerics.

## Fixed protocol

Reuse only the [original arrays and attribution](DATA.md) from
BN-HTRd v4 by Md Ataur Rahman et al. under CC BY 4.0. The fit uses
11,234 lines from 127 training folders. No new labels, revised
crops, outside documents, pretrained weights or test partitions.
Preserve the [pilot](PILOT.md) initialization, width buckets, 179
updates per epoch, objective, optimizer, clipping, 64 epochs, BF16
convolutional autocast, FP32 recurrent layers and FP32 CTC. Check
the CPU schedule, six original and eight extra draws and CUDA
random state digests against the corresponding Both fit. Permit
no validation or state selection during fitting. Run fresh processes
on one isolated L40S, in this order.

| Seed | First | Second |
| ---: | --- | --- |
| 1217 | Uniform | Adaptive |
| 1218 | Adaptive | Uniform |
| 1219 | Uniform | Adaptive |

Seal all six final states before any diagnostic observation. Keep
the same FP32 order, batch size 32, short tails and margin frames as
the prior study. Never mount labels, writer IDs or character maps in
an observation process. Preserve and verify all individual emissions,
greedy paths and inference receipts. Compare arithmetic mixtures
of per-frame probabilities with the [fixed CPU decoding rules](DECODE.md).
Independently verify all final paths with the prior. Check resource
costs for both training and observation, including elapsed time,
memory peaks and the number of lines processed.

## Decision

The primary contrast is **Adaptive minus Uniform** in greedy
grapheme error percentage points over the same 564 less familiar
lines, pooling the three paired seeds. Use the existing scorer,
one pass of its normalizer and the exact distribution of 8⁸ draws
with replacement of the eight writer folders, jointly across arms
and seeds. Report the central 95% percentile interval. Keep all
references, including the one unseen code point. Report per-seed
and per-folder changes, gains and losses of whole lines, literals,
conjuncts, code points, words, digits with and without script,
invented digits and malformed markers. Repeat the summaries for
the 138 other lines and all 702. Report ensemble greedy, beam and
beam with the fitting-only four-gram as secondary measures.

Advance this change to an independent research comparison only if
the upper primary limit is below zero, at least two seeds improve,
and on the same primary subset the pooled number of normalized
exact lines, correct conjuncts and exact digit sequences does not
fall, invented digits do not rise, and the ensemble with prior has
no more grapheme edits. Otherwise keep the existing reader for
comparisons. Disclose all failures. These eight training folders
have been observed before, so this decision cannot establish
generalization, service readiness or Gateway eligibility.
