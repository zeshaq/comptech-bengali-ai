# Choosing printed word boundaries as a complete partition

**Question.** Does scoring the spans between successive word breaks
improve an entire printed line without hiding new joins and splits of
numbers? The existing [Varied classifier](SPACING78-RUN.md) uses
neighboring and line-wide information, then makes one binary decision
per measured gap. Compare it with two equally sized models. One keeps
independent decisions. The other learns a distribution over complete
partitions, known as a semi-Markov conditional random field.

This is a new synthetic development experiment. No threshold search,
training on earlier evaluation panels or choosing another fit after
seeing its predictions. No service change, customer inputs or approval
of automatic readings. All source pixels, private row links, parameters
and outputs stay outside Git.

## Matched training

1. **Varied** uses the archived study 78 replay of the original study 59
   control. Its final tensor digest is
   `a4a6518911de044ac2a87861214611b0a84cdc35d5e68a638e189ebce276f146`.
   Verify its original config, receipts and final tensors. There is no
   third training run for this control.
2. **Unary** adds a function of the nearest potential boundaries on
   either side of each candidate, whether those neighbors are selected
   or not. Each cut remains an independent binary decision.
3. **Joint** scores spans from one *selected* boundary to the next.
   Changing a cut also changes the spans on either side. Score every
   possible partition, including the one without internal cuts.

Initialize Unary and Joint identically from seed 1217. Retain the
157,249 original parameters and add exactly 2,086 to each. Use the
same frozen narrow feature extractor, original 63,370 presentations,
8,192 code and 4,096 ordinary presentations, original order, batch
256, 14 epochs, 4,144 AdamW updates and learning rate schedule. Each
epoch includes 1,319,625 valid gaps and 206,336 positive decisions.
Verify the original study 59 hashes of the features, targets, masks,
index order and common initial weights. Check zero initial residuals
and identical original logits with an invented probe. No other
exposures or fitting inputs. Retain losses, training timings,
memory, states, hashes and the exact runtime. Run Unary then Joint in
separate isolated processes on the original training device.

## Span score and objective

Index the measured gaps from 1 through n. Positions 0 and n+1 are
the beginning and end of the observed ink. Use the original 64
features after the last LayerNorm at a gap and a vector of zeroes at
the two endpoints. Write the original logit as u(j). The additional
span score f(i,j) uses the following terms for i < j.

* A dot product of independent affine 64-to-16 projections of the
  left and right vectors, divided by four. Initialize the left weight
  and bias to zero. Use default linear initialization on the right.
* Six learned coefficients starting at zero, multiplying 1, s, r,
  s², sr and r². Let s = width / (1 + width) and r = (j − i) /
  (1 + j − i). Width spans all intervening ink runs and internal
  spaces in units of line height. Derive it solely from the stored
  local run and gap lengths. Do not include the boundary gaps.

For Unary, score a selected cut j with u(j) + f(j−1,j+1).
Minimize the summed binary cross-entropy. For Joint, sum u(j) over
all selected internal cuts and f(i,j) over all consecutive endpoints,
including the start and end. Minimize log-sum-exp over all paths
minus the true path score by a forward dynamic program. A line with
no gaps has one path and zero loss. Use FP32 model evaluations,
FP64 loss reductions, and divide both objectives by the number of
valid gaps in the batch. Mask every padded feature. With zero span
scores the joint objective and its unary gradients must agree with
independent binary cross-entropy. Verify against exhaustive short
examples, including empty lines, ties, tails and padded batches.

## Blind inference

Freeze all three classifiers, model code, CPU scoring code and an
independently rebuilt new panel before observing it. Retain the
original robust foreground and complete measured gap inventory, the
three mixed recognizers in ascending seed order, batches of 32 and
the original word processing. Infer on every anonymous band. Use no
role, transcript, expected word count, intent or alternate raster.
Keep word boxes derived from actual foreground runs, raw CTC scores
and every extra or empty output. No text-based boundary changes.

For Varied and Unary select nonnegative logits. For Joint use exact
maximum path decoding. Convert the finite binary score components to
integers on their common power-of-two denominator for comparisons.
On a tie choose fewer cuts, then the lexicographically smallest
tuple of cut positions. Record ties. Report for each gap the maximum
score with it minus the maximum without it. Retain both the selected
path and margins, since the sign of zero alone cannot encode the
tie rule. A margin is not a calibrated probability. Bind the actual
network scores, positions and cuts by digest and independently replay
the decoding. Require geometry and partition evidence to agree across
all three readers.

## Endpoints

Use 256 fresh invented source groups with the study 78 factorial
rendering scheme, four ordinary spacing variants, four target code
variants and a blank control. Use only prior opaque exclusion lists
for independence checks, including the printed amount studies. Document
source counts, vocabulary reuse and constraints separately. Do not
select inputs using observed foreground quality. Each source yields
21 distinct bands and 16 six-band page maps. Repeated placements and
reader seeds stay together.

**Primary contrast** is Joint minus Varied on exact ordinary
partitions over all 4,096 distinct ordinary bands. Require every true
space, no extra cut and all boxes matched in order at half-open
intersection over union ≥0.50, without text. A measured gap can own
at most one reference midpoint. Assign the leftmost on a collision.
Count unreachable spaces and report how many positive bands would
have complete geometry with the midpoint decisions. Never remove
unreachable cases. Also report Unary minus Varied and Joint minus
Unary. Use 2,000 whole-source paired resamples of the 256 groups in
sorted key order with NumPy PCG64 seed 8901, shared across contrasts,
and linear 2.5th and 97.5th percentiles in percentage points.

Only recommend further work with Joint if all the following hold
against Varied.

* The lower paired limit for ordinary exact partitions exceeds zero.
  Missed and extra cuts both strictly decrease across all distinct
  bands. Compact exact partitions do not decrease.
* Neither the pooled count of placed correct words nor complete page
  readings decreases. Use the study 78 NFC, placement and completeness
  definitions and report exact page partitions separately.
* Single-code splits and paired-code joins do not increase on balance.
  No previously isolated, exactly read target single or complete
  pair loses that status for any of the three readers.

Report individual improvements and regressions, literal script and
decimal changes, incorrect high-scoring emissions, blanks, contact
errors and the four ordinary spacing strata. A fixed rectangle can
leave the intended grouping of digits unknowable. No result here
can establish the correctness of using a number without inspection.
