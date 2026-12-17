# Can local spacing comparisons prevent boundary mistakes?

The [preceding experiment](../../results/PRINT-SPACING59-RESULTS.md)
suggested that teaching ordinary spacing can recover uneven lines while
splitting other words and joining adjacent codes. This development study
tests two changes on the **same** Varied training exposures. It has a
fresh [synthetic panel](PANEL78.md). No real or closed examples may
inform fitting. Do not search cutoffs or schedule another fit from
these results.

## Fit four boundary heads

Use one reserved L40S with the original study 59 image, precision
settings, models, input arrays, supervision and deterministic schedule.
Keep the recognition network and the narrow feature extractor frozen.
Use only the 63,370 historical presentations, 8,192 code presentations
and 4,096 ordinary presentations in their original Varied order. No
development pixels, references or reading results may enter training.
The earlier Varied report SHA-256 is
`e1b1d50bb696d54a353a6dc8154857d333ca4cd2230a5010a3216f5d90662c9a`.

| Arm in run order | Add relative geometry | Emphasize difficult cuts | Trainable parameters |
| --- | --- | --- | ---: |
| Varied | No | No | 157,249 |
| Relative | Yes | No | 157,761 |
| Focus | No | Yes | 157,249 |
| Both | Yes | Yes | 157,761 |

* Require a byte-identical repeated control at the tensor level and
  equality of its training losses with the earlier run. Seed 1217,
  AdamW, 14 epochs, batch 256 and all 4,144 steps are fixed. Require
  every arm to have identical training evidence, valid masks, labels,
  orders and frozen state hashes. Count 1,319,625 valid gaps including
  206,336 positives per epoch. Record their digests and the first
  synthetic predictions. Never train on the latter.
* The current classifier has a 64-unit stem and three blocks with
  immediate neighbors and whole-line mean and maximum summaries. Add
  eight scalar comparisons through a zero-initialized, bias-free 8 × 64
  projection. At initialization the old weights and outputs must match.
  For each valid slot compare gap width to the mean, minimum and
  maximum of other widths up to three slots away. Compare the distance
  between centers of adjacent ink to its local mean and maximum.
  Compare width to the mean, largest and second largest other width
  anywhere in the same line. Use (a − b)/(a + b), with zero for
  absent peers or invalid slots. Features never use role, language,
  expected spacing class, another rendering or output text.
* Focus uses the usual unreduced binary cross-entropy values ℓ at
  valid positions. For a line with n valid positions, add
  (Σ ℓ + n × (logsumexp ℓ − log n)) / 2 to the batch numerator.
  Use zero contribution from empty lines and the original denominator
  of all valid positions. Report both the optimized objective and
  ordinary loss. Do not change the decision at logit zero.

## Freeze and compare

After independent review, lock all four trained states and source
digests before observation. Reuse the same three mixed-digit readers
at seeds 1217, 1218 and 1219. Every method reads every anonymous
band in manifest order, in 168 batches of 32. Require identical
boundary evidence across reader seeds within a method. Keep the
canonical candidate list and count every failure. A positive word
needs a one-to-one ordered box match at IoU ≥ 0.50 and NFC-exact text.
Measure literal and script errors separately, including original raw
scores. Reading a concatenation correctly cannot earn two words.

**Primary contrast** is Relative minus repeated Varied on exact ordinary
partitions across 4,096 distinct bands, evaluated once per band.
Use the [original definition](../../eval/print_spacing59_metrics.py)
requiring all intended spaces, no extra cuts and complete box assignment.
A positive lower bound supports a geometry improvement on this
panel. Before recommending further development with this head, also
require no reduction in exact compact partitions, no additional net
single-code splits or paired-code joins, and no loss of correctly
placed words or exact pages. Report any newly broken exact pairs
even if a larger number was repaired. These are research checks.
Passing cannot authorize a release.

Report the other two comparisons to Varied, the change from adding
Focus to Relative and from adding Relative to Focus, and the
difference of differences. Treat them as descriptive. Use the same
paired 2,000 resamples for every rate and arm. Draw 256 source groups
with replacement, in sorted group order, with NumPy PCG64 seed 7801.
Preserve every spacing and script variant, page reuse and reader in
each draw. Use linear 2.5th and 97.5th percentiles of pooled
percentage-point differences. Show the ordinary, target and negative
denominators, four ordinary spacing strata, word roles, language,
ink contacts, integer and price errors, newly missed cuts and
regressions. Check full pages, placed words and equal-box text and
score changes. These resamples cannot measure variation across
training seeds. Panel placement uses supplied bands.

Keep private derivatives outside Git and run training and observation
in separate network-disabled containers. Use no live traffic and change
no Gateway or Reader settings. Retain the original Varied state and the
older compact control for reproduction.
