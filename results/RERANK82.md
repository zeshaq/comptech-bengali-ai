# Can a neural character model choose a better handwritten line?

**Keep the original four-gram.** Blending three trained character
models into the existing search scores reduced grapheme edits by
just three on the 564 less familiar lines. It also cost two complete
lines and eight correct conjuncts. Replacing the old language term
entirely added 19 edits. All results are from the internal
[BN-HTRd training split](../finetune/hand_lines/DATA.md), with the
same eight held folders and [existing emissions](HAND-VARIATION.md).
This comparison measures selection among existing alternatives.

## Handwriting outcomes

The [primary comparison](../finetune/hand_lines/RERANK82.md) was
Blend minus Original in grapheme error rate on the 564 lines without
the specified phrase overlap. The change was **−0.018 percentage
points** with a paired 95% interval of **−0.140 to +0.275**.
Three folders improved, five worsened. The interval includes all
8⁸ ordered resamples of the eight folders. One draw lacked a digit
reference and affects only the corresponding ratios.

| Measure on 564 lines | Original | Blend | Neural |
| --- | ---: | ---: | ---: |
| Grapheme edits /16,452 | 1,358 | 1,355 | 1,377 |
| Code point edits /26,054 | 1,816 | 1,809 | 1,837 |
| Word edits /4,176 | 797 | 799 | 815 |
| Exact normalized lines | 191 | 189 | 187 |
| Literal matches | 183 | 179 | 177 |
| Aligned conjuncts correct /1,226 | 1,032 | 1,024 | 1,017 |
| Exact digit sequences /75 | 46 | 47 | 47 |
| Digit values correct /75 | 62 | 63 | 62 |
| Invented digits /489 other lines | 2 | 2 | 2 |
| Selected a different candidate | 0 | 150 | 216 |

Of the 150 changes by Blend, 56 lines required fewer grapheme edits,
54 required more and 40 had the same count. It gained 14 normalized
exact lines and lost 16. Literal readings gained 13 and lost 17.
Conjuncts gained seven and lost 15. One digit sequence improved in
both script-sensitive and value comparisons. Neither invented-digit
error disappeared. The neural-only version gained 20 normalized
exact readings and lost 24. Its error change was +0.115 points
(−0.105 to +0.599). Keep the line containing the unseen character
in every applicable comparison.

| Wording and method | Edits | Error | Exact | Literal | Conjuncts | Digits | Values | Invented |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar, Original | 127 | 3.63% | 95 | 94 | 254 | 12 | 16 | 1 |
| Familiar, Blend | 132 | 3.77% | 93 | 92 | 254 | 12 | 16 | 1 |
| Familiar, Neural | 139 | 3.97% | 88 | 88 | 253 | 12 | 16 | 1 |
| All, Original | 1,485 | 7.44% | 286 | 277 | 1,286 | 58 | 78 | 3 |
| All, Blend | 1,487 | 7.45% | 282 | 271 | 1,278 | 59 | 79 | 3 |
| All, Neural | 1,516 | 7.60% | 275 | 265 | 1,270 | 59 | 78 | 3 |

The 138 more familiar lines include 3,501 graphemes, 268 conjuncts
and 16 lines with digits. All 702 lines include 19,953 graphemes,
1,494 conjuncts and 91 lines with digits. Across all lines Blend
gained 14 and lost 18 normalized exact readings. It made two more
edits (+0.010 points, −0.117 to +0.273).

## How often did the right reading survive?

After all decisions were locked, the [scorer](../eval/line_rerank82_metrics.py)
compared all 16 options to each reference. Only **266 of 564** less
familiar lines had an exact normalized reading anywhere in the list.
The original decoder found 191 of those 266. Even perfect selection
would still have left 298 lines without an exact result and at least
1,058 grapheme errors (6.43%). The corresponding limit on all 702
was 372 exact lines, with a minimum of 1,158 edits. That minimum
requires the answers in advance. A better selector alone cannot fix
the errors shared by all of a line's candidates.

## Fit, runtime and reproducibility

The workstation [trained three causal LSTMs](../finetune/hand_lines/fit_prior82.py)
with 263,140 parameters each. Only the 11,234 fitting lines' integer
targets supplied the 474,874 characters per epoch. No held text or
images entered fitting. The three reserved sign IDs remain output
classes with no positive training targets. Their input embeddings
receive no examples. Each epoch included 92 batches, two with only
one row. The per-batch mean loss gave these tails full updates.

| Seed | Fit s | First training loss | Last training loss |
| --- | ---: | ---: | ---: |
| 1217 | 199.51 | 3.400 | 1.941 |
| 1218 | 177.67 | 3.488 | 1.912 |
| 1219 | 191.26 | 3.446 | 1.914 |

After all three fits, the [search](../eval/line_candidates82.py) took
1.54 s for mixtures and candidate enumeration on cached emissions.
Total preparation, search, verification and serialization took 5.38 s.
The [new ranking](../eval/line_rerank82.py) took 7.55 s on four CPU
threads after 0.08 s to load the three models. These one-time
measurements exclude GPU inference and page processing.

The full scan reproduced every bounded path and score. The first
path matched every previous raw and logical winner. A separate process
reloaded the three models and matched all 11,232 candidates' neural
score records and choices byte for byte before scoring. Earlier
reference counts and baseline results agreed in every scope.
An independent review computed all 500,474 token contributions in
probability space, obtained every selected rank and reproduced the
edit sums, transitions, limits and 60 intervals. It used a separate
edit-distance implementation and convolution of folder counts.
Keep the models, candidate lists and diagnostics private. No new
application route, API, confidence rule or correction was introduced.

| Private evidence | SHA-256 |
| --- | --- |
| Earlier three-reader results | `525a156b1153102bd98ac56b905feaeafa47314788ed960cb065d977ac634b5c` |
| Three CPU models | `0672b6412f392384d2365b6c1340a714e745b1cf1d3dec01c945185f478d3f43` |
| Candidates and original scores | `193095446a5e79bc61db33af975ca8ce0bd7661ad4fb7d6dfec2099335504501` |
| Decisions | `c012eb1bf8e65357bd037aff38eea421d8fcfbc88613812b723474b841cff06f` |
| Aggregate evaluation | `4ad49a6aeab9be1c4ff58743fd75a802ed7b2f53e4d826eb2bf20a44d7447555` |
