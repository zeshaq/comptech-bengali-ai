# Confidence on the spacing study

Use the [two private spacing splits](../finetune/printed_words/SPACING.md)
and the primary observer verification for each split. This supplementary
CPU study changes no segmentation or OCR output.

## Fit and freeze

For each of `parent`, `narrow`, `relative`, `local`, `context`, fit a new
word model and a separate whole-line model using only **fit** emissions.
Use the [existing standardized logistic fit](../eval/line_confidence.py),
unit L2 penalty, unpenalized intercept and unweighted examples. No previous
coefficients enter these ten fits. Freeze all ten together before producing
the reviewed test report. The operator records that order and the approved
digests separately. A hash verifies bytes and cannot establish chronology.

* Match regions to gold once by geometry at IoU ≥ 0.5, maximizing count
  then total overlap. A correct word also requires exact text and script.
  A correct line requires all words, no extras, correct order and line
  envelope IoU ≥ 0.5. `extent_loss` counts primary joint successes failing
  the last test. Emissions on blank images are incorrect. Missing outputs
  receive no fabricated probability.
* Keep the existing CTC probability and log terms, contrast, recognized
  character and script flags, lengths, geometry and count features.
  Treat a gap logit ≥ 0 as selected. Discard magnitudes and all four
  margin features because a routed logit may come from either head.
  Add the narrowest adjacent selected gap and widest rejected interior
  gap per word. Use the corresponding extrema across the whole line for
  its model. Divide by observed ink height and use zero for an empty set.
  No group, image identity, reference or rendering factor is a predictor.

## Test

[The evaluator](../eval/spacing_confidence.py) measures Brier loss, log loss,
fixed-bin calibration error and reliability for all emitted words and
lines. Compare with raw CTC and the product and minimum of CTC scores.
For the pooled Brier differences (estimate minus baseline), resample
whole source groups 2,000 times with seed 121729. These are descriptive
intervals for this synthetic population.

At **0.90 and 0.99**, retain scores at or above the threshold. Report
retained, rejected and absent separately for each unit. Word decisions
use individual probabilities. Line decisions retain or reject all the
evidence on that line, including missed words and extras. `risk` is the
error fraction among emissions in the partition. `share_of_gold` and
`correct_per_gold` use all positive lines or all gold words as denominators.
Retained `blank_emitted` counts false line accepts on blanks.
`digit_risk` counts errors in the ordered literal digits of gold words,
with misses included. `value_errors` ignores script but preserves leading
zeros. `digit_emit_risk` counts whole-word mistakes among digit-bearing
predictions, including extra regions. Empty denominators return null.

Compare `multi/regular` with `narrow` and `middle` on lengths 2–7.
Use `long/regular`, `long/narrow`, `long/middle` and `uneven` for 3–7.
Keep blank and single-word controls separate. The `regular` aggregate
includes single words. Calibration does not establish deployment safety
or transfer to handwriting.

## Offline replay

Use Python 3 with Pillow and NumPy. Supply approved SHA-256 values
independently for each report and the frozen model file. `RUNS` contains
`spacing40-{split}-{arm}` directories. Use private paths outside Git.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
S=eval/spacing_confidence.py
python3 -B -m unittest discover -s eval -p 'test_*confidence.py'
python3 -B "$S" fit "$STAGE" "$RUNS" "$FIT_REPORT" "$MODEL" --report-sha "$FIT_SHA"
# Freeze the returned model_sha256, then obtain the approved test report.
python3 -B "$S" score "$STAGE" "$RUNS" "$TEST_REPORT" "$MODEL" \
  --report-sha "$TEST_SHA" --model-sha "$MODEL_SHA" > "$AGGREGATE"
```

The scorer checks the model and code before opening the test report.
Each phase binds the primary report, stage summary, observer summaries,
ordered observations, projected predictions and reference and input
manifests. The primary study verifies the pixels, runtime and route.
Only aggregate results and evidence digests go to standard output.

## Locked test results

**All five estimates lowered average Brier loss. None achieved 99%
line accuracy among the predictions retained at 0.99.** The errors
were concentrated in some spacing conditions. A high score on these
synthetic examples does not justify automatic acceptance.

There were 4,608 positive images and 192 blanks. Every arm emitted a
line on each positive image and abstained on every blank. No line
lost credit on the additional envelope check. The 20,544 reference
words gave different numbers of emitted regions and errors across the
[segmentation methods](PRINTED-LINE-CONTEXT.md). In particular, a
method that misses many words can still assign accurate probabilities
to the subset it emits.

### Probabilities on emitted observations

Lower values are better for all losses and calibration errors. The log
loss uses natural logarithms. ECE is the fixed-bin expected calibration
error. The final three columns evaluate the fitted estimate in both tables.

| Arm | Emitted words | CTC Brier | Fitted Brier | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 14,501 | 0.1150 | 0.0224 | 0.0988 | 0.0131 |
| Narrow | 24,122 | 0.3849 | 0.0651 | 0.2632 | 0.0361 |
| Relative | 17,795 | 0.1075 | 0.0421 | 0.1729 | 0.0128 |
| Local | 23,681 | 0.3570 | 0.0682 | 0.2645 | 0.0343 |
| Context | 24,605 | 0.3832 | 0.0567 | 0.2263 | 0.0252 |

| Arm | Emitted lines | Product Brier | Minimum Brier | Fitted Brier | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 4,608 | 0.2270 | 0.2289 | 0.0431 | 0.1545 | 0.0158 |
| Narrow | 4,608 | 0.5392 | 0.5429 | 0.0738 | 0.2628 | 0.0380 |
| Relative | 4,608 | 0.2282 | 0.2303 | 0.0750 | 0.2628 | 0.0190 |
| Local | 4,608 | 0.5176 | 0.5205 | 0.0773 | 0.2676 | 0.0298 |
| Context | 4,608 | 0.5910 | 0.5936 | 0.0618 | 0.2181 | 0.0257 |

The following 95% intervals are for fitted Brier loss minus the named
baseline within each arm. All 15 intervals lie below zero. They compare
probability estimates for the same outputs, with 2,000 draws of complete
source groups. They do not compare quality between segmentation methods.

| Arm | Word vs CTC | Line vs product | Line vs minimum |
| --- | ---: | ---: | ---: |
| Parent | [-0.0995, -0.0859] | [-0.1979, -0.1700] | [-0.1999, -0.1715] |
| Narrow | [-0.3413, -0.2971] | [-0.4977, -0.4322] | [-0.5014, -0.4357] |
| Relative | [-0.0708, -0.0599] | [-0.1687, -0.1379] | [-0.1707, -0.1401] |
| Local | [-0.3098, -0.2672] | [-0.4730, -0.4075] | [-0.4758, -0.4104] |
| Context | [-0.3477, -0.3051] | [-0.5635, -0.4965] | [-0.5660, -0.4989] |

### Fixed acceptance thresholds

Risk is the share of retained outputs that were wrong. The last column
divides **correct retained** outputs by the full reference count. It
penalizes misses and rejections. Each line decision accepts or rejects
the entire predicted sequence. All absent lines were blanks, so none of
those 192 images contributes a retained false reading.

| Threshold | Arm | Kept lines | Rejected | Absent | Errors | Risk | Correct / 4,608 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.90 | Parent | 1,401 | 3,207 | 192 | 29 | 2.07% | 29.77% |
| 0.90 | Narrow | 945 | 3,663 | 192 | 69 | 7.30% | 19.01% |
| 0.90 | Relative | 1,695 | 2,913 | 192 | 70 | 4.13% | 35.26% |
| 0.90 | Local | 991 | 3,617 | 192 | 67 | 6.76% | 20.05% |
| 0.90 | Context | 1,053 | 3,555 | 192 | 55 | 5.22% | 21.66% |
| 0.99 | Parent | 344 | 4,264 | 192 | 8 | 2.33% | 7.29% |
| 0.99 | Narrow | 333 | 4,275 | 192 | 22 | 6.61% | 6.75% |
| 0.99 | Relative | 263 | 4,345 | 192 | 18 | 6.84% | 5.32% |
| 0.99 | Local | 342 | 4,266 | 192 | 17 | 4.97% | 7.05% |
| 0.99 | Context | 442 | 4,166 | 192 | 12 | 2.71% | 9.33% |

At 0.99 the mean scores exceeded empirical accuracy in every arm.
For relative, the retained error fraction rose from 4.13% to 6.84%
as the accepted population shrank. These nested subsets differ in
composition, and a higher threshold did not reliably reduce risk.

| Arm | Mean retained score at 0.99 | Observed line accuracy |
| --- | ---: | ---: |
| Parent | 99.51% | 97.67% |
| Narrow | 99.67% | 93.39% |
| Relative | 99.42% | 93.16% |
| Local | 99.63% | 95.03% |
| Context | 99.67% | 97.29% |

The word estimates operate separately. An absent word has no matched
region and no estimated probability. Kept and rejected include extra
regions, so those counts plus absent need not equal the reference count.

| Threshold | Arm | Kept words | Rejected | Absent | Errors | Risk | Correct / 20,544 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.90 | Parent | 10,618 | 3,883 | 8,325 | 126 | 1.19% | 51.07% |
| 0.90 | Narrow | 10,718 | 13,404 | 3,115 | 353 | 3.29% | 50.45% |
| 0.90 | Relative | 13,848 | 3,947 | 4,269 | 426 | 3.08% | 65.33% |
| 0.90 | Local | 10,985 | 12,696 | 2,857 | 343 | 3.12% | 51.80% |
| 0.90 | Context | 11,995 | 12,610 | 2,348 | 387 | 3.23% | 56.50% |
| 0.99 | Parent | 6,964 | 7,537 | 8,325 | 75 | 1.08% | 33.53% |
| 0.99 | Narrow | 6,498 | 17,624 | 3,115 | 186 | 2.86% | 30.72% |
| 0.99 | Relative | 5,999 | 11,796 | 4,269 | 113 | 1.88% | 28.65% |
| 0.99 | Local | 6,396 | 17,285 | 2,857 | 165 | 2.58% | 30.33% |
| 0.99 | Context | 7,825 | 16,780 | 2,348 | 167 | 2.13% | 37.28% |

### Spacing and digit risk

Each cell below is **wrong lines / retained lines at 0.90**. Single
words use 192 images. The next three columns use 1,152 images each
at lengths 2–7. The final four use 960 images per condition at lengths
3–7, paired by source and paper.

| Arm | Single | Regular | Middle | Narrow | Long regular | Long middle | Long narrow | Uneven |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0/92 | 15/830 | 7/430 | 1/14 | 14/679 | 7/328 | 1/6 | 6/35 |
| Narrow | 0/36 | 11/442 | 10/271 | 17/114 | 11/306 | 10/154 | 15/45 | 31/82 |
| Relative | 6/81 | 12/793 | 12/533 | 34/251 | 11/643 | 11/418 | 27/181 | 6/37 |
| Local | 3/33 | 12/471 | 10/290 | 17/113 | 11/340 | 9/176 | 16/48 | 25/84 |
| Context | 0/44 | 13/429 | 9/301 | 21/171 | 12/319 | 8/199 | 16/91 | 12/108 |

At 0.99 on uneven spacing, narrow retained 16 incorrect lines from 10
groups and local retained 11 incorrect lines from seven groups. Neither
retained a correct line in that condition. The small repeated samples
limit inference. Context retained 14 lines with two errors, parent six
with one error, and relative only one line.

On retained lines, count ordered digit errors against gold words bearing
digits, including any missed region. The middle count in each threshold
group is the number of those errors caused by a missing region. The
prediction-side column counts whole-word errors among emitted regions
containing digits, including extras. The literal and decimal-value error
counts coincided. No retained line had the specific dropped-first-zero
pattern. Word-level acceptance at 0.90 did retain one such error for
relative.

| Arm | 0.90 gold errors | Missed | Prediction errors | 0.99 gold errors | Missed | Prediction errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 13/1,731 | 3 | 26/1,741 | 9/489 | 1 | 16/495 |
| Narrow | 80/916 | 63 | 43/879 | 34/270 | 27 | 18/254 |
| Relative | 22/1,989 | 8 | 42/2,000 | 4/289 | 0 | 10/293 |
| Local | 78/1,006 | 57 | 50/975 | 24/275 | 18 | 14/264 |
| Context | 60/1,151 | 35 | 39/1,127 | 8/429 | 6 | 7/425 |

### Independent CPU review

The review bound the frozen model to the fit report, checked all ten
target counts and reconstructed the standardized features from the
stored observations. The means and scales matched. At the saved weights
the largest absolute component of the penalized gradient was below
0.000000361, within the specified convergence tolerance of 0.000001.
No coefficient was refitted.

A separate calculation reproduced all five arms across the 11 test
subsets, including eligibility, bins, losses, the three decision states
at both thresholds and all 15 paired Brier intervals. Agreement verifies
the calculations on these frozen observations. The hashes cannot prove
chronology or independence from training beyond the audited inputs.
Fonts, rendering and repeated source groups restrict external validity.

| Reviewed artifact | SHA-256 |
| --- | --- |
| Fit report | `847bca3e6021d8b2b2530bb9d25fa595dda921dc43fdbe543d33b540457955f2` |
| Frozen model | `4d383cf1147cf14fc7c0a9a1e57a7dc70ccad6c140b1651836e6a3c213826a18` |
| Test recognition report | `c7165805042207c09519eefa5cbb5213b162399a34a51b1905bea1dcff00360b` |
| Confidence report | `f60486d4d3c6c40bb993f6b4d066e63516049935c047686a31e73a6335477693` |
