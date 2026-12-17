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
