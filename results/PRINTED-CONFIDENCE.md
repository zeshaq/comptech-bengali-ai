# Scoring a printed word and a complete line

## Prospective check · 17 December 2026

The [independent evidence check](PRINTED-EVIDENCE.md) showed why both
coverage and score reliability matter. This separate study measures
the probability that an emitted word or line is correct, including its
location. Keep the [two new pools](../finetune/printed_words/CONFIDENCE.md)
away from recognition and boundary training. Use the fit pool only to
estimate score coefficients. Freeze the coefficients and scorer before
reading the validation observations or their references.

Use the final `syllable-27` checkpoint, original `1337e86` inference,
batch 32, unchanged observed ink and greedy CTC. Capture all candidate
gap logits, the observed extent and pixel range in addition to raw
output. Check that projecting back to raw readings reproduces the
pre-existing batch of 2,176 development images byte for byte.

### What counts as correct

* Use the original [geometry-only assignment](../eval/printed_evidence.py)
  at IoU ≥ 0.5. A predicted word requires a match and exact nonempty
  raw text including case, punctuation, script and leading zeroes.
  Extra proposals and empty readings are errors. Report missed
  reference words separately, also in the joint recall denominator.
* A complete line needs all words correct, in order, with no extra
  regions and an observed ink extent at IoU ≥ 0.5 with the union
  rectangle of the reference words. An emitted line on a blank is
  wrong. Record absent lines without a score. Count every missed line
  against the full positive denominator and every blank response
  separately. Never replace an empty reading with a guessed value.
* No threshold is an acceptance policy. Every crop with no output or
  an invalid line remains unresolved in a content exercise, even if
  the input is a blank control.

### Models and diagnostics

Fit independent unweighted logistic regressions to emitted words and
lines. Standardize numeric inputs using fit observations only. Minimize
summed binary log loss plus half the squared coefficient norm, leaving
the intercept unpenalized. Include raw greedy CTC probability and its
logarithmic transforms, script and length, observed dimensions and
contrast, nearby accepted and internal rejected gap margins and line
aggregates. Use no reference feature, document identifier, font,
condition, style label or fitted word score as an input. Keep every
inference word, extent, text and raw likelihood unchanged.

Compare with raw CTC at word level and the product and minimum of raw
scores at line level. Report Brier score, log loss, eight-bin calibration
error, coverage and observed errors above 0.90 and 0.99. Show performance
on all validation images, clean and stressed views, and each kind of
stress separately. Resample 2,048 whole groups with replacement 2,000
times for paired Brier differences. These intervals address variation
across these invented groups only. Measure word correctness with all
reference words in the denominator and line correctness with all 3,584
positive images. Assess the 512 blanks separately. Preserve the sealed
validation report even if the estimates regress.
