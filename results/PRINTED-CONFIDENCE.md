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

## Frozen validation · 17 December 2026

**The fitted scores were more reliable, but they still assigned high
confidence to nonexistent text.** One of the 475 line scores at or above
0.99 came from a blank. The other 474 exact readings cover just 13.23%
of the 3,584 positive crops. Neither score is a release threshold.

The [observer](../finetune/printed_words/observe_confidence.py) at
`03e7f48` recovered byte-identical development predictions on all 2,176
images. The final [fit and scoring code](../eval/printed_confidence.py)
at `e2ab531` checked the split and receipts before opening validation
observations. The fit had 11,001 correct of 13,501 emitted words and
2,626 of 3,623 emitted lines. The word and line fits converged in 12 and
11 steps. An independent replay checked the fit. The score model was
locked before validation. No recognition parameter changed.

| View | Complete lines / positives | Correctly located and read words / references | Missed words | Extra regions | Empty result on blanks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 1,677 / 1,792 | 7,011 / 7,168 | 52 | 23 | 256 / 256 |
| Blur | 305 / 448 | 1,411 / 1,792 | 236 | 410 | 52 / 64 |
| Faded | 252 / 448 | 1,185 / 1,792 | 479 | 498 | 47 / 64 |
| Skew | 213 / 448 | 1,028 / 1,792 | 628 | 319 | 48 / 64 |
| Tight spacing | 81 / 448 | 245 / 1,792 | 1,464 | 440 | 43 / 64 |
| All stress | 851 / 1,792 | 3,869 / 7,168 | 2,807 | 1,667 | 190 / 256 |
| Clean and stressed | 2,528 / 3,584 | 10,880 / 14,336 | 2,859 | 1,690 | 446 / 512 |

Among 13,167 regions, 11,477 located a reference word, 597 of those
read it incorrectly and two regions had empty readings. Joint recall
was 75.89% and precision 82.63%. Positive line recall was 70.54%.
All 32 positives without a line were faded. The 66 blanks that produced
text regions accounted for 357 extra regions. Stress views reuse the
clean groups. The four stress rows sum to the all-stress row.

### Reliability on emitted results

Lower values are better. Intervals show the fitted score minus the
respective baseline, resampling whole clean and stressed pairs. The
calibration error uses the eight fixed probability bins.

| Target and method | Brier | Log loss | Calibration error | Paired Brier difference, 95% |
| --- | ---: | ---: | ---: | ---: |
| Word, raw CTC | 0.05211 | 0.28585 | 0.07035 | −0.03593 to −0.02399 |
| Word, fitted | 0.02231 | 0.08572 | 0.00630 | |
| Line, product | 0.07144 | 0.36161 | 0.08110 | −0.03315 to −0.02203 |
| Line, minimum | 0.07442 | 0.38353 | 0.08835 | −0.03618 to −0.02497 |
| Line, fitted | 0.04389 | 0.15894 | 0.01272 | |

| View | Word Brier, raw → fitted | Line Brier, product / minimum → fitted |
| --- | ---: | ---: |
| Clean | 0.01117 → 0.00785 | 0.03784 / 0.03797 → 0.02860 |
| Blur | 0.05528 → 0.02167 | 0.04728 / 0.05203 → 0.04160 |
| Faded | 0.12472 → 0.04681 | 0.08979 / 0.09712 → 0.06551 |
| Skew | 0.09198 → 0.04924 | 0.12857 / 0.13533 → 0.07009 |
| Tight spacing | 0.17633 → 0.04848 | 0.15004 / 0.15445 → 0.05871 |
| All stress | 0.10059 → 0.03942 | 0.10441 / 0.11020 → 0.05890 |

| Method | Errors / emitted ≥ 0.90 | Correct / all references | Errors / emitted ≥ 0.99 | Correct / all references |
| --- | ---: | ---: | ---: | ---: |
| Word, raw | 391 / 11,165 | 75.15% | 287 / 10,935 | 74.27% |
| Word, fitted | 113 / 10,563 | 72.89% | 19 / 6,524 | 45.38% |
| Line, product | 172 / 2,611 | 68.05% | 116 / 2,454 | 65.23% |
| Line, minimum | 172 / 2,612 | 68.08% | 116 / 2,464 | 65.51% |
| Line, fitted | 54 / 2,324 | 63.34% | 1 / 475 | 13.23% |

Of the 19 wrong word results scoring at least 0.99, 13 had no matching
word, including two on blanks. Six were at the right location with
incorrect text. At 0.90 the corresponding counts were 45 and 68. Better
confidence estimates cannot bring back missed words. The drop under tight
spacing motivates a separate boundary study on new inputs. Keep this
validation set closed. These estimates have no measured reliability on
scans of real documents, other fonts or a changed recognizer.

### Replay

Use the pinned [two pools](../finetune/printed_words/CONFIDENCE.md) and
[observer](../finetune/printed_words/observe_confidence.py) on each
blind input directory. Keep the observation directories and the output
model private. Use a fresh destination and check the fitted hash before
validation.

```sh
umask 077
S=eval/printed_confidence.py
python3 -B "$S" fit "$POOLS" "$FIT_RUN" "$MODEL"
PIN=e3c2ee9a15fab3e56ed5069ce9210aec49faa99189798b4c6d651838336e1d61
python3 -B "$S" validate "$POOLS" "$VALIDATION_RUN" "$MODEL" "$PIN" "$DEST"
```

| Artifact | SHA-256 |
| --- | --- |
| Recognizer | `ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2` |
| Validation observations | `c1a0405330edde05b510ac0d73a5189684769ff029af0016a819f67b6bfacc0a` |
| Validation scores | `40dd50e0ec8c63679b1ca1d984d19ccbef9ac3836fb562bb8d306a30f3a5ec2c` |
| Validation metrics | `ed05e073ab1ac502a33a3a43dce37cded966417241b7ebc2f1ab44699b5804e8` |

The [Reader exercise](READER-LINE-CONTENT.md) checks structure and
placement separately with the same measured content.
