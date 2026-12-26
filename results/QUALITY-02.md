# Quality 02 · 26 December 2026

**Keep routing unchanged.** No crop could pass this rule. The highest
fitted native reliability for syllable-27 was below the lowest Muse
image-based estimate. Edge strength therefore changed which crops were
checked but could never change the reading. The [locked comparison](QUALITY-02-PROTOCOL.md)
cannot tell us whether a different substitution rule would succeed.

The harness reproduced the pinned archive checks, then separated three
books for fit (31 pages and 965 crops) from three for diagnosis (60 pages
and 1,494 crops). It checked for overlap by book and crop. All six books
were previously examined. No held-out evidence or model requests were used.

## Reader confidence

Lower Brier and expected calibration error (ECE) are better. Correctness
means that an emitted word matched in the Real 114 page alignment.
Estimates do not measure omissions, numeric safety or geometry.

| Reader and signal | Matched / emitted | Brier | ECE |
|---|---:|---:|---:|
| Muse fit constant | 11,410 / 11,843 | 0.04350 | 0.09096 |
| Muse edge strength | 11,410 / 11,843 | 0.04356 | 0.07209 |
| syllable-27 fit constant | 10,382 / 11,874 | 0.15841 | 0.22032 |
| syllable-27 edge strength | 10,382 / 11,874 | 0.15989 | 0.22082 |
| syllable-27 raw crop mean | 10,382 / 11,874 | 0.08946 | 0.07263 |
| syllable-27 calibrated crop mean | 10,382 / 11,874 | 0.10255 | 0.13275 |

Neither edge proxy improved Brier against its own constant. The fitted
native score beat its constant but regressed against the raw crop mean.
Muse lacks a native score in this archive. Its edge estimate cannot be
treated as native model confidence. No calibration package is promoted.

## Routing

| Selection | Simulated calls | Numeric conflicts | Replacements |
|---|---:|---:|---:|
| Muse | 1,494 | 0 | 0 |
| Low edge strength first | 1,769 | 47 | 0 |
| Matched hash order | 1,769 | 27 | 0 |
| Every crop | 2,988 | 115 | 0 |

Every arm matched 11,410 of 11,951 words and 61 of 94 numbers, with
433 extra words, 21 extra numbers and 25 numerically sound pages.
A disagreement count cannot identify which reader was correct.
The selective arm found more disagreements than the matched control,
but added 275 simulated calls without the required word gain.
The denominators differ from Selector 01, which used all six books.

Run `python3 -B -m eval.quality02 "$ARCHIVE" "$NEW_PRIVATE_DIRECTORY"`
as a standalone offline job with Pillow 10.2.0. Keep fitted tables
and private receipts outside Git. Summary SHA-256 is
`3a71b9cf5833fddce577de8ad9e282c5263b89cdc7b41f1616626ff16cef6b33`.
Independent review checked score ranges, totals, split logic and
interpretation. Only the harness checked individual private split membership.
