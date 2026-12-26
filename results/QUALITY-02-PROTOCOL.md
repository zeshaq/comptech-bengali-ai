# Quality 02 · development diagnostic · 26 December 2026

Reconcile the four locked [Hybrid 01](HYBRID-01-PROTOCOL.md) readers,
ledger and manifest before scoring. Use the six previously examined
development books only. Order books by SHA-256 of the book key, take
the first three for fitting (31 pages) and the remaining three for
diagnostics (60 pages). Require disjoint books and crop IDs. Stop on
changed pins, image digests, order, or word counts. No further tuning,
held-out access, new model calls, fresh-source claims or production use.

## Confidence

Hypothesis: independently fitted reliability bins improve emitted
word Brier score over the reader's constant fit precision. A positive
label is an emitted word aligned by the existing Real 114 page scorer.
Numbers, marks and omissions do not enter this metric. Carry the
score of a crop to its emitted words. Report sample size, Brier and
ten fixed equal-width bin expected calibration error. Fit with
one success and one failure of smoothing per bin. Use fit-only quintiles
of horizontal RMS grayscale difference between adjacent pixels as an
edge-strength proxy for both readers. For syllable-27 additionally
compare the raw mean native score per crop with its calibrated value
in five equal-width score bins. Muse has no archived native confidence.
Keep calibration parameters private. Report any regressions.

## Routing

Hypothesis: selecting low edge-strength crops first beats Muse and a
matched hash-order policy by at least one exact word, without increasing
extra words, losing numeric matches or sound pages or adding extra numbers
against Muse. Cap fallback at floor(crops / 5) per page. Break quality ties
by manifest ID. Use SHA-256 of the crop ID for the matched control. Include
an always-query arm. In all three, switch only if calibrated syllable-27
native reliability exceeds Muse's calibrated edge proxy, the alternative
passes Selector 01's plausibility test and neither output has a number.
Keep numeric disagreements for review. Score all pages with Real 114.
Report simulated calls, replacements and conflicts. Stop after this replay.
