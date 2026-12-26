# Error 01 · descriptive development replay

Hypothesis: archived Muse pages lose a smaller fraction of Bengali
conjuncts than syllable-27. Use only the [Hybrid 01](HYBRID-01.md)
archive after exact control reconciliation. Compare all 91 development
pages without tuning. Require the same 20,206 words, 298 numbers and
103,501 reference characters for each reader. Stop on any mismatch.

Use the Real 114 page scorer for exact word and numeric losses, extras
and unmatched reference code points. These are ordered-match counts,
not edit distance. Segment NFC page text with the existing gcer scorer.
Count reference conjuncts outside Real 114 matching blocks on those
clusters. Separate pages with fewer, equal or more crop bands than
reference lines as a layout proxy. Report words missed in each bucket.
This cannot identify the cause of a mismatch. Stop after this comparison.
Keep the held-out books closed. No new model calls or routing decision.
