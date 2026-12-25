# Hybrid 01 · development feasibility · 26 December 2026

**Propose a separate inference-time study.** Choosing whole crop readings
with access to the transcript gained 237 words over Muse, above the
[locked minimum of 203](HYBRID-01-PROTOCOL.md). It gained 27 numbers
and emitted 22 fewer extra numbers. References supplied information that
a real selector will lack. No model, routing or release change follows.

The archive reproduced [Real 118](REAL118.md) and [Real 119](REAL119.md)
totals and per-book scores on 91 pages from six development books.
All 2,459 crops reconciled in manifest order after filtering the frozen
observations to the scored panel. The harness decoded references only
for the selected development pages. The 39 test books stayed closed.

## Primary comparison

| Reader | Words / 20,206 | Numbers / 298 | Extra words | Extra numbers | Numerically sound pages / 91 |
|---|---:|---:|---:|---:|---:|
| Muse | 18,620 | 228 | 1,486 | 57 | 29 |
| syllable-27 | 15,606 | 214 | 4,255 | 314 | 18 |
| Reference-assisted choice | 18,857 | 255 | 1,268 | 35 | 49 |

The ordered word ceiling was 18,869. The selected pages scored 12 words
below that ceiling under the unchanged scorer. The net gain was 1.17
percentage points. A page is numerically sound if every number matches
and none is added. A matched count cannot establish whether a caller
would silently accept an error. The archived comparison does not measure
review burden, routing latency, production call budgets or safe deployment.

## Overlap and lab controls

For each pair, counts give words / numbers. A rescue means only the second
reader matched that reference position. A loss means only the first did.
Neither count predicts the effect of routing a whole crop.

| First then second | Both miss | Rescues | Losses |
|---|---:|---:|---:|
| Muse → syllable-27 | 895 / 36 | 691 / 34 | 3,705 / 48 |
| Muse → base | 929 / 39 | 657 / 31 | 379 / 6 |
| Muse → v1 | 802 / 55 | 784 / 15 | 1,059 / 80 |
| syllable-27 → base | 842 / 35 | 3,758 / 49 | 466 / 10 |
| syllable-27 → v1 | 1,069 / 59 | 3,531 / 25 | 792 / 76 |
| base → v1 | 917 / 43 | 391 / 2 | 944 / 92 |

Across all four readers the uniquely correct positions were 122 / 2
for Muse, 159 / 6 for syllable-27, 54 / 3 for base and 137 / 2 for v1.
PaddleOCR comparisons remain lab-only.

| Lab control | Word ceiling | Words | Numbers | Extra words | Extra numbers | Sound pages |
|---|---:|---:|---:|---:|---:|---:|
| base alone | — | 18,898 | 253 | 1,288 | 20 | 47 |
| v1 alone | — | 18,345 | 163 | 2,519 | 132 | 17 |
| Muse + base | 19,184 | 19,168 | 258 | 931 | 26 | 49 |
| Muse + v1 | 19,060 | 19,045 | 231 | 1,087 | 54 | 33 |
| syllable-27 + base | 19,029 | 19,018 | 260 | 1,598 | 165 | 41 |
| syllable-27 + v1 | 18,719 | 18,698 | 209 | 2,045 | 236 | 28 |
| base + v1 | 19,069 | 19,057 | 251 | 1,176 | 22 | 46 |

## Reproduction and review

Run `python3 -B -m eval.hybrid01 "$ARCHIVE" "$NEW_PRIVATE_JSON"`
with the original archive layout and a new private output path.
The [harness](../eval/hybrid01.py) checks file and scorer pins before
comparison. Aggregate SHA-256 is
`3b4f77121674df560d4441d48c668abc0274bdbf5fbd5e7a30a0aa8bc9653f08`.
Independent review reconciled all four published totals and six pair
decompositions, checked the decision and compared the dynamic program
with exhaustive choices on 200 synthetic examples. The per-book checks
ran in the harness only. The compact receipt omits book identities.
