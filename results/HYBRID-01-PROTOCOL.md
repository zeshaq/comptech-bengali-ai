# Hybrid 01 · archived development feasibility

Use the [document factory protocol](../docs/DOCUMENT-FACTORY.md#hybrid-ocr-experiment).
Freeze the comparison before scoring. Process only the six development books.
Require the recorded hashes, identical ordered manifest after excluding
set-aside crops, 91 pages, 2,459 crops, 20,206 words, 298 numbers and
exact Real 118 and 119 aggregate and per-book reproduction. Stop on any
mismatch. Use the existing page alignment for all measured scores.

Hypothesis: a reference-assisted whole-crop choice between Muse (primary)
and syllable-27 recovers at least 203 net words (one percentage point)
with no loss of matched numbers and no increase in extra numbers over Muse.
Report extra words and page-level numeric soundness. A pass permits only
a proposal for an inference-time study. Keep both Paddle readers in a
separate lab diagnostic. No fresh model calls or held-out evidence.

Compute common misses, rescues, regressions and unique hits by reference
position. For each pair, maximize ordered word matches by dynamic programming
over whole crop alternatives, breaking ties by number matches and then
preferring the primary on ties at each crop boundary. This relaxed alignment
gives a word ceiling because every scorer match is an ordered match.
Recover one witness and rescore its actual pages unchanged with Real 114.
Use that rescore for the gate. Never treat this reference-assisted choice
as an inference rule or an exact optimum for the page scorer.
