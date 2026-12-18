# Can three readers agree on a line without agreeing on timing?

The [earlier language experiment](../../results/RERANK82.md) found a
correct reading somewhere in the original 16 candidates for only 266
of 564 less familiar lines. A character can also be emitted on different
frames by different readers. Averaging probabilities at each frame
assumes the readers should agree on timing. Test the alternative of
scoring the whole candidate under each reader separately so that each
can align its characters independently.

This is an offline CPU comparison using [existing observations](WRITER-VARIATION.md).
Keep the three final Both readers from study 61, seeds 1217 through
1219, on all 702 internal diagnostic lines. Retain the original 564
less familiar lines, the other 138, all eight folders, all frames and
the line with an unseen character. These are repeated measures on
BN-HTRd v4 training material by Md Ataur Rahman et al. under CC BY 4.0.
See [data preparation](DATA.md) for the crop audit, credit, internal
split and modifications. Use only verified, cached logits, character
weights and anonymous slots until all choices are sealed. No new data,
training, tuning, GPU run, OCR replacement or service integration.

## Candidates without references

Restore the [existing prefix search](ENSEMBLE-SEARCH.md) at width
16 with the [same four-gram](PRIOR80.md). For each line collect all
16 raw paths from the arithmetic frame mixture. Require identity
with study 82 including scores, order and every raw winner. Append
each of the three individual seed searches in ascending order, each
also at width 16. Discard duplicate **raw** paths after their first
occurrence. Keep the original 16 positions. Record membership and
rank in each search separately. There are 16 to 64 candidates per
line including any unexpected marker IDs. Recheck all four lists
against a full scan without the block bounds.

## Scores and decisions

Use the original FP64 log-softmax of each seed and the original
FP64 frame mixture. For each candidate y, compute its CTC probability
under each stream by summing over every valid alignment to that
string, including blanks between adjacent equal targets. Compute in
log space. No extra floors, temperature, path length scaling or
postprocessing. The empty candidate uses only the all-blank path.

Use the fixed sum of extension weights from the stored four-gram,
once per character in y, including the original length bonus.
The **frame** score adds that term to log CTC probability under
the frame mixture. The **sequence** score adds the same term once
to the arithmetic mean of the three single-reader log CTC probabilities.
This is a geometric mean across readers before adding the prior.
Both scores recompute all alignments, including paths pruned during
candidate search. The search itself remains approximate. Use FP64
and accurate summation. Break exact ties by the first union position.
Use each original raw path throughout. Convert to logical order
once for interpretation.

| Method | Candidate pool | Criterion |
| --- | --- | --- |
| Original | First 16 | Original prefix search winner |
| Frame16 | First 16 | Frame |
| Sequence16 | First 16 | Sequence |
| Frame | All distinct | Frame |
| Sequence | All distinct | Sequence |

Test the forward recurrence independently against invented cases
with known sums and a second CTC implementation. Require every score
to be finite and independent of the thread count. Verify frozen
candidate hashes, likelihoods, prior terms, choices, shapes, slot
order and input checksums. Seal the five anonymous decisions before
opening the existing scoring references. Replay without changing a
decision or score and require the original result to match the archive.
Report wall times and storage for this offline comparison separately
from GPU costs and limit thread counts.

## Paired decision

Primary is **Sequence minus Original** in grapheme error percentage
points on the 564 less familiar lines. Report all other methods
relative to Original. Also compare Frame to Frame16 and Sequence to
Sequence16 for the effect of candidate expansion. Compare Sequence
to Frame on each pool to separate alignment scoring from expansion.
Use [the existing measures](DECODE.md), including exact and literal
lines, word and code point edits, aligned conjuncts, digit sequences,
digit values and inventions on lines without digits. Preserve new
mistakes as well as removals. Use the full distribution of 8⁸ ordered
draws of the eight folders with replacement and existing nearest-rank
95% limits. Exclude zero denominators only on the affected metric.

After sealing, use the references to report how often the normalized
answer occurs in the first 16 and enlarged pool, plus each pool's
minimum achievable grapheme edit sum. Those are bounds on what a
selector could do, with no recognition credit. Report changes in
chosen reading and how often new options actually win.

Continue to fresh comparisons only if the upper primary limit is
below zero, with no net drop in normalized exact lines, correct
conjuncts, exact digits or digit values and no net increase in
invented digits on that same primary subset. Report any failure.
This repeated development test cannot establish generalization
or release eligibility.
