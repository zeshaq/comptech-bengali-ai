# Can repeated readings safely reduce manual checks of printed numbers?

Study 81 is a prespecified secondary analysis of the [spacing panel](PANEL78.md).
It uses the same predictions, so it is neither an additional validation
set nor a release test. Freeze the rules before training study 78.
Use all 5,376 distinct bands with all errors and all 4,096 supplied page
maps. Each map contains six bands. Treat a whole band as either passed
or referred to a person. Never change or concatenate the detector's
words. Use the unchanged Varied head and the mixed reader at seed 1217
for **every** actual output. No adjustment to the thresholds, new training
or extra model calls may follow from this panel.

## Decisions using output only

Evaluate all five rules. A snapshot is the complete ordered sequence
of integer boxes and NFC text. The high-score condition requires every
emitted word to have nonempty NFC text and its original word score at
least 0.99. This is a diagnostic threshold, with no probability
interpretation. An empty list can pass as blank. A missed numeric band
then counts as an unflagged error. Never use the label, number or
position of fields, original spacing, page map, word role, font or
band type to decide what passes.

| Rule | What must pass |
| --- | --- |
| All | Nothing is withheld |
| Single | The Varied 1217 list satisfies the high-score condition |
| Readers | All three Varied snapshots agree and all three satisfy the condition |
| Boundaries | All four heads at 1217 agree and all four satisfy the condition |
| Joint | All twelve snapshots agree and all twelve satisfy the condition |

The four heads and three readers share substantial training material
and code. No independence assumption or multiplied confidence is valid.
Check that Joint never passes anything withheld by either constituent.
A page passes only when **every** band passes without exceptions, including
the negative control. Report band-level automatic results separately
from pages without any referrals. A human outcome is unknown.

## Measure correctness after decisions are sealed

First authenticate transfers, inputs and models using
[the spacing driver](../../eval/print_spacing78_study.py). Freeze
a digest of all decisions in anonymous input order without referencing
the labeled panel. Recompute and verify this digest before scoring.
Retain study 78's ordered IoU ≥ 0.50 matching independent of text,
ink-contact definition of isolated, NFC correctness and leading zeroes.
Every reference word containing at least one decimal digit counts once.
A complete, correct numeric field must be **isolated, matched and entirely
correct**, including script, punctuation and letters. A missing, merged,
split, wrong or non-isolated numeric field fails. Count each unmatched
digit-bearing output and each digit-bearing output matched to a
non-numeric word as one extra numeric claim. Do not count a matched
wrong number twice. Record wrong values, script-only changes, correct
digits with wrong surrounding text and boundary failures separately.
Cross-check all reference, match and partition counts with study 78.

Primary is the count of numeric failures plus extra numeric claims
left unflagged by Joint on unique bands. Report the corresponding
fraction of the fixed reference field total, correct automatic fields,
numeric fields referred, total workload, wrong automatic ordinary words,
extra claims and results split by target shape, digit pattern, spacing,
number, price, stock identifier, initial zeroes and controls. Report
complete automatically correct pages and correctly placed words across
all page maps. Count references on referred bands against the automatic
coverage denominator. An automatically correct page must have exact
partitions, all located text correct and no numeric failures or extras.
Also report changes from Single to Joint and separate readers versus
boundary effects. Resample 256 whole source groups in sorted order
with replacement 5,000 times using NumPy PCG64 seed 8101 and linear
2.5 and 97.5 percentiles for percentage-point changes in pooled
automatic field correctness, unflagged errors per reference field,
referred bands and complete page coverage.

A follow-up on fresh inputs would require zero unflagged numeric
failures and extra numeric claims, at least 95% of all reference
numeric fields correct without review and at least 90% of all positive
bands passing. Report both safeguards and coverage even if all cases
are referred. A zero observed count cannot establish future safety.
No application or caller behavior changes.
