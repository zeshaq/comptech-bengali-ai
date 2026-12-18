# When the same handwriting line stays matched, what changes?

The [width check](../../results/GUARD98.md) found one more line
on a repeated diagnostic and lost 14 net correct conjuncts. Before
attributing either effect to the reader, separate changes in assignment
from changes in recognition. Also check whether tied edit alignments
can explain the conjunct difference. This is a secondary analysis of
known results. Do not change the rule or choose a new model.

Use only the [sealed study 98 evidence](GUARD98-RUN.md) and
[references](DATA.md). These are derived from the BN-HTRd v4 training
archive by Md Ataur Rahman et al., CC BY 4.0. All private material,
including line identities, recognized strings and locations, stays
in the lab. No new inference, changes to the beam, external calls,
Desktop files, training or releases. Preserve the original controls.

## Paired accounting

Repeat the three comparisons Guard minus Base, Learned minus Base
and Guard minus Learned in that order. Use the original character
prior first and the plain beam descriptively. Both observations in
a pair use the identical search setting. Reassemble the geometry,
occurrences and assigned detector ordinals from study 98. Check
all six pairs of endpoint totals against its final score. Include
unmatched references with empty readings. Show four unlabelled
references and unmatched proposals in the original geometry inventory
but exclude them from line text scores.

Partition the 702 linked references into the same matched detection,
gained, lost, reassigned and missed by both. Require the same scan,
reference ordinal **and** detector proposal ordinal for the first
group. Matching is independent of text. Do not pair by raster digest,
recognized text, similarity or line number alone. Report grapheme
edits, exact lines, digit strings with script, decimal values,
inventions and conjuncts. Show the same-detection counts on the
less familiar subset and its complement. Within the full same-detection
group break out changes in padded width, unpadded resized width
and source rectangle height separately as lower, equal and higher.
These partitions overlap one another. A width change can accompany
other changes. No causal or routing inference follows.

## Conjunct alignment

Keep the original diagonal-first edit traceback and the existing
grapheme and conjunct definitions. Within a matched line compare
correctness at the **same reference grapheme occurrence**. Count
gross gains and losses by the existing five conjunct classes. Give
alignment-independent bounds by retaining the minimum and maximum
number of exact reference conjuncts over **all minimum edit paths**
for each reading. Also track which individual conjuncts match on
every path and which match on any path. A guaranteed loss requires
a match on every old path and none on any new path. Define guaranteed
gains symmetrically. Positions need not be independent, so compute
the bounds on the total by dynamic programming separately from these
per-position checks. For a conservative comparison allow independent
tie choices even on equal output strings.

The main diagnostic asks whether the **upper** possible change
in the number of correct conjuncts on the same linked detections
with the prior is below zero for Guard minus Base. A negative upper
bound rules out edit tie choice as a complete explanation for that
loss. A range reaching zero is inconclusive. These are deterministic
alignment bounds on the observed lines, not sampling intervals.
Verify with an independent implementation and small exhaustive
examples. No acceptance, performance or writer generalization claim.
