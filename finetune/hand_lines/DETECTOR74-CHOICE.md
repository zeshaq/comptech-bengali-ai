# Selecting the detector on development folders

The [initial design](DETECTOR74.md) keeps the 25 comparison folders
out of selection. Development on seed 1217 prompted a second [voting
rule](peaks74.py). With the actual training targets supplied directly,
the first decoder missed 32 of 7,456 fit and eight of 1,383 development
boxes at IoU ≥ 0.50 and threshold 0.12. Nearby centers shared votes.
The second decoder smooths over fewer rows, assigns each vote to the
nearest retained peak and rounds the source rectangle before checking
for overlap. The same diagnostic missed two and one respectively.
This bypasses the network. Do not treat it as measured detector accuracy.

Train both the fixed and translated, rescaled and contrast-varied
versions at seeds 1217, 1218 and 1219. Keep 60 epochs, batch size 12
including the tail, and the [original procedure](../../eval/hand_train74.py)
for all six runs. Use absolute private sibling paths for source and
output. Record every evaluation snapshot, but use only epoch 60 in
selection. Use the original batch order and runtime. Compare the raw
five-channel maps averaged across three fixed fits, across three varied
fits and across all six. Average in fixed-then-varied order within each
pool, increasing seed within each training type, using FP64 and casting
once to FP32. Report each individual as a diagnostic.

Measure both voting rules at 0.06 through 0.66 by 0.06. These are vote
masses, with no confidence interpretation. Rank pooled candidates by
complete ordered development pages at IoU ≥ 0.50, then pooled F1 at
0.50, then pooled F1 at 0.75, then fewer networks, then lower threshold.
Resolve exact ties in fixed, varied, combined order, original decoder
first. Freeze the winner and the baseline before opening comparison
scores. Do not retrain on the 25 folders. This is a development choice
after seeing early seed-1217 curves. Report all six pooled maxima.
