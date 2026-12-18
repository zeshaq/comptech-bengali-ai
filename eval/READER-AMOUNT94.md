# Independent shape readings of the same printed numbers

Reader's [receipt replay](../results/READER-FIELDS92.md) had no wrong
observed amounts to challenge its comparison. On the already designed
[printed amount panel](../finetune/printed_words/AMOUNTS86.md), ask
two narrower questions. How often does a second reading of the ink
match the entire printed value when OCR is wrong? How often does it
match the same wrong reading? Freeze this analysis before the first
development observation. No change to OCR, training, thresholds or
the decision for study 86.

## Inputs and timing

Use the same 8,064 anonymous synthetic 512 × 80 rectangles. They
contain 1,536 amounts paired with their digits, 384 codes, 192 single
words per language, 128 two-value controls and 64 blanks. Each has
a clean and JPEG 65 capture. Do not select or discard by detector
outcome. Keep the complete 12-run order, inputs, outputs and scores
of study 86, including every high-scoring wrong reading.

After the OCR state lock, operate on the blind inputs in digest
order. Reproduce the original `ink.Line.observe` extent with cuts
suppressed and require the exact same word region as the model.
Use only Reader `704f612`'s original `amount_shapes.read` with
its pinned font files. No word, digit, length or other prompt.
Pass the original grayscale pixels in two fixed views.

1. Tight is the entire occupied extent.
2. Pad expands the same extent by two source pixels on every side
   within the supplied input.

Retain no-region and oversize failures without calling the routine.
Retain all other refusal reasons, including unavailability. Preserve
mixed scripts, signs and punctuation. The shape alphabet lacks the
taka sign. Never strip the sign to make a match possible. Score raw
tokens exactly without using financial syntax, external corrections,
admission rules, nearby words, confidence or proposed alternatives
to select a reading. In particular a pixel match does not establish
which field the number belongs to. This is an offline component
measurement, separate from Reader extraction or any caller policy.

## Fixed analyses

Seal both sets of decisions on all rectangles before linking to
the twelve frozen OCR streams and the references. Require exact
source coordinates for each crop operation. A primary OCR hit
requires an NFC-exact, correctly located complete field under
study 86. In the comparison, keep literal agreement and source
placement distinct. A token is a potential recovery only on a
located field with a wrong OCR string and a correct whole token.
No token fixes a missed or misplaced field. A shape token on
a blank, pair, ordinary word or alphanumeric code is out of scope
and receives no credit.

The **primary diagnostic** counts shared wrong strings between
the three Marks fits and Tight over all 9,216 amount readings
(1,536 sources × two captures × three fits). Preserve repetition
within source. Show the fraction of agreeing readings that are
wrong as well as the yield over all readings. Split exact
agreements, shared literal errors, misplaced agreements,
potential recoveries, disagreements against correct OCR, other
disagreements and inconclusive comparisons. Count wrong agreements
at raw score ≥0.99, and when all three seeds of an arm agree at
that level. Count the affected distinct sources. Report each
arm, seed, capture, amount format, digit script, digit-only view
and control separately. Include the exact read yield and failure
reasons of the independent routine once per image in each view.

For the secondary Pad minus Tight comparison, use the same Marks
opportunities and report changes in joint exact coverage, shared
wrong readings and potential recoveries per 100 amount readings,
with paired increases and decreases. Use 5,000 draws with replacement
of all 1,536 source groups in sorted digest order, keeping both
captures, all three fits and both views together. Use NumPy PCG64
seed 9401, linear 2.5 and 97.5 percentiles. These are conditional
descriptive intervals. No production threshold or choice of a new
crop follows. Any shared wrong agreement disproves exact verification
by that rule on this panel. Zero observed cases cannot establish
safety. Never overwrite the original reading or credit human review.

## Counting conventions fixed before observation

Use the original OCR rectangle for placement in **both** views, at the
same overlap threshold as study 86. Compare NFC strings. If either
reading is missing or empty, count an inconclusive comparison and
retain separate empty-text and missing-region counts. Among matching
nonempty strings, separate joint exact, located wrong and misplaced
agreements. Among differing strings, separate possible recoveries,
challenges to correctly located exact OCR and all other disagreements.
The shared wrong count also includes a misplaced agreement when the
literal is wrong. It excludes a misplaced match to the true literal.
Use these literal rules for the high-score subsets too. Unanimity
requires the same token and the same original rectangle for all three
high-scoring readings of one capture. Count such captures once per
arm. Count affected sources by distinct group digest within each scope.
