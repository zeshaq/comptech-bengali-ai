# Can a small model learn when a Bengali receipt line is current?

Train a line classifier from scratch on independently authored,
invented Bengali receipts. Compare how well it transfers to a
different author's grammar. Every method receives the original text of
one eight-line receipt at a time. Return a line number for the receipt's
own identifier, the final whole-purchase total and the first issuance
date. Withhold a field when there are zero or multiple current claims.
Equal amounts in distinct current claims still require withholding.
An obsolete or revoked claim cannot supply an answer.

The task is text selection, with exact typed span verification. No OCR,
scans, hosted model, user data, service route, document storage or
deployment. The training author and test author work separately. They
share the semantic and syntax specifications only. Neither sees the
other grammar before their respective locks. Do not screen either
grammar by a model or rule result. Audit for overlap after freezing
and keep every case. Resolve ambiguity by independent review before
inference. Any diagnostic that uses held results must be reported as
such and cannot change these methods.

## Fixed readers

1. Use the unchanged [lexical control](line_roles_control.py) from
   study 64, SHA-256
   `5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9`.
   Also record an always-null diagnostic.
2. Use its public syntactic form and span checks to extract the visible
   label on each candidate line. Require exactly two typed candidates
   per field. Supply only field type and the label in NFC and casefolded
   form to the classifiers. Withhold values, positions, time direction,
   numbering, surrounding notes and the other lines. This deliberate
   constraint exploits the specified local scope of revocation and the
   source format. It cannot handle arbitrary receipt prose.
3. Pool training occurrences by distinct (type, label). Count each form
   once with the fraction of current claims as its target. Record
   conflicts within identical forms. Do not report 40,320 rendered pages
   as independent vocabulary. Keep 4,032 train-author development pages
   separate. No parameter choice, early stopping, temperature fitting,
   threshold selection or retraining from these scores.
4. Fit a logistic control with character 2–5 gram TF-IDF, sublinear
   frequency scaling, L2 row norm, regularization C=4 and one score per
   typed label. Introduce a field-specific marker. Use both labels with
   fractional weights for any nonbinary targets. Save coefficients and
   vocabulary data without executable serialization.
5. Fit a character convolutional network at seeds 1217, 1218 and 1219.
   Use a training-only alphabet, distinct pad, unknown and field tokens,
   32-dimensional embeddings and 48 channels at each kernel width
   2, 3, 4, 5, 7 and 11. Apply GELU, masked maximum and mean pooling,
   dropout 0.25 and one binary linear head. Exclude wholly padded
   positions. Train on CPU in FP32 with one Torch thread, deterministic
   operations and a separate shuffle per seed. Use 60 epochs, batches
   of 32 including the tail, binary cross entropy with logits, AdamW at
   0.002 and weight decay 0.01. Keep each final state and loss curve.
   Average the three sigmoid scores for each candidate. The size of the
   distinct training lexicon makes a CPU fit sufficient.
6. Predict a claim when its score exceeds 0.5. Return the original line
   if exactly one qualifies. A second, conservative diagnostic requires
   every neural seed, the logistic model and the lexical reader to name
   the same line. Disagreement gives null. Record support lost alongside
   any reduction in false assertions. Agreement is no guarantee of truth.
7. Run the two locally resident Gemma checkpoints with the identical
   detailed [revision B prompt](line_roles_b_prompt.py) and unchanged
   [JSON schema](line_guard_run.py) from 64. Use greedy inference,
   thinking off, four requests at a time in digest order, 128 output
   tokens, one offline process per model, Google then Comptech on two
   reserved L40S cards. No candidate hints. Recheck both tokenizers
   before inference and every token path on CPU afterward. These
   checkpoints see whole pages including distractors. Their role is
   secondary. No assistant may change the wrappers or prompts based on
   the held text or prior answers.

## Decision

Freeze all small readers before any test predictions. Seal the text
roster, all methods and original raw answers before scoring. The
primary comparison is **three-seed CNN minus lexical control** on
complete groups. Each of 96 groups must pass all 12 decisions across
two paired states and two orders. Use 5,000 draws of the sorted whole
groups with replacement under Python Random(7101) and nearest-rank
95% limits on percentage-point changes. Require a positive lower
bound and no extra false assertions on the abstention set before
describing an advance on this panel. Neither test implies readiness.

Use the [strict scorer](line_roles_metrics.py) for page decisions.
Malformed or capped generations lose all three opportunities. Report
parse, pages, complete groups, supported-field recall and abstention
errors by cause. Separate wrong role, wrong type, omission, conflict,
duplicate, absence, reversal consistency and sensitivity to the edit.
Count the correct original line and literal together. A swap can preserve
the line while changing the value or the opposite. Also report every
individual seed and secondary method. Intervals condition on these
authored patterns and trained states. No tuning on this comparison.
