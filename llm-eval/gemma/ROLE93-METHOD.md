# Should a reader learn the role and the status of a receipt line separately?

The [earlier learned selector](../../results/ROLE71.md) reduced false
claims about absent fields but made more mistakes on duplicate and
conflicting claims. Test a controlled question with new Bangladesh
Bengali phrases. A printed line can name the right role but describe
a canceled value. It can also give a current value for the wrong role.
Here a line is eligible only if both the role and the status are right.
This is a text task on invented receipts. No API, service, external
language model, real document, prior label inventory or model output
enters training or evaluation.

## Language and sampling

Two separate authors receive the definitions and the label format,
without access to one another's wording or earlier benchmarks. Three
roles are the ID of this receipt, the final cost for the entire purchase
and the first issue date of the receipt. The four labels of each family
give the correct role in force, the same role revoked, an unrelated role
in force and that unrelated role revoked. Each label stands on its own.
No instruction or cross-line resolution is required.

Use all training forms from 24 pairs of nouns and 16 pairs of status
frames per type. The 1,152 families give 4,608 distinct typed labels.
Fit an alphabet to NFC casefolded training labels alone. Keep the
independent author's 32 other families per type (384 typed labels)
sealed until both grammars, this protocol and the model code are
fixed. Check naturalness and polarity independently. Fix a genuine
annotation or grammar defect before inference. Never screen examples
on classifier scores. Report exact training overlap, unseen characters
and the result after excluding touched blocks as descriptive sensitivity.
Keep every block in the primary estimate.

## Matched fits

Use the [study 71 convolutional encoder](role71_model.py), a field
token, 32-dimensional embeddings, kernels of widths 2, 3, 4, 5, 7 and
11 with 48 channels each, GELU, masked max and mean pooling and 0.25
dropout. Replace the terminal projection with two logits in **both**
conditions. Average binary cross entropy across rows and logits.

* **Direct** learns the single eligibility bit twice, once per logit.
* **Separate** learns the right-role bit at the first logit and the
  in-force bit at the second. Both labels are available for every row.

Start both models from the same tensors for each of three paired
seeds 1217, 1218 and 1219. Use the fixed study 71 order and schedule
on the new rows sorted by typed label. Independently seed a CPU
generator at 71000 plus the model seed. Reshuffle each epoch for 60
epochs of 144 batches of 32 with no tail. Use single-threaded
deterministic FP32 CPU AdamW at 0.002 with weight decay 0.01. Retain
only the final checkpoints. Verify matching initial states and all
orders. The two conditions differ in supervision and class balance.
Neither receives a literal, a source index, wording from another
line, a hint about its family or an indication of task difficulty.

Average the three seeds' sigmoid outputs for each head separately.
In **both** conditions count a candidate only if both means strictly
exceed 0.5. Select its original one-based line only if there is
exactly one such candidate. Preserve null otherwise. Report the
corresponding decisions for each seed, the unchanged lexical control
and always withholding. Do not tune probabilities or ties.

## Blind pages

Pair the two test families for each field in each of 16 disjoint
blocks, after independent shuffling by field. In a directed comparison
let P, R, O and X mean the four forms in the order above. Use both
family directions. Each has the eight following conditions.

| Left and right | Values | Required decision |
| --- | --- | --- |
| P and R | different | first |
| P and O | different | first |
| P and X | different | first |
| R and P | identical | second |
| R and O | different | withhold |
| O and X | identical | withhold |
| P and P | different | withhold |
| P and P | identical | withhold |

Independently vary line placement, case order per field, decimal
script, leading zeroes, separators and literal side under a fixed seed.
The receipt contains six candidate lines and two unrelated notices.
Use the original [syntax and binder](line_roles_control.py) without
calling the semantic rules to construct or filter cases. Keep both
the original and exact reversed order. A repeated literal on an
inactive line is harmless. Two current claims always require withholding
even with equal literals. Check every span and every constructed answer
independently. Order input rows by SHA-256 of their exact UTF-8 text.
The inference step receives only those anonymous inputs and weights.
Seal all page answers and scores before joining the separate references.

## Decision

The primary difference is **Separate minus Direct in exact field
decisions**, including abstentions, on all 512 pages and 1,536
opportunities. Require the correct source line and complete original
typed span. The eight cases supply equal supported and unsupported
denominators. Report paired gains and losses, support and false claims
by type and cause, all-field pages, complete 32-decision field blocks,
complete blocks across all three fields, and both seed and reversal
consistency. Repeated positions or literal changes do not give
independent lexical evidence.

Use 5,000 draws of the 16 whole blocks with replacement, sorted by
block index, NumPy PCG64 seed 9301, linear 2.5 and 97.5 percentiles
of paired percentage-point changes. This small conditional interval
is descriptive of these authored blocks. Carry the method to fresh
phrases only if the lower limit exceeds zero, all three seed changes
are positive, supported recall and complete-page counts do not drop,
and false assertions do not rise on absence, conflict or duplicate
claims separately. Record any new false assertion even when net
counts decrease. Neither outcome authorizes a release.
