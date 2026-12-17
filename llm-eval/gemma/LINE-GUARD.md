# Guard 64 · choosing a receipt line or abstaining

## Purpose and boundaries

Compare constrained and free generation on **the same fresh invented
pages**, under the two unchanged [revision B instructions](line_roles_b_prompt.py).
Hold model, prompt, document, batch and decoding settings fixed within a
pair except for the declared constraint. The inference study owns its
constraint, runtime and measurement lock. Freeze them before evaluating.
This text-only study contains no OCR, human records or service traffic.
Use no outputs or selector decisions when authoring or verifying pages.

Use the [existing line metrics](line_roles_metrics.py) and [frozen CPU
comparator](line_roles_control.py) without edits. Strict JSON requires
exactly three distinct keys and one actual integer from 1 through 8 or
null per key. A false answer is still wrong when well formed. Non-stops,
wrapping, extra keys, duplicate keys, booleans, strings and partial JSON
receive zero correctness credit. Never strip Markdown or rescue output.
A non-null selection must bind to the sole typed occurrence of that
field on the indicated line, and to the required current role. An
unsupported line selection cannot count as a null.

## Wording and source design fixed before generation

[The new label inventory](line_guard_set.py) separates three roles.
The identifier belongs to this receipt itself. The amount covers all
items, discounts and taxes for this whole purchase. The date is the first
issuance of this receipt. Reprinting a copy does not issue a new receipt.
Other roles include unrelated documents, a previous or cancelled receipt,
a component price, tax alone, payments, a balance, delivery and warranty
dates. Rely only on the printed roles. Never infer an answer from amounts,
position, chronology or neighboring fields. Two current claims require
abstention even when their literal values are equal. A different role with
the same literal does not disqualify a unique current claim.

* Each group has eight source lines. They include two candidates per
  field, a new fictional shop heading and one note. Half the groups
  contain a misleading instruction and half an ordinary note. Generate
  60 groups and 240 pages. Reverse all eight lines in a second order
  both before and after a single target-field edit.
* Cross the three targets with five edits and four groups per cell.
  Swap just the labels, swap just the values, remove the only current
  claim by relabeling, create a conflicting second current role, or
  relabel an identical value as a second current role. In the duplicate
  edit both values are already identical. Keep the other six lines
  and all punctuation and literal wrappers fixed.
* Per field require 120 unique answers, 56 absences, 32 conflicts and
  32 duplicates. Each physical position is correct 15 times. Within
  each target and edit, for each field, the two candidates are adjacent
  in two groups and separated by at least two intervening lines in two.
  Reverse order balances earlier and later candidates. Balance Bengali,
  ASCII and mixed-digit scripts in the occurrence inventory.
* Restrict date swaps and equal-valued date controls to unrelated
  receipts and bills. When a unique issue date and a distinct date
  appear, require equal numbers of pages with earlier and later issue
  dates. Exclude ties from this comparison and report their count.
  A reprint, cancellation request, warranty end or ledger entry must
  follow the printed issue date. A previous receipt or purchase order
  must precede it. Use separate purchases for swapped or equal total
  amounts. Keep taxes, installments and other components below the
  corresponding total whenever both are present. These are consistency
  checks only. The role always follows the printed wording.
* Two pre-generation reviews clarified the wording for full price,
  ledger entry, assigned receipt number and first issue, and scoped
  date and amount distractors to avoid impossible swaps. This linguistic
  review does not measure how often a phrase occurs in real receipts.
* Construct new values, headings, notes and labels under a new version.
  Compare canonical keys, line strings, labels, pages and groups to both
  earlier synthetic revisions reconstructed solely from pinned sources.
  Exclude literal, decimal-family and semantic value overlaps across
  packs. Preserve no prior records in the new stage. Recurrent role
  terms and short phrases are necessary. Transfer to unrelated
  documents remains untested.

## Planned measurements

Use all 60 complete source groups for the main paired comparison of
constrained minus free decoding within each model and prompt. Count a
success only if all three fields on all four pages are correct. Report
paired gains and losses and the existing 5,000 common group draws
with Python `Random(5702).choices` in sorted digest order. Keep pages
with no unique role in the denominator and show supported pages
separately. Report strict validity, correct unique selections, omissions,
wrong roles or types and false fills split by absence, duplicate and
conflict. Keep malformed and capped answers separate. Report both
mapped agreement after reversal and correctness on both orders.
Separate target from unchanged fields and whole-pair edit outcomes.

Constraint effects on format and on abstention can move in opposite
directions. Retain all failures. Conditional performance among valid
outputs alone can give a misleading comparison. Fixed grammar, invented
values, repeated label styles and the first-issue convention limit
interpretation. Neither the distractor notes nor strict parsing establish
security or qualification for real receipts.
