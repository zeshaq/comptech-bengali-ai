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

## Verified input receipt

The protocol and wording were committed at `d099711` and refined at
`85d96c2` before generation. The generator and tests are at `c838a02`.
From this directory, use CPython 3.12.3 and an existing private parent
directory outside Git. Omit `--verify` only to create a fresh stage.
Creation refuses an existing destination.

```sh
umask 077
python3 -B -m unittest -v test_line_guard_set.py
python3 -B line_guard_set.py --verify "$HOME/bengali-lab-1217/guard64"
```

Transfer only `inputs/pages.jsonl`, with unnumbered plain text and its
UTF-8 SHA-256 ID. Keep the references and summary local. Verification
regenerates all three files and checks their exact bytes, roster and
permissions. The prompt digest covers the ordered 480 strings encoded
with the frozen JSON serializer. Tokenizer and inference checks belong
to the separate runtime study.

| Artifact | SHA-256 |
| --- | --- |
| Generator | `1c99a3c8ed3cfa3e70259c94919f910a0f9cd57c66cd2873f906eff256aa6357` |
| Summary | `558fd2e1b5bedf37a7bff91755239b511e7330f2b9805d902ed12f3874ff8d07` |
| Blind pages | `a48efe00a43b2c8176a67534e9f4239fb1146121a5b8ce9e7d9ec80ed8088ef7` |
| References | `369ebb4cf6e042ae7f5976484d4672d2fcae13378b0ed1622f2b073c26e49250` |
| Prompts | `16e27a572c3a23728808984b8d6d0973fdb1820252c3712d34911c63cb89d14b` |

All 72 labels and 321 distinct literals occurred. Against both older
revisions, exclusions covered page and group IDs, complete labels,
normalized lines and literals, script-independent digit sequences
with and without leading zeros, numeric ID suffixes, amounts in minor
units and calendar dates. Formatting functions and syntax binding
remain common across panels.

Of 240 pages, 26 have no unique field, 100 have one, 82 have two and 32
have three. Each field has 160 printed candidates per script profile.
Exactly half of every role category has adjacent candidates. Among the
100 unique date answers with unequal dates, issue comes earlier on 50
pages and later on 50. The other 20 unique answers have tied dates.
Removing reversals gives 25 earlier, 25 later and 10 ties. Across source
groups with any unique date, 11 show only earlier dates, 10 only later,
8 both directions and 7 only ties. Each amount and numeric ID comparison
also has 50 lower, 50 higher and 20 equal values at page level.

These balances describe individual factors. They do not balance every
combination of wording, script, edit, proximity and amount. In particular
the unrelated purchase and date distractors recur often because they
allow plausible swaps and ties. Component charges occupy a lower range.
The 60 paired groups are the unit of uncertainty. A second order and an
edited page each reuse the original wording.
