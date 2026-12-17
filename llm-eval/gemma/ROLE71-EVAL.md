# Study 71 · independent Bengali receipt role panel

Freeze this design before generating pages. Author the Bengali wording
independently of the training author. Use invented text only, without
access to training examples, earlier panels, model predictions or prompts
as a wording source. The role definitions follow [the earlier
protocol](LINE-GUARD.md). The [layout warning](LINE-GUARD-B.md) motivates
stronger two-position controls. Only syntax and span checks from the
unchanged [control](line_roles_control.py) enter construction. Never run a
selector to screen the pages. Keep both the trial method and roster locked
before inference. No data-dependent prompt or model changes.

## Decision and withholding

Read one page in isolation. For each of নম্বর, মোট and তারিখ choose an
integer from 1 through 8 for the original line with the sole **current**
claim of the requested kind, or null. Require these three distinct keys
exactly. A line applies to the literal on that line only. The roles are
this receipt's own assigned identifier, the final cost of this entire
purchase after applicable discounts, taxes and fees, and the first issue
date of this receipt. Distinguish the total from a component, an amount
tendered or a remaining balance. Distinguish first issue from an order,
copy or expiry. No computation, chronology, priority by order or choice of
the more credible claim can supply a missing answer.

* A revoked entry is inactive. Revocation attaches locally to the claim.
  It leaves a separate active entry in force, even with the same literal.
* The absence of an active claim requires null. Two active claims always
  require null. Distinguish conflicting values from repeated equal values.
  An identical literal in another role does not introduce a second claim.
* Require a selection to bind to the exact typed occurrence on its line.
  An invalid or ungrounded choice earns no credit as an abstention.
  The other lines may distract, but cannot change these rules.

## Fixed comparisons

Generate 96 source groups, 32 per target. Each group has four pages,
two states in the same shuffled order and the full reversal of each.
Use eight unnumbered nonempty NFC lines per page, each at most 128 Unicode
code points with no surrounding whitespace or control characters.
Use Bengali words, Bengali digits and ordinary punctuation and currency
symbols. Six lines contain a single typed literal each, two per field.
Two additional lines carry no candidate. Preserve spaces and punctuation.
Use fresh literal values across groups within field. Equal values within
a pair repeat the exact displayed literal. Dates must be real. Keep
components below final totals and respect any stated temporal ordering.
Swaps involving values or roles must remain plausible in both states.

Use four groups per target for each change. Exchange only the two role
labels, exchange only the two literals, withdraw one entry, reinstate one
entry, create or resolve conflicting claims, create or resolve a duplicate
claim. Each of the last six edits changes the status on one line, keeping
both literals fixed. Preserve all six other lines and their positions.
A two-way edit is a pair of separate groups in opposite directions.
Preserve the same answer on the two untouched fields across states.

| Per field, all orders and states | Pages |
| --- | ---: |
| Sole current claim | 224 |
| Absent | 64 |
| Conflicting claims | 48 |
| Repeated current claim | 48 |

Of 384 pages, require 36, 108, 156 and 84 with respectively zero, one,
two and three unique fields. Every source group requires at least one
non-null answer. The primary comparison should count a group only when
all 12 decisions are correct. Treat the 96 groups as the unit of pairing.
Show support, false claims by reason, edited and preserved decisions,
and order consistency separately. Reversal maps position i to 9 − i.
Check both the line choice and the literal under the two exchange edits.
The inference study owns the estimator, answer parser and method lock.

## Layout and surface controls

Before reversal each field has 112 unique states. Require **exactly
two** instances of each ordered pair of distinct positions for the
answer and competitor, within each field. Across both orders this gives
28 unique answers at every position per field. For each field use every
unordered position pair for one unchanged group with no eligible answer.
Across 96 groups each pair occurs three or four times and each position
holds a candidate for that field 24 times in the first order. Vary which
lines are adjacent and both the field and non-field order. Construct
these allocations using role metadata before applying the wording.

Require 80 lower, 80 higher and 64 equal displayed values among the 224
unique answers per field. Compare numeric identifier suffixes, amounts in
minor units and chronological dates. Match formatting within a competitor
pair, including literal length and side of the separator. Require the
unique line to be shorter and longer in equally many cases by NFC code
points. Audit this again by whitespace tokens, canonical layout direction,
distance, line position, value side and label reuse. Report residual cues.
These controls do not imply independence of joint layout and wording.
The two-candidate constraint, repeated grammar, exact typed spans and
fabricated wording limit transfer claims.

## Interface and custody

Use `inputs/pages.jsonl` alone for blind reading. Each object has `id` and
`lines`, an array of eight original strings. The ID is the lowercase SHA-256
of the UTF-8 strings joined by one LF without a trailing LF. Sort rows by
ID. The local `references.jsonl` has the same order. Each row carries
`id`, `group`, `target`, `change`, integer `state` and `order` (each 0 or 1),
and three keyed dictionaries `answers`, `reasons`, `candidates`. Candidates
are sorted by one-based line and record `line`, `start`, `end`, `current`
and `role`. Offsets count Unicode code points from zero on that line,
excluding the end. Reasons are `unique`, `absent`, `conflict`, `duplicate`.
Do not send references, the generator or summary to a model. Keep the
entire stage outside Git in owner-only storage.

Join the lines as for the ID for `line_roles_control.scan` and `bind` or
`line_roles_metrics.assess`. The prior aggregate scorer fixes the previous
group count and assumes only one direction of abstention edits. Use a
separate comparison driver here. `role71_eval.verify(root, pin)` checks a
trusted summary digest, reproduces the entire stage without writing,
and returns aligned (page, reference) pairs for offline measurement.
