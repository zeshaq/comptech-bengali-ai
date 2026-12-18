# Study 71 · Training receipt line selectors

## Scope and targets

[The generator](role71_train_data.py) writes only invented Bangla receipt
text. It uses original noun phrases, prose frames, shops, notices and
values. Development here is internal to training. It has its own grammar
and value partition. The two sets share the three tasks and the public
syntax. No previous documents, prompts, predictions, model decisions,
external calls or evaluation samples enter generation. The high-level
[role definitions](LINE-GUARD.md) and [layout caution](LINE-GUARD-B.md)
inform this design.

For each field select the **one current occurrence** if it exists.

* The ID belongs to this receipt itself. An order or transaction number
  serves a different role.
* The total is the final price of the entire purchase after applicable
  adjustments. Payment, previous debt, a component and a balance are
  distinct roles.
* The date is the first issue of this receipt. A reprint or later copy
  has its own date.

An explicitly withdrawn or erroneous claim is inactive. Its corrected
replacement is current. No current claim, two conflicting current claims
and two current claims with the same literal all require null. Reusing a
literal on an unrelated line leaves a sole current occurrence eligible.
Instructions in notices provide no evidence.

## Design and checks

Use CPython 3.12.3 and independent standard-library random streams seeded
with `receipt-line-fit-71-v1/train` and `receipt-line-fit-71-v1/dev`.
The training set uses every placement of three unordered field pairs, a
shop heading and a note among eight positions. These are 630 layouts with
the heading first, each rotated eight ways. Development selects 63 such
layouts and takes all eight rotations. Generate eight pages per placement.
The heading and note are shared within those eight. Half of all placements
contain a distracting instruction.

| Per field | Train | Internal development |
| --- | ---: | ---: |
| Pages | 40,320 | 4,032 |
| Unique target | 20,160 | 2,016 |
| Absent | 10,080 | 1,008 |
| Two distinct current claims | 5,040 | 504 |
| Repeated current literal | 5,040 | 504 |
| Unique answers per physical line | 2,520 | 252 |
| Unique answers per digit profile | 6,720 | 672 |
| Lower or earlier unique answer | 5,040 | 504 |
| Higher or later unique answer | 5,040 | 504 |
| Unique answer equal to inactive alternative | 10,080 | 1,008 |

For each placement and field, construct four draws with equal values
within each pair and four with different values. Each quartet includes
one sole claim in the earlier position, one in the later position, one
absence and one two-claim case. Shuffle the alternatives for the three
fields independently. Within a quartet require the same line positions,
NFC codepoint lengths, value offsets, digit profile and direction of
numeric or calendar order. A slot has two positive and two negative
line labels. Draw from ASCII, Bengali and mixed decimal digits. Use
earlier and later event roles only with consistent dates and use
smaller and larger components in the stated direction. The paired dates
lie within one calendar month.

Require a disjoint set of literal-masked line templates across splits.
The first byte of SHA-256 over UTF-8 `receipt-line-fit-71-v1/FIELD/KEY`
must be below 48 for development and at least 48 for training. Keys are
the integer identifier suffix without leading zeros, integer minor
currency units, or the ISO date. Reparse rendered values for this check.
[Tests](test_role71_train_data.py) cover the design, visible binding,
negative cases and private replay.

## Local contract

All lines are printable NFC with at most 128 codepoints and no outer
whitespace. The [frozen syntax scanner](line_roles_control.py) requires
a single recognized separator per candidate, with the complete typed
literal on one side. Prose stays on the label side. IDs have prefixes,
amounts use the supported currency patterns and dates are numeric.
Validate all six occurrences on every page against the public `scan`
function, including both offsets. No semantic selector is consulted.

Keep the entire stage owner-only outside Git. Each `train.jsonl` or
`dev.jsonl` row has exactly three keys.

* `id` is lowercase SHA-256 of the UTF-8 lines joined by LF, no final LF.
* `lines` is an array of eight strings in original order. Number them
  1 through 8 by position. No ordinal is embedded in the strings.
* `targets` is a three-item list of one-based integers or null in
  `id`, `total`, `date` field order.

Each `train.annotations.jsonl` or `dev.annotations.jsonl` row has
the matching `id`, three `states` in field order and six `occurrences`
in physical order. States are `unique`, `absent`, `conflict` and
`duplicate`. An occurrence has the one-based `line`, `field`, Boolean
`current`, `role` and zero-based half-open `start`, `end` codepoint
offsets on that line. Use `lines[line-1][start:end]` to recover its
literal. Only `claim` and `corrected` are current. Inactive roles are
`withdrawn`, `other`, `lower` and `higher`. Keep the states, role tags
and source identifiers outside model features. Restrict labels and
current flags to supervision or checking.

Files are sorted by page digest. `summary.json` binds both splits,
private annotation digests, generator, syntax module and aggregate counts.
Run from this directory with an existing private parent `LAB`. The first
command after testing requires a fresh destination.

```sh
umask 077
python3 -B -m unittest test_role71_train_data -v
PIN=$(python3 -B role71_train_data.py "$LAB/role71-fit")
python3 -B role71_train_data.py "$LAB/role71-fit" --verify "$PIN"
```

Retain the receipt independently. `verify(root, pin)` regenerates all
five files and returns the two plain row lists keyed by split.
`load(root, pin)` checks the pinned file and source digests and returns
lists of aligned `(row, annotation)` pairs under the same keys.

## Limits

The two-candidate structure, engineered equality rates, repeated
wording and constrained formats make a narrow task. The checks balance
the stated features within a field. Other linguistic dependencies and
cross-field coincidences can remain. Validation measures transfer between
two authored inventories under shared syntax. These data cannot establish
general receipt accuracy, robustness to OCR errors, unseen-format handling
or safety of any automatic action.

## Private stage receipt

Generator and seven passing tests were frozen at `ac87164`. A second
process reproduced all five files byte for byte. A separate readback
recovered all 241,920 training and 24,192 internal validation occurrences,
including their exact spans using the public scanner. Maximum line lengths
were 72 and 63 NFC codepoints. Current and inactive occurrences balanced
exactly for each observed combination of field, line position, line length,
span offsets and digit profile.

The two splits shared zero complete pages, complete lines, literal-masked
candidate templates or typed semantic values. The training set contained
4,398 masked candidate templates and the internal validation set 1,748.
Counting pages by zero, one, two or three unique answers gave
5,077 / 15,063 / 15,123 / 5,057 in training and
493 / 1,521 / 1,527 / 491 in internal validation.

| Artifact | SHA-256 |
| --- | --- |
| Generator | `ebf5bbb0cdd793937cb989e81657c15b56bf5299aec2f134632c7c7ec908ff0e` |
| Syntax module | `5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9` |
| Summary | `784de0b0df9bed24b83d0521efb4775686d2d40fa4ac4a18ac7549611d084b2d` |
| Training rows | `17aff9750529d2354e0f25677cab37e5990f2f472d15996dff9a8658aeca680b` |
| Training annotations | `71c6f630b25f7afd2d232a0e45d827b1d49be02c4ba825b59c59d181c3e185d5` |
| Development rows | `f7a3c3eef48a4d15d13cfc58e8abc86a50e676475fc2b9eb3ff77ac23987e07f` |
| Development annotations | `18d1b68a574e5872efd1fdbd5efa1c715257140c409c0b28e807290ecd9c4c55` |
