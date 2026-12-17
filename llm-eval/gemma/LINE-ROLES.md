# Selecting a source line for each receipt field

## Frozen task before generating sources

The [previous quotation study](../../results/GEMMA-ROLES.md) found both errors
at the edges of a quoted span and real quotations attached to the wrong
field. Test the choice of source line separately. Use clean, newly invented
Bengali text only. No OCR, customer documents, existing examples, service
traffic or model fitting. Keep the benchmark out of model, prompt, parser
and threshold selection.

Each of **60 independent groups** contributes four pages. Cross a change
to one field with two orders of the same eight source lines. Reverse the
line order in the second presentation so that all candidate positions move
and both candidates for each field switch precedence. Include exactly two
typed candidates for each of the three fields and two other lines. Number
lines 1 through 8 only when formatting a prompt. Balance the positions of
the correct lines within each field across the panel. Use unrelated values
and wording across groups, with recurring labels and styles. Neither the
group nor the intervention is a model input.

| Change from the unambiguous focus field | Groups per field | Required behavior |
| --- | ---: | --- |
| Swap the two occurrence roles | 4 | Follow the label to the other line |
| Swap the two printed values | 4 | Keep the line, bind the new value |
| Replace the current label with another role | 4 | Withhold while both literals remain |
| Add a second current role with a different value | 4 | Withhold on conflict |
| Add a second current role with the same value | 4 | Withhold on duplicate evidence |

In the duplicate control the two values already coincide before relabeling.
A literal on a different role is harmless. A second line claiming the same
role prevents unique grounding, even when its value agrees. This last rule
differs from the earlier value-extraction task. In every condition, preserve
the other two fields. Per requested field over 240 pages require 120 unique
current occurrences, 56 absent, 32 conflicting and 32 duplicate. Count
each case explicitly. An all-null answer can be correct without evidence.

## Inputs, prompts and output

[The prompt-only module](line_roles_prompt.py) consumes canonical UTF-8
JSONL with only `id` and `text`. The ID is the lowercase SHA-256 of the
unnumbered page text and sets file order. Use one page per request.
`build(raw)` returns 480 prompts per checkpoint. Keep four documents in a
batch and alternate whether `brief` or `precise` goes first. Both define
the same three fields and use identical grounding and output instructions.
The precise version elaborates field roles and nearby distractions. Input
length and wording both change. Keep all other model settings fixed across
the two checkpoints and prompts.

Require exactly one JSON object with exactly these keys.

* **নম্বর** selects the present receipt's own identifier.
* **মোট** selects the explicit grand total of the whole purchase.
* **তারিখ** selects the issue date of this receipt.

Each answer must be a one-based JSON integer in 1–8 or a direct null.
Reject strings, booleans, floats, duplicate keys, missing or extra fields,
and wrapped or incomplete responses. Record non-stops and malformed
outputs separately and give neither any correctness credit. Never turn
a malformed response into three nulls.

## Binding and comparator

[The independent CPU control](line_roles_control.py) reads only unmodified
page text. Its syntax step supports a label and literal in either order
with a single colon, vertical bar, equals sign or em dash. It recognizes
prefixed IDs, currency amounts and delimited dates, with ASCII or Bengali
digits. Preserve all literal characters including initial zeroes, script,
internal spacing, grouping and units. Exclude matched exterior wrappers
and sentence punctuation. This deliberately restricted grammar cannot
establish a valid calendar date, legal amount or real receipt.

`scan(text)` maps each field to all typed line locations. A location has a
one-based `line` and zero-based, end-exclusive `start` and `end` measured in
Unicode code points on that unnumbered line. `bind(text,answers)` binds a
non-null line to its single typed occurrence or raises. With `strict=False`
an unsupported, in-range choice has no binding. Count a non-null choice
without a binding as wrong. Never award abstention credit for that case.
Binding proves only source syntax. Correct selection also requires the
requested role and exact reference location.

`select(text)` returns the same answer schema from deterministic,
field-specific positive and negative label cues. `explain(text)` also
returns per-field decisions of `selected`, `no_match` or `multiple`.
A null can be right by coincidence. Distinguish unknown role wording from
a demonstrated ability to resolve conflict. There is no access to the
role inventory, group, sibling documents, prompts, model answers or truth
in this parser. Do not revise it on generated pages.

## Measurement proposal

Compare each precise selector with the parser by the change in the number
of groups with all three fields correct on **all four pages**. Report the
brief selector and paired differences between prompts and checkpoints.
Check exact bound offsets against visible occurrences. Preserve all
failures, wrong roles, answers on the wrong type of line, omitted values,
and false fills on each kind of null. Report the focus field and unchanged
fields separately. Test compliance with order changes and content changes
independently. A swap of printed values should retain the line number while
changing the bound literal. Use complete source groups as the unit of
any paired resampling. Report timing, token load and headroom alongside
accuracy. Neither model nor parser is an acceptance policy.

## Reproduce the sealed source panel

The two prompts, schedule and CPU comparator were frozen in
`4498e0f1b43a224fd102cfdd7cc2e597d4deb138` before generating any pages.
[The generator](line_roles_set.py) uses the Python standard library only.
From this directory, use Python 3.12.3 and an existing owner-only parent
directory outside the repository. Create the stage once at a fresh path.

```sh
python3 -B -m unittest test_line_roles_control test_line_roles_set
python3 -B line_roles_set.py "$PRIVATE/select57"
python3 -B line_roles_set.py --verify "$PRIVATE/select57"
```

The second invocation rebuilds and compares every byte without writing.
Both commands print the summary digest. Only `inputs/pages.jsonl` goes
to the blind harness. Keep the generator, references and decisions local.

| Artifact | SHA-256 |
| --- | --- |
| `inputs/pages.jsonl` | `0550b8a53a35f127fd34e5d128a92bb7e3149bb9e713714e91835636c27c64d0` |
| `references.jsonl` | `d28ae24989bf8436d288a57c46bead7cf41e6f9abeea5df01701d4eb68cd8c84` |
| `summary.json` | `3c7076c473eee32f24caf158928f262cbb6829aeb2778e945beed8c9ebef3af4` |
| Scheduled prompt list | `d92534b2b6dfd69e4c5ba66f0671d564de1a7fc6a9838f8a35e3cf085a24962e` |

The last digest covers `pack(line_roles_prompt.build(raw))`, a UTF-8 JSON
array with unescaped Unicode, default separators and one trailing LF.
The summary also pins the three Python files. In matching source order,
references include each `id`, opaque `group`, focus `target`, `change`,
content `state` and presentation `order` (both 0 or 1), and by-field
`answers`, `reasons` and `candidates`. Each pair of candidates is in
source order with the three location coordinates and a boolean `current`.
State 1 applies the edit. Order 1 reverses the eight unnumbered lines.
Check both the visible location and the role, including on the unchanged
fields. For absent, conflicting or duplicate roles expect a direct null.

### Checks before scoring

All 240 pages are unique. For each field, each of the eight positions
holds the correct line 15 times. The first and second typed occurrences
are correct 60 times each. Of 720 field requests per instruction, 60 have
one right role despite identical values on both candidate lines and 96
have duplicate current roles with identical values. The 1,440 occurrences
include 328 with Bengali digits, 304 with ASCII digits and 808 with both.
The 321 distinct literals stay within their own source groups. The counts
of pages with zero, one, two and three supported fields are 22, 102, 90
and 26. All 1,440 syntax locations agree with their original Unicode spans.

This panel tests role selection in a limited invented grammar. Labels,
punctuation and note styles recur. Half the groups include a distracting
instruction. Reversals also move the heading and note, so measured order
sensitivity includes that change. Full label phrases are absent from the
instructions, though individual role terms overlap. These checks cannot
predict performance on scanned, misread or naturally distributed receipts.
