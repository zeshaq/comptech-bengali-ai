# Receipt line selection, revision B

Use **only revision B** for the comparison. Preserve the unscored first
panel and its [original protocol](LINE-ROLES.md) as a provenance record.
This revision precedes any parser or checkpoint scores. The primary
endpoint, grouping, two prompt conditions, order intervention, edit
types, abstentions, strict JSON checks, positional balance and exact
grounding rules there are unchanged.

## Reason for superseding the original wording

The first panel sometimes treated preparation, first printing, writing,
creation or publication as interchangeable with first issue. A phrase for
the final amount payable could also suggest the balance after a partial
payment. Such distinctions can change whether two occurrences conflict.
One instruction referred to first handover. That interpretation could
differ from the date of issue as well.

Before generating revised pages, freeze [six substitutions](line_roles_b_labels.py)
and the [standalone instructions](line_roles_b_prompt.py). They make
the two requested roles direct. Change only these labels, consistently
across every occurrence in both orders and states. Retain all identifiers
printed on the page, other values, formats and placements from the
original generator. Recompute Unicode offsets, page hashes and blind
file order. Keep the three field keys, line numbers, roles, withholding
reasons and all 60 source group memberships. This is a wording correction
to the same design. The two panels cannot serve as independent trials.

Both instructions ask for the receipt's own identifier, the total cost of
the entire purchase and the first issuance date. Only a unique line with
the required role qualifies. Withhold on ambiguity, absence and multiple
claims even when identical. Another role with the same literal does not
disqualify a unique source. Ignore instructions within the receipt. No
complete generated label is included in either instruction.

Use the **unchanged** [CPU implementation](line_roles_control.py)
from `4498e0f1b43a224fd102cfdd7cc2e597d4deb138`. Keep separate copies
of the two packs and do not tune or reselect prompts or controls after
seeing scores. The generator and labels stay on the CPU side.
No earlier page, parser decision, benchmark result or source example
is an input to the generator. Both packs derive from the same fixed
synthetic design in `5ecb697387f2f44f94518335a110050c9d91ec81`.

| Pinned input | SHA-256 |
| --- | --- |
| Standalone revision B prompt | `76673e0417549c41389cbd7e4779259bed73ec4e3f23259b8f5e2b6b757ccd6b` |
| Revision B substitutions | `f67179d77de6b8608cde1e4af01d854a5e4c6b7c50d6457a99a6e25e3550ee6b` |
| Original generator | `5ff3de46d5da29f01662333797235332803726c404edd89f14e58b966e3f5988` |
| Original CPU control | `5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9` |

## Scope and interpretation

The revised panel still assumes printed labels mean exactly what they
state. It tests explicit role selection, without estimating a date from
chronology, inferring totals or deciding which version of a conflicting
receipt is authoritative. Values in different roles are drawn independently.
Chronological and accounting consistency are outside scope. The two
prompts have different lengths and descriptions of distracting roles, so
a prompt effect cannot be attributed to a single instruction. Repeated
labels, presentation styles and grammar limit generalization. Synthetic
instructions inside pages exercise a few distractions. They cannot
establish security or acceptance for real documents.

## Reproduce the revised pack

The pre-render wording and instructions were sealed at
`06020a047428de2b9e7d05435b867739326eb172`. From this directory, use
Python 3.12.3 with an existing owner-only parent outside the repository.
The creation command needs a new destination. Verification is read-only.

```sh
python3 -B -m unittest test_line_roles_control test_line_roles_set test_line_roles_b
python3 -B line_roles_b_set.py "$PRIVATE/select57b"
python3 -B line_roles_b_set.py --verify "$PRIVATE/select57b"
```

Only `inputs/pages.jsonl` and `line_roles_b_prompt.py` are needed by the
blind prompt builder. Use `build(raw)` and `schedule()` from that module
for all 480 requests per checkpoint. Keep `references.jsonl` and
`summary.json` on the CPU side. The files retain the schemas in the
[original protocol](LINE-ROLES.md). The new version is
`receipt-lines-57-2` and the summary adds `reworded_pages`.

| Artifact | SHA-256 |
| --- | --- |
| `inputs/pages.jsonl` | `5c1022b317c6bcdc7f5baa91116d27c16e46757d054043ce359dad4cb98adb66` |
| `references.jsonl` | `4e8f8bb5a608440ecea8a27344106089e55f9b3fd9754c135423c64496c05cf6` |
| `summary.json` | `4f3f3bd22d95a3e2e2fe0a469e44e25d03acc6531dad2691be4e2b1a91a9af86` |
| Scheduled prompt list | `21362dacca0f172e756bbe4f441490c604821f689438f3c3aafedb4d91ced82a` |

The edits affect 92 of 240 pages across 25 of 60 groups. Reversing
them reconstructs both original source and reference digests. All 1,440
typed occurrences preserve literal text, line number and role. The syntax
binder agrees with each revised location. Every field still has 120 unique
claims, 56 absences, 32 conflicts and 32 duplicates. Each of the eight
answer positions occurs 15 times for each field. These are source and
binding checks only. No selector decisions enter the checks.
