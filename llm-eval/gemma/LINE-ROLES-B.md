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
