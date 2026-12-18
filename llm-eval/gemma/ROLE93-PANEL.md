# Role 93 Bengali receipt panel

This is a synthetic, evaluation-only language panel for receipts in Bangladesh.
An AI assistant wrote and proofread the phrases from a task specification in
an isolated worktree based on `592b441`. The authoring pass used no existing
lexica, training examples, prior generators, real receipts or model results.
A separate language review preceded training and inference. It led to
clarifications in seven families of the initial panel at `2ec6b5e6`. Families
9 and 69 now state cancellation explicitly. Families 36, 41, 45, 55 and 63
now distinguish the full purchase charge from merchandise subtotals or
outstanding balances. These are one-based positions across the entire panel.
There is no claim of human validation or of vocabulary disjointness.

## Reading a family

`role93_panel.families()` returns a fresh list of 96 dictionaries. Each has a
`field` and a `values` list of four **labels**. The first 32 families concern
`id`, the next 32 concern `total` and the last 32 concern `date`. Each group
retains its source order.

| Field | Intended role |
| --- | --- |
| `id` | The identifier assigned to this receipt itself |
| `total` | The charge for the whole purchase after adjustments |
| `date` | The date this receipt was first issued |

Each family crosses two roles with two status descriptions. The wording for
each status stays the same across the two roles.

| Index | Role | Status of the claim | Answers the field |
| --- | --- | --- | --- |
| 0 | Intended | Current, corrected or restored | Yes |
| 1 | Intended | Withdrawn or superseded | No |
| 2 | Other | Current, corrected or restored | No |
| 3 | Other | Withdrawn or superseded | No |

Each label stands alone. A current claim about another role stays ineligible.
Restoring the claim makes it current again. Upholding its cancellation leaves
it withdrawn. For dates, the status concerns the recorded date of the event.
No conclusion depends on another line, a numeric value or the order of lines.

The panel supplies no literal values, page assembly, prompts or scorer. Keep
it separate from development, training, prompt selection and tuning. Its four
variants per family share structure, so the 384 distinct labels represent 96
matched families. Results on these labels alone cannot establish performance
on real receipts.

## Reproduction

Run from `llm-eval/gemma` with the Python standard library.

```sh
python3 -B -S -m unittest -v test_role93_panel
python3 -B -S - <<'PY'
import hashlib
import json
from role93_panel import families

payload = json.dumps(families(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
print(hashlib.sha256((payload + "\n").encode("utf-8")).hexdigest())
PY
```

The canonical UTF-8 payload includes one final LF and occupies 55,368 bytes.
Its SHA-256 is `9ee26213eb392518c64d9397cffe2d426a9ad48ad387104322c648ab9e9948aa`.
The tests check structure, pairing, text constraints, uniqueness, fresh return
values and this digest. They cannot verify the meaning of the Bengali.
