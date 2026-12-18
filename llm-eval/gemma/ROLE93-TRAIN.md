# Bengali receipt training grammar

`role93_train.py` generates synthetic Bangladeshi Bengali labels for offline training. I wrote the noun pairs and status frames from the field definitions alone. I used no existing example sets, model predictions, external sources or customer records. The generator attaches no values.

## What counts as a match

Each field has 24 pairs of noun phrases. Within a pair, both phrases describe the same kind of value. Only the first phrase names the requested role.

| Field | Requested role | Examples of other roles | Label length in code points |
| --- | --- | --- | --- |
| `id` | This receipt’s own identifier | An order number, the serial of a receipt book, a prior receipt number | 23–87 |
| `total` | The price of the entire purchase after all adjustments | A subtotal before adjustments, tax, a payment, the outstanding balance | 35–102 |
| `date` | The date this receipt was first issued | A reissue, a copy, delivery, another document’s first issue | 33–92 |

A cash payment could happen to equal the purchase price. A reprint could occur on the day of first issue. Such coincidences leave the named roles unchanged.

## Construction and ordering

Each of 16 matched frame pairs takes one complete noun phrase. The two versions give the entry a current or withdrawn status. Some frames put the decision first. Others use a parenthetical note, a statement of verification or a correction. In contrasts involving past and present decisions, the present decision governs. A negation can apply to cancellation itself.

`families()` returns a fresh list of 1,152 dictionaries. The keys are `field` and `values`. The field blocks run in order `id`, `total`, `date`, with 384 records each. Within each block the noun pairs follow declaration order, with the frame index changing fastest. Every `values` list has four complete labels in this order.

| Position | Role | Entry status | Eligible |
| --- | --- | --- | --- |
| 0 | Requested | Current | Yes |
| 1 | Requested | Withdrawn or wrong | No |
| 2 | Other | Current | No |
| 3 | Other | Withdrawn or wrong | No |

## Audit and reproduction

I reviewed the noun pairs for scope and the frames for polarity and grammatical fit, including joins that could confuse timing or location. The tests reconstruct every combination by splitting the frame at its slot. They check record order, the four positions, phrase endings, status cues, printable NFC text, spacing, prohibited characters, absence of numeric characters, and the 128-code-point cap. All 4,608 labels are distinct by field and NFC-normalized casefolded text. The lexical checks guard the authored grammar. They cannot establish how a new phrase will be interpreted.

Run from `llm-eval/gemma` with the Python standard library.

```sh
python3 -B -S -m unittest -v test_role93_train
python3 -B -S - <<'PY'
import hashlib
import json
from role93_train import families

payload = json.dumps(families(), sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
print(hashlib.sha256(payload.encode("utf-8")).hexdigest())
PY
```

The UTF-8 JSON with one trailing LF has SHA-256
`557148bf72bc11143d4664e6db7446d1e484bbba5b13e549ad355f7e69868567`.
