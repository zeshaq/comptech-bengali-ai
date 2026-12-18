# Native JSON on 120 invented receipt texts

**Sonnet 4.6 improved from 25 to 96 fully correct pages**. Its 17
complete groups out of 30 still fell just short of the rule-based
control's 18. Those methods each failed on groups the other got right.
Haiku 4.5 returned valid JSON on every observed response yet selected
a line in every conflict and every duplicate. A schema can ensure a
well-formed choice while leaving the evidence for that choice unresolved.

## Matched experiment

The [protocol](../llm-eval/gemma/CLAUDE-SCHEMA.md) selected two sources
by hash per target and edit type, including both states and both orders.
This is a development subset of the [ordinary study](CLAUDE-ORDINARY.md).
The Anthropic follow-up used [native structured output](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
with the same three properties as the [local Gemma comparison](GEMMA-GUARD.md).
Each property could select any of eight lines or null. The original user
text, model, temperature zero and 128-token output budget remained fixed.
No answer hints, retries, tools, corrections or wrapper removal.
Only invented text went to the provider. No service paths changed.

| Method | Groups / 30 | Pages / 120 | Supported pages / 102 | Fields / 360 | Unique right / 160 | False absent / conflict / duplicate | Invalid including missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | 18 | 78 | 66 | 314 | 136 | 8 / 10 / 4 | 0 |
| Google schema | 11 | 76 | 72 | 312 | 159 | 19 / 27 / 1 | 0 |
| Comptech schema | 8 | 61 | 58 | 282 | 160 | 32 / 42 / 4 | 0 |
| Haiku ordinary | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 120 |
| Haiku schema | 3 | 23 | 23 | 219 | 158 | 21 / 64 / 52 | 1 |
| Sonnet ordinary | 1 | 25 | 24 | 81 | 46 | 1 / 1 / 0 | 92 |
| Sonnet schema | 17 | 96 | 82 | 336 | 150 | 3 / 11 / 0 | 0 |

There were 84 absent, 64 conflicting and 52 duplicated fields.
Among 119 Haiku schema returns, 96 pages contained at least one
unsupported claim, 137 claims in all. All 120 ordinary Haiku responses
were malformed. For Sonnet the 92 invalid ordinary slots include 80
capped outputs, 11 other malformed responses and one missing answer.
The schema recovered 64, five and one complete page respectively.
Another two previously valid incomplete pages became correct and one
complete page acquired an omission. This gained 256 correct field
decisions and lost one. Of the 14 false assertions, eight followed a
cap and five another format failure. One ordinary false assertion
persisted and another was fixed. Ten unique answers were omitted.
All 239 observed schema responses ended normally with a single text
block and passed strict parsing.

## Paired complete groups

Each success requires all twelve field choices correct. Percentile
intervals use 5,000 source resamples, retaining related pages together.
The subset and model snapshots limit generalization.

| First minus second | Gained / lost | Percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: |
| Haiku schema − ordinary | 3 / 0 | 10.00 | 0 to 23.33 |
| Sonnet schema − ordinary | 16 / 0 | 53.33 | 36.67 to 70.00 |
| Haiku schema − rules | 2 / 17 | −50.00 | −70.00 to −26.67 |
| Haiku schema − Google | 0 / 8 | −26.67 | −43.33 to −13.33 |
| Haiku schema − Comptech | 1 / 6 | −16.67 | −33.33 to 0 |
| Sonnet schema − rules | 6 / 7 | −3.33 | −26.67 to 20.00 |
| Sonnet schema − Google | 9 / 3 | 20.00 | 0 to 40.00 |
| Sonnet schema − Comptech | 12 / 3 | 30.00 | 6.67 to 53.33 |
| Sonnet schema − Haiku schema | 14 / 0 | 46.67 | 30.00 to 63.33 |

The first Haiku schema attempt [has no usable response](../llm-eval/gemma/CLAUDE-SCHEMA-INCIDENT.md).
The reason remains uncertain. One previously missing ordinary Sonnet
request is also in this subset. Both failures remain in their assigned
slots. Perfect answers would leave complete-group counts unchanged.
Among the same 28 intact groups, 112 pages and 336 fields in each arm,
the corresponding counts in the first table's order were 17/74/294,
11/74/296, 8/59/268, 0/0/0, 3/23/211, 1/24/76 and 16/90/314.

## Usage and audit

No cache usage, tools, rate-limit refusals or repeated paid requests.
Apply the [standard rates](https://platform.claude.com/docs/en/models/overview)
to reported usage. The schema run cost an estimated USD 0.861137, plus
USD 0.005760 reserved for the first attempt. Combining both experiments
gives USD 2.351577 on responses and USD 0.034383 reserved for all three
unknown attempts, or **USD 2.385960** against the USD 2.50 ceiling.
Actual charges for those attempts are unknown. Research ended here.

| Model | Returned | Input / output | Estimated USD | Median / p95 elapsed seconds |
| --- | ---: | ---: | ---: | ---: |
| Haiku | 119 | 197,457 / 3,613 | 0.215522 | 1.076 / 1.350 |
| Sonnet | 120 | 199,230 / 3,195 | 0.645615 | 1.872 / 2.879 |

For the 119 matched calls per model with both answers present, schema
input usage was exactly 495 tokens greater on each Haiku call and 496
greater on each Sonnet call. Estimated ordinary → schema charges for
those respective subsets were USD 0.164392 → 0.215522 and 0.587241 →
0.640293. The omitted page differs between models. Timing includes
transport and the ordinary run changed connection setup between segments.

An independent implementation reproduced the 479 response and start
records, all nine intervals, paired transitions and usage. The initial
offline scoring command stopped on an extra argument to the prior
verifier. The [corrected replay](../llm-eval/gemma/schema66_study.py)
at `9737fa8` checks both immutable inventories. No calls were repeated.

| Private receipt | SHA-256 |
| --- | --- |
| Lock | `27061456595ec3fa27cd72d511e91c088d9f1b0071eae309119cff7eaac32b29` |
| Frozen responses | `3c2c3a7d32b57e36ec47a106f920e69427091f0ed22118891a2b271204301a05` |
| Aggregate | `d401b4a61e11b43881ea0594e735e52ca93f13ea8910d191eeeec03a44cd05c3` |
