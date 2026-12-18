# Claude on the same invented receipt text as Gemma

Under the [ordinary text protocol](../llm-eval/gemma/ANTHROPIC65.md)
**Haiku completed no source groups and Sonnet completed one of 60**.
The main obstacle was returning an entire bare JSON object within
128 tokens. This measures the request and strict interface together.
All input was invented numbered text from the [local comparison](GEMMA-GUARD.md).
No picture, user document, OCR result or reference answer went to a
hosted model. The predictions remain private research data and are
excluded from training and application use.

## Strict outcomes

Use the identical detailed instruction, temperature zero, one message,
three line choices per eight-line receipt and no tools or schema.
Each group requires all twelve decisions right across two edits or
states and both line orders. There are 214 pages with at least one
uniquely supported answer. A malformed, unfinished or missing response
loses all three fields. Source trials vary the evidence, including
cases in which two identical values still require abstention.

| Method | Groups / 60 | Pages / 240 | Supported pages / 214 | Fields / 720 | Invalid pages including missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules | 35 | 148 | 132 | 622 | 0 |
| Google Gemma | 23 | 160 | 152 | 633 | 1 |
| Comptech Gemma | 0 | 8 | 8 | 53 | 217 |
| Haiku 4.5 | 0 | 0 | 0 | 0 | 240 |
| Sonnet 4.6 | 1 | 47 | 46 | 153 | 187 |

All 240 Haiku replies ended normally inside Markdown fences. Of 238
Sonnet replies, 148 hit the token cap and were malformed. Of 90
ordinary stops, 53 passed parsing, 36 were fenced and one had another
format error. Two additional requests had unknown delivery. Sonnet
answered 88 of 360 unique fields correctly, omitted four and lost
268 to invalid or missing responses. It falsely supplied one absent
and one conflicting field, with no wrong-role substitutions or false
duplicates. Only 65 of 360 required abstentions earned credit. A low
false count accompanied extensive missing coverage.

Sonnet got both orders right on 23 of 360 field pairs. It got both
states of an edit entirely right on 9 of 120 page pairs, including
one conflict, zero duplicates, three role swaps, three value swaps
and two withdrawals. Only a role swap passed all four pages. Haiku
had zero correct pairs. The order and edit endpoints include every
invalid slot.

| Complete groups, first minus second | Gained / lost | Difference in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: |
| Haiku − rules | 0 / 35 | −58.33 | −70.00 to −45.00 |
| Haiku − Google | 0 / 23 | −38.33 | −50.00 to −26.67 |
| Haiku − Comptech | 0 / 0 | 0 | 0 to 0 |
| Sonnet − rules | 1 / 35 | −56.67 | −70.00 to −43.33 |
| Sonnet − Google | 0 / 22 | −36.67 | −48.33 to −25.00 |
| Sonnet − Comptech | 1 / 0 | 1.67 | 0 to 5.00 |
| Sonnet − Haiku | 1 / 0 | 1.67 | 0 to 5.00 |

The intervals use 5,000 paired source draws. The [two transport
losses](../llm-eval/gemma/ANTHROPIC65-INCIDENT.md) affected different
groups. Neither can become correct even with a perfect missing answer.
The optimistic bound is one group, 49 pages and 159 fields. Restricting
all methods to the same 58 fully observed groups gives 33, 22, 0, 0
and 1 groups respectively, with 140, 154, 8, 0 and 46 of 232 pages
and 598, 611, 53, 0 and 150 of 696 fields.

## Diagnostic after the strict score

The [wrapper check](../llm-eval/gemma/anthropic65_wrapping.py) removes
one complete Markdown wrapper around a valid object on an ordinary
stop. This exploratory calculation leaves the original results unchanged.

| Model | Wrappers removed | Groups | Pages | Fields | Unique right / 360 | False absent / conflict / duplicate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google | 1 | 24 | 161 | 636 | 356 | 40 / 37 / 3 |
| Comptech | 217 | 18 | 129 | 583 | 359 | 63 / 64 / 9 |
| Haiku | 240 | 10 | 74 | 497 | 357 | 32 / 93 / 95 |
| Sonnet | 36 | 6 | 75 | 253 | 151 | 1 / 5 / 0 |

Haiku recovers most unique choices while asserting a line in 220 of
360 cases that require null. Unwrapping alone would expose these
false claims. The [separate native JSON plan](../llm-eval/gemma/CLAUDE-SCHEMA.md)
keeps the original wording fixed and changes only the requested format
on a balanced subset.

## Returned usage and timing

The [Messages API](https://platform.claude.com/docs/en/api/messages/create)
returned no cache usage or rate-limit refusals. Apply the [published
rates](https://platform.claude.com/docs/en/models/overview) to returned
tokens. Billing of the two missing attempts is unknown. They were
never resent. Reserve USD 0.028623 in total for them, bringing the
running estimate with reserves to USD 1.519063.

| Model | Returned | Input / output tokens | Estimated USD | Median / p95 elapsed seconds |
| --- | ---: | ---: | ---: | ---: |
| Haiku 4.5 | 240 | 279,396 / 10,418 | 0.331486 | 0.937 / 1.246 |
| Sonnet 4.6 | 238 | 277,093 / 21,845 | 1.158954 | 3.072 / 3.866 |

Elapsed times include transport. For pages 0–138 the median / p95
were 0.936 / 1.126 and 3.038 / 3.866 seconds respectively. Starting
with page 139 elapsed times also include durable marker synchronization
and credential loading. For pages 139–189 the figures were
0.923 / 1.079 and 3.163 / 4.439. For pages 190–239, allowing connection
setup retries before any HTTP send, they were 0.990 / 1.456 and
3.096 / 3.768. These single-call samples and the local four-request
GPU measurements have different timing boundaries and tokenizers.

## Verification

A separate CPU implementation reproduced the original counts, paired
transitions, all 35 intervals, wrapper outcomes and usage. The
[incident scorer](../llm-eval/gemma/anthropic65_incident.py) verifies
each retained request and response against the approved inventory.

| Private artifact | SHA-256 |
| --- | --- |
| Request lock | `1bdb33cb30ef85216a9a18fb50b35be6c8553feef851b94d070ac74310624822` |
| Frozen responses | `38dcaa8447d4f5270ea136627441d674e041c94cabddc943f921b2a19caaefea` |
| Full strict aggregate | `9005ab6d3277e923979d847ca8136a0709212568d96736f7608f3fc3f16c7a8f` |
| Wrapper diagnostic | `bdcd16f3d56d2067166849c76372ae2885a611d5aee2b8e860d7a600714f1489` |
