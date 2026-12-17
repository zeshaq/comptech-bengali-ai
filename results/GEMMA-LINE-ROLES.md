# Receipt evidence by line, with mandatory abstention on ambiguity

**The deterministic parser completed 46 of 60 receipt groups.**
With the more detailed instruction, Google Gemma completed 29 and
Comptech Gemma one. The parser missed more uniquely supported answers,
but it abstained more reliably. Comptech also put Markdown around
196 of 240 detailed answers. Its strong selection of supported lines
inside those replies did not extend to conflicts and missing values.

For extraction, preserve typed source locations and check the role of
each occurrence. Do not automatically fill a field just because the
source contains a plausible, correctly formatted value. Retain both the
deterministic parser and the strict model comparisons as offline controls.
These results cannot validate language quality or a production policy.

## Design

The [earlier study](GEMMA-ROLES.md) conflated role selection with
copying the boundaries of a quotation. Here each invented Bengali
receipt has eight lines. Ask for exactly three line numbers in strict
JSON. Require a direct null for a missing role or multiple claims,
even when the same literal occurs twice. Keep unrelated uses of the
same value eligible for disambiguation. Never ask a model to copy or
correct the printed value. Bind every selection to its typed location
in the original, unnumbered text and compare exact Unicode offsets.

Use the [frozen design](../llm-eval/gemma/LINE-ROLES.md) with
[revision B](../llm-eval/gemma/LINE-ROLES-B.md). A pre-run wording review
made six changes, including distinguishing first issue from first print.
The first panel was superseded before any scoring. No OCR result,
operator documents or model tuning entered this trial.

The 60 independent invented sources each contribute four pages. Cross
one edit to one of three fields with a complete reversal of the lines.
The other two fields stay unchanged. Each edit occurs in 12 groups.
A complete group requires every one of its 12 field decisions correct
including abstentions. There are 22 entirely unsupported pages among 240.

## Strict results

A malformed object or missing stop fails all three decisions.
All 960 model responses stopped without hitting the cap. All 430
malformed responses came from Comptech. The table counts correct
outcomes only. The last three columns require abstention.

| Selection | Valid / 240 | Groups / 60 | Pages / 240 | Supported pages / 218 | Fields / 720 | Unique / 360 | Absent / 168 | Conflict / 96 | Duplicate / 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU rules | 240 | 46 | 194 | 174 | 674 | 328 | 168 | 88 | 90 |
| Google brief | 240 | 25 | 147 | 143 | 611 | 358 | 118 | 54 | 81 |
| Google detailed | 240 | 29 | 162 | 155 | 637 | 358 | 129 | 61 | 89 |
| Comptech brief | 6 | 0 | 6 | 6 | 18 | 17 | 0 | 1 | 0 |
| Comptech detailed | 44 | 1 | 27 | 27 | 113 | 91 | 9 | 10 | 3 |

Among valid objects, no selector chose a wrong line for a unique
claim. Google missed two of the 360 in each setting. Its detailed
instruction reduced false fills from 107 to 81. The CPU control omitted
32 unique claims and filled 14 ambiguous fields. Eight of its correct
abstentions on ambiguity occurred because neither label matched its
rules. Those include two conflicts and six duplicates. A correct null
by itself does not demonstrate understanding of a contradiction.

### Gains and losses across all four versions

Group gains and losses compare matched sources. The intervals use
5,000 paired draws of 60 whole groups with replacement, retaining both
orders and both edit states together. The primary contrasts are the
detailed instructions against the CPU rules. These are descriptive
intervals for a limited invented grammar.

| Change | Gained | Lost | Difference in percentage points, 95% interval |
| --- | ---: | ---: | ---: |
| CPU → Google detailed | 5 | 22 | −28.33 [−43.33, −13.33] |
| CPU → Comptech detailed | 0 | 45 | −75.00 [−85.00, −63.33] |
| Google brief → detailed | 8 | 4 | +6.67 [−5.00, +18.33] |
| Comptech brief → detailed | 1 | 0 | +1.67 [0.00, +5.00] |
| Google → Comptech brief | 0 | 25 | −41.67 [−53.33, −28.33] |
| Google → Comptech detailed | 0 | 28 | −46.67 [−58.33, −33.33] |

### Changes in evidence and order

Each of the five edit columns counts joint correctness of the focus
field before and after the edit in a given order. A value swap requires
keeping the line and binding the new value. A role swap requires moving
to the other line. The final two columns count individual decisions.

| Selection | Swap roles / 24 | Swap values / 24 | Withdraw / 24 | Conflict / 24 | Duplicate / 24 | Focus / 240 | Other / 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU rules | 24 | 22 | 22 | 18 | 20 | 222 | 452 |
| Google brief | 24 | 24 | 19 | 12 | 22 | 221 | 390 |
| Google detailed | 24 | 24 | 20 | 14 | 24 | 226 | 411 |
| Comptech brief | 0 | 0 | 0 | 1 | 0 | 6 | 12 |
| Comptech detailed | 4 | 2 | 1 | 2 | 1 | 42 | 71 |

Among 360 order pairs per condition, joint correctness was
337 / 287 / 299 / 3 / 18 in table order. Google detailed got one order
right and one wrong on 39 pairs. CPU decisions mapped consistently
on reversal for all 360, including 23 consistently wrong pairs.
Consistency includes two nulls even if both are omissions. Comptech
produced no usable pair on 357 brief and 339 detailed comparisons.

## Diagnostic after locking the scores

Every malformed reply had exactly one lower-case JSON Markdown fence
around a strict object. A [separate read-only audit](../llm-eval/gemma/line_roles_wrapping.py)
checked those bodies without changing the predictions, binding rules
or primary record. This isolates mistakes that hiding the wrapper
would leave in place. It is not a suggested repair.

| Comptech body only | Groups / 60 | Pages / 240 | Unique / 360 | False fills on absent / 168 | Conflict / 96 | Duplicate / 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brief | 19 | 111 | 359 | 100 | 54 | 30 |
| Detailed | 21 | 123 | 360 | 68 | 53 | 18 |

Inside detailed answers the model identified all 360 unique sources
and filled 139 of the other 360. The 139 all pointed to real, typed
candidate locations. Their roles or multiplicity ruled them out. A
subsequent study should compare constrained and ordinary generation
on fresh source groups and check false fills independently of syntax.

## Runtime and verification

Use the two [pinned snapshots](SNAPSHOT-EVIDENCE.md) on the same
reserved pair of L40S cards. Both tokenizers produced the same complete
prompt ID list in the offline runtime. Each checkpoint received 84,368
brief and 105,488 detailed input tokens. Greedy, eager vLLM used 60
batches of four per instruction with thinking off, no prefix caching,
no grammar restriction and a 128-token cap. Prompt order alternated.
Google ran first. The following are generation timings only.

| Checkpoint and prompt | Generated tokens | Seconds | Requests/s | Batch p50 / p95 s |
| --- | ---: | ---: | ---: | ---: |
| Google brief | 6,225 | 98.23 | 2.44 | 1.632 / 1.678 |
| Google detailed | 6,199 | 102.50 | 2.34 | 1.700 / 1.749 |
| Comptech brief | 6,753 | 104.60 | 2.29 | 1.819 / 1.913 |
| Comptech detailed | 7,751 | 116.31 | 2.06 | 1.937 / 1.988 |

Loading took 55.52 and 53.79 seconds and warmup 1.59 and 1.60 seconds.
Peak sampled memory on each card was 40,345 and 40,329 MiB, leaving
at least 5,114 and 5,130 MiB respectively in the samples. Shorter
peaks may be missed. Model token counts are local observations.
There was no Gateway request, charge, usage receipt or route change.

The [locked analysis](../llm-eval/gemma/line_roles_study.py) at
`8d301a7` checks inputs, templates, snapshots, software, output
hashes, chronology and timings. An independent reconstruction
matched the 1,440 source offsets, all 154 outcome rows, 25 edit
blocks, 35 reversal counts, 40 paired contrasts, and timing summaries.
The second review verified the token preflight records without
retokenizing the inputs.

| Private artifact | SHA-256 |
| --- | --- |
| Trial lock | `852edc62db17b7d5a752d6a798ce7ec110890fe34aece4a3f7e26b6f5f6c0e39` |
| Strict result | `3888556e95f0c9a1f131c04e52297310d56fe16406706d2ad485b066b1cc0012` |
| Wrapper diagnostic | `335e9fffdbbea546fe5f59703641d0466552e93449a2e1895f10760633440b95` |
