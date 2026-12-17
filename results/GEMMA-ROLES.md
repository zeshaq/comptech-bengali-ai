# Can Gemma distinguish who or what a value describes?

**Explicit role instructions improved both models.** On 96 core pairs,
Google went from 36 complete pairs to 48 and Comptech from 36 to 45.
Requiring line citations reduced some false fills but introduced more
errors in the exact extent of quoted values. Neither model reliably
abstained when two labels conflicted. Keep the original text and
distinguish a real quotation from a correct field assignment.

## Prospective comparison · 17 December 2026

Two [pinned Gemma packages](GEMMA-GPU-20261217.md) previously copied
genuine quotations from the [wrong field](RECEIPT-CHAIN.md). This
study asks whether explicit field definitions and line citations help
on **new** invented receipts. It uses clean text with no OCR or image
evidence. No customer documents, Gateway traffic or model training.

The [new generator](../llm-eval/gemma/ROLE-PAIRS.md) and
[prompt author](../llm-eval/gemma/role_prompts.py) worked independently.
The prompt variants were fixed at `f982ab6` before viewing any source
wording. Test material is excluded from further prompt selection,
training, threshold setting and model choice. The source, labels and
generated answers remain private. Each document is a separate request.

* **Original** uses the earlier EXTRACT instructions and three string
  or null values. **Roles** adds explicit instructions about the current
  receipt number, grand total with units, issue date, absent or conflicting
  labels and repeated values. The output schema is unchanged.
* **Cited** adds one-based line numbers in front of unchanged source
  lines. A non-null field requires an object with the exact value under
  `মান` and the line number under `লাইন`. A missing value is a direct
  null. This changes the input format, output schema and task difficulty.
* **Parser** applies the unchanged [conservative extractor](../llm-eval/gemma/field_check.py)
  without seeing any model result. Report referrals in all denominators.

### Scoring

The primary comparison for each model is **roles minus original on
complete pairs** among the 96 core pairs. Both members must stop,
parse and match all three fields, preserving every character exactly.
Compare the two models on every prompt. Evaluate the 16 conflict pairs
and 16 repeated-value pairs separately. The two-document unit gives
credit only when the response follows the change.

The [metrics](../llm-eval/gemma/role_metrics.py) also score linked
answers. Each non-null value must have exactly one literal occurrence
on the cited line, or exactly one in the document for uncited modes.
The resulting line and half-open code point span must be one of the
reference field's complete locations. Matching a shorter substring,
the right amount with the wrong role or the right text on the wrong
line fails this check. A proper null requires no span. The first two
modes' locations are computed after generation. They cannot show
native citation ability. On repeated target literals either occurrence
is valid evidence. Count first and later citations separately to check
the instruction to use the first occurrence. An all-null document can
satisfy the linked outcome with no citations.

Report failures to stop, schema failures, omissions, wrong values,
invented fills, exact targets and both endpoints linked. Invalid or
capped outputs receive no correctness credit, including for nulls.
Track those separately from false fills. A quoted error may be a
partial span. Count all 30 withdrawals separately, because the literal
survives on the page. Use 2,000 resamples of 96 complete pairs, with
Python seed 1217 and nearest-rank 2.5% and 97.5% bounds on the signed
change in percentage points. These descriptive ranges apply only to
these invented pairs.

### Execution

Use the [two-device procedure](../llm-eval/gemma/receipt_lab.sh) with
the [role launcher](../llm-eval/gemma/role_lab.sh) and [blind runner](../llm-eval/gemma/role_run.py)
at `7431a7a`. Launch Google then Comptech, separate network-disabled
containers on the same two reserved L40S cards. Use only the six pinned
Python modules, the validated snapshot and its manifest, and the single
anonymous input file. Argument two of the launcher is the SHA-256 of the
blind input file. The runner builds the full prompts from those texts.
Raw answers stay on private storage. The source
reference generator and scorers stay off the inference host.

Use the pinned vLLM image, eager BF16, tensor parallel degree two, greedy
decoding, seed 42, maximum context 1,024, 128 generated tokens and four
documents per batch. Disable repository code, prefix caching, guided
generation and thinking. Rotate the three prompt conditions on the
same group of four consecutive documents. Time warm generation per
batch. Record cold load and warmup separately. Sample actual free
GPU memory throughout, independently of Torch allocator counters.

Both tokenizer-only CPU preflights produced identical prompt tokens
for the 768 requests per model. Lengths ranged from 181 to 440 tokens,
255,622 in all. Keep the unmodified baseline comparable with this
specific simultaneous benchmark. Earlier text trials used different
inputs and batch layouts.

| Evidence | SHA-256 |
| --- | --- |
| Blind texts | `a369332458c2a76fa82d93336ba70c2a1ea2b149910dc4836a36cc3b2a8a5470` |
| All prompt strings | `497e4f2b63ae904fef23e96d12c49284e41f457c2ba87e86e86ed153dd53a900` |
| Input token IDs | `758b9727886f7dc5f59c37ab59c2939f72d33c932ce98f8bf3146b9645f020ce` |

Run the [CPU verifier](../llm-eval/gemma/role_study.py) with Python 3.12.3.
For each model, transfer the config, summary and answer files under
`RUNS/base` and `RUNS/bangla` with the corresponding inventory, GPU log
and image record. Verify transfer hashes independently. The lock binds
the submissions and implementation, not the authenticity of a remote host.

```sh
umask 077
S=llm-eval/gemma/role_study.py
python3 -B "$S" seal "$STAGE" "$RUNS"
# Record the printed digest as PIN before starting model inference.
python3 -B "$S" score "$STAGE" "$RUNS" --pin "$PIN"
```

## Measured results · 17 December 2026

All 1,536 generations stopped within the cap and matched the requested
JSON schema. Each row below covers the same 256 documents. **Core**
requires all three fields correct on both documents in each of the
96 main pairs. The next four columns partition those 96. Conflict and
repeat are separate groups of 16 pairs each.

| Package and instructions | Core / 96 | Withdraw / 30 | Swap / 30 | Script / 18 | Leading zero / 18 | Conflict / 16 | Repeat / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google original | 36 | 6 | 13 | 8 | 9 | 0 | 7 |
| Google roles | 48 | 11 | 15 | 10 | 12 | 1 | 9 |
| Google cited | 40 | 14 | 10 | 5 | 11 | 1 | 8 |
| Comptech original | 36 | 5 | 13 | 8 | 10 | 0 | 6 |
| Comptech roles | 45 | 9 | 17 | 10 | 9 | 0 | 7 |
| Comptech cited | 41 | 13 | 14 | 5 | 9 | 1 | 10 |

On core pairs the linked and literal counts agreed. For the targeted
field alone, Google succeeded on 69, 73 and 65 pairs and Comptech on
69, 74 and 69 under the original, roles and cited instructions. Both
unchanged fields also have to be correct. Together they were right
on both documents in 51, 65 and 55 pairs for Google and 49, 59 and 54
for Comptech. Changing the task can affect every field.

| Core comparison | Gained pairs | Lost pairs | Change in points | Paired 95% range |
| --- | ---: | ---: | ---: | ---: |
| Google roles minus original | 14 | 2 | +12.50 | +5.21 to +20.83 |
| Comptech roles minus original | 11 | 2 | +9.38 | +2.08 to +16.67 |
| Google cited minus roles | 7 | 15 | −8.33 | −17.71 to +1.04 |
| Comptech cited minus roles | 6 | 10 | −4.17 | −12.50 to +3.12 |
| Google cited minus original | 17 | 13 | +4.17 | −6.25 to +15.62 |
| Comptech cited minus original | 12 | 7 | +5.21 | −4.17 to +13.54 |
| Comptech minus Google, original | 4 | 4 | 0.00 | −6.25 to +6.25 |
| Comptech minus Google, roles | 5 | 8 | −3.12 | −11.46 to +4.17 |
| Comptech minus Google, cited | 12 | 11 | +1.04 | −8.33 to +10.42 |

The three comparisons between packages all include zero. These trials
cannot establish a better language model or a preference for either
model's Bangla writing style. A citation changes both the prompt format
and required response, so the cited comparison does not isolate a single
cause.

### Where the answers failed

Each condition covers 554 present fields and 214 missing or conflicting
ones. A wrong non-null response on a present field includes any character
outside the expected span. An omitted value is a null where a value was
present. A false fill is a non-null answer where null was required.

| Package and instructions | Exact docs | Linked docs | Wrong present | Omitted | False fills | Correct withdrawal null / 30 | Correct conflict null / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google original | 109 | 101 | 53 | 0 | 145 | 13 | 0 |
| Google roles | 148 | 138 | 50 | 2 | 77 | 17 | 5 |
| Google cited | 118 | 118 | 131 | 3 | 47 | 23 | 6 |
| Comptech original | 105 | 98 | 43 | 0 | 165 | 10 | 0 |
| Comptech roles | 133 | 126 | 39 | 0 | 120 | 15 | 2 |
| Comptech cited | 125 | 125 | 75 | 1 | 98 | 18 | 4 |

All 598 Google and 651 Comptech non-null cited values were found on
their stated line. Even so, **178 and 173** failed the field check.
All 47 and 98 cited false fills had real source locations. Of documents
with a non-null cited answer, 137 of 254 and 131 of 255 were wrong.
Six documents had all-null references, including three withdrawals
and three conflicts. Such documents can pass with no cited value.

On the repeated-value check, uncited outputs cannot uniquely locate the
target and therefore cannot earn a linked pair. The cited arms linked
eight and ten complete pairs. On the repeated field itself, Google
supplied the first valid span 13 times and Comptech 16 times. Neither
cited a later valid span. This is a consequence of asking for a location
and allowing either correct occurrence for evidence.

The deterministic parser referred all 256 documents for review. Reasons
were unresolved roles on 133, suspect text on 78, unsupported form on 44
and a duplicate on one. Accuracy among accepted documents is undefined.

### Extra characters and competing values

A [separate analysis](../llm-eval/gemma/role_spans.py) at `fe203f7`
compared the exact output locations with the reference spans after
the scores were frozen. Across six conditions, 386 of 391 incorrect
non-null answers on present fields contained the expected span with
only extra Unicode punctuation or whitespace. Two contained other
extra characters and three matched a competing value. In the core
set the corresponding counts were 303, two and three.

All 652 false fills of absent or conflicting fields included a competing
value. Of those, 605 matched that competitor exactly and 47 added
punctuation or whitespace. The core counts were 375 and 35. These
are repeated measurements on the same invented receipts. Two errors
had multiple matching locations in the same category. Each counted
once and neither earned a location. CPU replay produced SHA-256
`f0294bae2d2ac909d7a17a6423d8140d79e4a22b86f3f05ca5caa41242f353b0`.

Keep the exact rules and original answers intact. Stripping punctuation
indiscriminately risks changing identifiers and amounts and cannot
fix false fills from a competing role. A future independent trial
should distinguish selecting the correct label from selecting the
precise boundaries of a value.

### Cost and independent checks

Times are warm **four-document batch** measurements over 64 batches per
row. Input and output tokens are totals. The original prompt condition
fit within 1,024 input tokens per batch. Both other conditions exceeded
that total on every batch. Each individual request fit its context.
Input scheduling as well as output length can affect these times.

| Package and instructions | Input tokens | Output tokens | Seconds | Batch p50 / p95 s | Documents/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Google original | 55,774 | 11,174 | 162.17 | 2.541 / 2.690 | 1.579 |
| Google roles | 94,686 | 10,658 | 167.79 | 2.652 / 2.808 | 1.526 |
| Google cited | 105,162 | 18,325 | 289.19 | 4.563 / 4.794 | 0.885 |
| Comptech original | 55,774 | 11,307 | 152.74 | 2.410 / 2.506 | 1.676 |
| Comptech roles | 94,686 | 11,133 | 161.93 | 2.547 / 2.755 | 1.581 |
| Comptech cited | 105,162 | 22,049 | 307.05 | 4.813 / 5.052 | 0.834 |

Cold loading took 55.86 and 53.94 seconds, warmup 1.53 and 1.60.
Each L40S started with 45,458 MiB free. The respective device peaks
were 40,345 and 40,329 MiB used on each card, with minima of 5,114 and
5,130 MiB free. Each card yielded 3,662 samples for Google and 3,562 for
Comptech. The median interval was 0.20 seconds and the longest gaps
were 0.228 and 0.208 seconds. These samples can miss shorter peaks.
The trials exclude any application or Gateway overhead.

Google revision `842da3794eaa0b77d5f08bae87a17459d91ff475` ran before
Comptech `85e877da0194d48041fcdf91292fa55c21cb1b30`. Both used
vLLM image `sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff`.
The [scorer](../llm-eval/gemma/role_metrics.py) at `c7d00ef`
passed the 23 role and parser checks. A separate implementation verified
the source bindings, field and pair counts, all nine paired comparisons,
timing and per-device sampling. CPU replay matched the following pins.

| Private artifact | SHA-256 |
| --- | --- |
| Pre-run lock | `37abdce17a7f82470d073e5fd81f3ef1c43e3129208ec90b0e86a122901261b1` |
| Google responses | `19dac9b2097afacf9614822a2c2b2b2194a6d06e01358e74f5e9acf7dac16e74` |
| Comptech responses | `d6612bb72295caf34486db450c56b574d9f0c7775be388a213c901ce0e35b5e6` |
| Aggregate report | `8dc04811463b5b2e27498579e5d65ee6ba6e0709146d7d9f2cdefcabc9c2ef7b` |
